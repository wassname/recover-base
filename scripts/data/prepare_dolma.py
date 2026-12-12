"""Build a deduplicated, OLMo-3 Table-4 source-balanced 40M-target Dolma 3 training pool, disjoint from eval shards."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import shutil
import sys

from huggingface_hub import HfApi, hf_hub_url
import numpy as np
import pyarrow as pa
import requests
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_olmo import BASE, BASE_REV, DOLMA, DOLMA_REV, OUT as OLD, RESERVED, WIDTH

OUT = OLD.parent / 'data-dedup40m'
SEED = 720
TOTAL_TOKENS = 41_600_000
# OLMo 3 Table 4 stage-1 source shares (normalized) and shard counts per source.
SOURCE_SHARES = {
    'common_crawl': (76.1, 96),
    'olmocr_science_pdfs': (13.6, 20),
    'stack_edu': (6.89, 12),
    'finemath': (2.56, 6),
    'rpj': (0.86, 4),
    'dolma1_7': (0.04, 2),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE, revision=BASE_REV, local_files_only=True)
    eos = tok.eos_token_id

    eval_docs = json.loads((OLD.parent / 'stage1-eval-1000.json').read_text())
    eval_shards = {d['shard'] for d in eval_docs}
    old_shards = {k for k, _ in json.loads((OLD / 'shards.json').read_text())}
    excluded = eval_shards | old_shards

    files = {
        f.rfilename: f.size
        for f in HfApi().dataset_info(DOLMA, revision=DOLMA_REV, files_metadata=True).siblings
        if f.rfilename.endswith('.zst') and f.rfilename not in excluded
    }
    rng = np.random.default_rng(SEED)
    total_w = sum(w for w, _ in SOURCE_SHARES.values())

    # Build shard jobs per source; pick size-weighted shards so tiny shards don't starve.
    jobs = []
    for src, (weight, n_shards) in SOURCE_SHARES.items():
        src_tokens = int(round(TOTAL_TOKENS * weight / total_w))
        per_shard = int(math.ceil(src_tokens * 1.04 / n_shards))
        options = sorted(f for f in files if f.split('/')[1].split('-')[0] == src)
        sizes = np.array([files[f] for f in options], dtype=float)
        # Prefer larger shards (top 80% by size if enough options) to avoid tiny tail shards.
        if len(options) >= n_shards * 2:
            keep = sizes >= np.quantile(sizes, 0.2)
            options = [o for o, k in zip(options, keep) if k]
            sizes = sizes[keep]
        picked = rng.choice(options, size=n_shards, replace=False, p=sizes / sizes.sum())
        for name in sorted(str(p) for p in picked):
            jobs.append((src, name, per_shard))

    assert not ({n for _, n, _ in jobs} & eval_shards)

    def fetch_shard(job):
        src, name, target_toks = job
        docs = []
        seen = set()
        got = 0
        url = hf_hub_url(DOLMA, name, revision=DOLMA_REV, repo_type='dataset')
        with requests.get(url, stream=True, timeout=(15, 90)) as resp:
            resp.raise_for_status()
            with io.TextIOWrapper(io.BufferedReader(pa.CompressedInputStream(resp.raw, 'zstd'))) as reader:
                for line in reader:
                    text = json.loads(line)['text']
                    if len(text) < 2:
                        continue
                    h = sha256(text.encode()).hexdigest()
                    if h in seen or int(h[:8], 16) % 100 < 2:
                        continue
                    ids = tok(text[:40000], add_special_tokens=False, split_special_tokens=True).input_ids[:WIDTH - 1]
                    if len(ids) < 2 or max(ids) >= RESERVED:
                        continue
                    seen.add(h)
                    ids.append(eos)
                    docs.append((h, ids))
                    got += len(ids)
                    if got >= target_toks:
                        break
        print(f'{src:20s} {name.split("/")[-1]} unique_docs={len(docs):4d} toks={got:,}/{target_toks:,}', flush=True)
        return src, name, docs

    with ThreadPoolExecutor(max_workers=10) as pool:
        results = list(pool.map(fetch_shard, jobs))

    # Global cross-shard exact doc deduplication + source budget enforcement.
    global_seen = set()
    stream = []
    source_toks = Counter()
    shard_counts = []
    cross_dups = 0
    for src, name, docs in results:
        kept_toks = 0
        for h, ids in docs:
            if h in global_seen:
                cross_dups += 1
                continue
            global_seen.add(h)
            stream.extend(ids)
            kept_toks += len(ids)
        source_toks[src] += kept_toks
        shard_counts.append((name, kept_toks))

    raw = np.asarray(stream, dtype=np.int32)
    x = raw[: (len(raw) // WIDTH) * WIDTH].reshape(-1, WIDTH)

    # Screen against eval sets: stage1-eval-1000, wikitext (val+test), held.json.
    wiki = json.loads((OLD / 'wikitext.json').read_text())
    held = json.loads((OLD / 'held.json').read_text())
    blocks = set()
    for doc in [*eval_docs, *held, *wiki['test'], *wiki['validation']]:
        arr = np.asarray(doc['ids'], dtype=np.int32)
        blocks.update(arr[i : i + 16].tobytes() for i in range(len(arr) - 15))
    ok = np.array([not any(ch.tobytes() in blocks for ch in row.reshape(-1, 16)) for row in x])
    x = x[ok]
    mask = np.ones_like(x, dtype=bool)
    mask[:, 0] = False
    mask[:, 1:] = x[:, :-1] != eos

    # Verify low 64-token block duplication across the entire pool.
    b64 = Counter(row[j : j + 64].tobytes() for row in x for j in range(0, WIDTH, 64))
    tot_b64 = len(x) * (WIDTH // 64)
    dup_b64 = tot_b64 - len(b64)
    dup_rate = dup_b64 / tot_b64
    print(f'Global cross-shard exact doc dups skipped: {cross_dups:,}; 64-tok block dup rate: {dup_rate:.3%} ({dup_b64:,}/{tot_b64:,})', flush=True)
    assert dup_rate < 0.01, f'Too many residual duplicates: {dup_rate:.3%}'
    assert int(mask.sum()) >= 40_200_000, f'Not enough targets: {int(mask.sum()):,}'

    np.save(OUT / 'train.npy', x)
    np.save(OUT / 'targets.npy', mask)
    for f in ('held.json', 'wikitext.json'):
        shutil.copyfile(OLD / f, OUT / f)
    (OUT / 'shards.json').write_text(json.dumps(shard_counts, indent=2))
    tot_src = sum(source_toks.values())
    shares_actual = {k: round(100.0 * source_toks[k] / tot_src, 2) for k in SOURCE_SHARES}
    manifest = dict(
        revision=DOLMA_REV, seed=SEED, shards=len(shard_counts),
        excluded_eval_shards=len(eval_shards), excluded_old_shards=len(old_shards),
        cross_shard_doc_dups_skipped=cross_dups, block64_dup_rate=round(dup_rate, 6),
        overlap_rows_removed=int((~ok).sum()), rows=len(x), targets=int(mask.sum()),
        source_shares_pct=shares_actual,
        sha256={f: sha256((OUT / f).read_bytes()).hexdigest() for f in ('train.npy', 'targets.npy', 'held.json', 'wikitext.json', 'shards.json')},
    )
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == '__main__':
    main()
