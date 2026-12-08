"""Sample Dolma 3 (OLMo 3's pre-training mix) for recovery training, plus held-out Dolma and WikiText windows.

Shards of allenai/dolma3_mix-150B-1025 are drawn with probability proportional to file size, then an equal
token budget is taken from each, so sources appear roughly in proportion to the mix. Each document gets the
tokenizer's EOS appended, as in OLMo pre-training; targets that start a new document are masked.
"""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from huggingface_hub import HfApi, hf_hub_download
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent))
from prepare_wikitext import WIKI_REV, article_bodies

OUT = Path('outputs/olmo/data')
BASE, BASE_REV = 'allenai/Olmo-3-1025-7B', 'a81bae42db3975be1671e27b9c9a56da1a9f980f'
INSTRUCT, INSTRUCT_REV = 'allenai/Olmo-3-7B-Instruct', '6e5971d9eba42665f5bd5a0fcf047f299ce1dccc'
DOLMA, DOLMA_REV = 'allenai/dolma3_mix-150B-1025', 'afa92bfb22366821c5e6cd427cdd036b34b713ef'
SHARDS, TARGETS, WIDTH, HELD = 64, 20_000_000, 2048, 50_000
RESERVED = 100257  # first special/added token id in the OLMo 3 tokenizer


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE, revision=BASE_REV)
    vb, vi = tok.get_vocab(), AutoTokenizer.from_pretrained(INSTRUCT, revision=INSTRUCT_REV).get_vocab()
    renamed = {v for k, v in vb.items() if vi.get(k) != v} | {v for k, v in vi.items() if vb.get(k) != v}
    assert renamed == set(range(100266, 100276)), renamed  # Instruct renames 10 reserved special tokens for tool calls
    eos = tok.eos_token_id
    files = [(s.rfilename, s.size) for s in HfApi().dataset_info(DOLMA, revision=DOLMA_REV, files_metadata=True).siblings if s.rfilename.endswith('.zst')]
    p = np.array([s for _, s in files], dtype=float); p /= p.sum()
    pick = sorted(np.random.default_rng(717).choice(len(files), SHARDS, replace=False, p=p))
    per_shard = int(1.05 * (TARGETS + 2*HELD)) // SHARDS + 1  # 5% margin: document-start targets are masked
    stream, starts, held, used = [], [], [], []
    held_left = HELD; skipped = 0
    for i in pick:
        name = files[i][0]; path = hf_hub_download(DOLMA, name, revision=DOLMA_REV, repo_type='dataset')
        proc = subprocess.Popen(['zstd', '-dc', str(Path(path).resolve())], stdout=subprocess.PIPE, text=True)
        took = 0
        for line in proc.stdout:
            text = json.loads(line)['text']
            if len(text) < 2: continue
            ids = tok(text[:40000], add_special_tokens=False, split_special_tokens=True).input_ids[:WIDTH-1]
            if max(ids, default=0) >= RESERVED: skipped += 1; continue  # literal '<|extra_id_N|>' text maps to a reserved id
            ids.append(eos)
            if int(sha256(text.encode()).hexdigest()[:8], 16) % 100 < 2:
                if held_left > 0:
                    n = min(512, len(ids)-1, held_left); held.append({'id': name+':'+json.loads(line)['id'], 'ids': ids[:n+1]}); held_left -= n
                continue
            starts.extend([True] + [False]*(len(ids)-1)); stream.extend(ids); took += len(ids)
            if took >= per_shard: break
        proc.kill(); proc.wait()
        used.append((name, took)); print(name, took, flush=True)
    assert held_left == 0, held_left
    n_rows = len(stream) // WIDTH
    x = np.array(stream[:n_rows*WIDTH], dtype=np.int32).reshape(n_rows, WIDTH)
    mask = ~np.array(starts[:n_rows*WIDTH]).reshape(n_rows, WIDTH); mask[:, 0] = False
    cum = np.cumsum(mask.sum(1)); assert cum[-1] >= TARGETS, int(cum[-1]); rows = int(np.searchsorted(cum, TARGETS)) + 1
    x, mask = x[:rows], mask[:rows].copy()
    extra = int(mask.sum()) - TARGETS; last = mask[-1].nonzero()[0]; mask[-1, last[len(last)-extra:]] = False
    assert mask.sum() == TARGETS, (int(mask.sum()), extra)
    special = set(tok.all_special_ids) - {eos}
    assert not np.isin(x, list(special | renamed)).any(), 'special token id in training rows'
    assert not any(set(d['ids']) & (special | renamed) for d in held), 'special token id in held-out docs'
    np.save(OUT/'train.npy', x); np.save(OUT/'targets.npy', mask)
    (OUT/'held.json').write_text(json.dumps(held)); (OUT/'shards.json').write_text(json.dumps(used))

    # WikiText windows in the OLMo tokenizer, screened against aligned 16-token blocks of the training rows.
    blocks = {a.tobytes() for a in x.reshape(-1, 16)}; wiki = {}
    for split in ['validation', 'test']:
        rows_ = pq.read_table(hf_hub_download('Salesforce/wikitext', f'wikitext-103-raw-v1/{split}-00000-of-00001.parquet', revision=WIKI_REV, repo_type='dataset'))['text'].to_pylist()
        docs = []
        for title, text in article_bodies(rows_):
            ids = tok(text, add_special_tokens=False, split_special_tokens=True).input_ids; assert len(ids) >= 257
            i = int.from_bytes(sha256(title.encode()).digest()[:8], 'big') % (len(ids)-256)
            w = np.array(ids[i:i+257], dtype=np.int32)
            if w.max() < RESERVED and not any(w[j:j+16].tobytes() in blocks for j in range(242)): docs.append({'title': title, 'ids': w.tolist()})
        wiki[split] = docs; print(split, len(docs), 'WikiText windows kept', flush=True)
    (OUT/'wikitext.json').write_text(json.dumps(wiki))
    print('rows', rows, 'targets', int(mask.sum()), 'held docs', len(held), 'shards', len(used), 'docs skipped for reserved ids', skipped)
    for f in ['train.npy', 'targets.npy', 'held.json', 'wikitext.json']:
        print(f, sha256((OUT/f).read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
