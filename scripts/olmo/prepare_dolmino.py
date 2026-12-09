"""Sample Dolmino (OLMo 3's mid-training mix, stage 2) for recovery training, into outputs/olmo/data-dolmino.

The released OLMo 3 7B base (`main`) is stage 1 (Dolma 3) -> stage 2 (this mix, ~100B tokens) -> stage 3 (long context),
and Instruct was post-trained from it. So Dolmino is closer to Base's last training data than stage-1 Dolma 3.

Same row format as prepare_dolma.py (2048-token rows, EOS per document, document-start targets masked). Evaluation sets
are kept identical to the Dolma 3 runs so scores compare directly: held.json (held-out Dolma 3) and wikitext.json are
copied, and training rows that share any aligned 16-token block with a WikiText window are dropped. held-dolmino.json
holds held-out Dolmino documents (the new training distribution).
"""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys

from huggingface_hub import HfApi, hf_hub_download
import numpy as np
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent))
from olmo.prepare_dolma import BASE, BASE_REV, HELD, OUT as DOLMA_OUT, RESERVED, TARGETS, WIDTH

MIX, MIX_REV = 'allenai/dolma3_dolmino_mix-100B-1025', 'f23942ae8a8114af6e992efe8188ce8c531acd16'
OUT, PER_SHARD = Path('outputs/olmo/data-dolmino'), TARGETS // 64  # cap per file so no single file dominates


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE, revision=BASE_REV); eos = tok.eos_token_id
    files = [(s.rfilename, s.size) for s in HfApi().dataset_info(MIX, revision=MIX_REV, files_metadata=True).siblings if s.rfilename.endswith('.zst')]
    p = np.array([s for _, s in files], dtype=float); p /= p.sum()
    order = np.random.default_rng(717).choice(len(files), len(files), replace=False, p=p)  # size-weighted, without replacement
    stream, starts, held, used, held_left, skipped = [], [], [], [], HELD, 0
    for i in order:
        if len(stream) >= 1.05 * TARGETS + 4 * WIDTH * 64: break  # margin for masked starts and dropped rows
        name = files[i][0]; path = hf_hub_download(MIX, name, revision=MIX_REV, repo_type='dataset')
        proc = subprocess.Popen(['zstd', '-dc', str(Path(path).resolve())], stdout=subprocess.PIPE, text=True); took = 0
        for line in proc.stdout:
            d = json.loads(line); text = d['text']
            if len(text) < 2: continue
            ids = tok(text[:40000], add_special_tokens=False, split_special_tokens=True).input_ids[:WIDTH-1]
            if max(ids, default=0) >= RESERVED: skipped += 1; continue  # literal special-token text maps to a reserved id
            ids.append(eos)
            if int(sha256(text.encode()).hexdigest()[:8], 16) % 100 < 2:
                if held_left > 0:
                    n = min(512, len(ids)-1, held_left); held.append({'id': name + ':' + str(d.get('id')), 'ids': ids[:n+1]}); held_left -= n
                continue
            starts.extend([True] + [False]*(len(ids)-1)); stream.extend(ids); took += len(ids)
            if took >= PER_SHARD: break
        proc.kill(); proc.wait(); used.append((name, took)); print(len(used), name, took, len(stream), flush=True)
    assert held_left == 0, held_left
    n_rows = len(stream) // WIDTH
    x = np.array(stream[:n_rows*WIDTH], dtype=np.int32).reshape(n_rows, WIDTH)
    mask = ~np.array(starts[:n_rows*WIDTH]).reshape(n_rows, WIDTH); mask[:, 0] = False
    wiki = json.loads((DOLMA_OUT/'wikitext.json').read_text())
    grams = {np.array(w['ids'][j:j+16], dtype=np.int32).tobytes() for s in wiki.values() for w in s for j in range(242)}
    keep = np.array([not any(b.tobytes() in grams for b in r.reshape(-1, 16)) for r in x])
    print(f'dropped {int((~keep).sum())} of {n_rows} rows sharing a 16-token block with a WikiText window', flush=True)
    x, mask = x[keep], mask[keep]
    cum = np.cumsum(mask.sum(1)); assert cum[-1] >= TARGETS, int(cum[-1]); rows = int(np.searchsorted(cum, TARGETS)) + 1
    x, mask = x[:rows], mask[:rows].copy()
    extra = int(mask.sum()) - TARGETS; last = mask[-1].nonzero()[0]; mask[-1, last[len(last)-extra:]] = False
    assert mask.sum() == TARGETS, (int(mask.sum()), extra)
    np.save(OUT/'train.npy', x); np.save(OUT/'targets.npy', mask)
    (OUT/'held-dolmino.json').write_text(json.dumps(held)); (OUT/'shards.json').write_text(json.dumps(used))
    for f in ['held.json', 'wikitext.json']: shutil.copy(DOLMA_OUT/f, OUT/f)
    top = {}
    for n, t in used: k = n.split('/')[1]; top[k] = top.get(k, 0) + t
    print('top sources (tokens):', sorted(top.items(), key=lambda kv: -kv[1])[:12])
    print('rows', rows, 'targets', int(mask.sum()), 'held-dolmino docs', len(held), 'files', len(used), 'docs skipped for reserved ids', skipped)
    for f in ['train.npy', 'targets.npy', 'held.json', 'held-dolmino.json', 'wikitext.json']:
        print(f, sha256((OUT/f).read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
