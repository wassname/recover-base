"""One 128-target plain-text window from each of 1,000 documents outside both training shard sets."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import requests
from huggingface_hub import HfApi, hf_hub_url
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_olmo import BASE, BASE_REV, DOLMA, DOLMA_REV, OUT, RESERVED

QUOTAS = dict(common_crawl=500, olmocr_science_pdfs=200, stack_edu=160, finemath=60, rpj=60, dolma1_7=20)
DEST = OUT.parent/'stage1-eval-1000.json'


def main():
    dirs = [OUT, OUT.parent/'data-fresh40m']
    used = {k for d in dirs for k,_ in json.loads((d/'shards.json').read_text())}
    train_blocks = {b.tobytes() for d in dirs for b in np.load(d/'train.npy', mmap_mode='r').reshape(-1,16)}
    files = {f.rfilename:f.size for f in HfApi().dataset_info(DOLMA,revision=DOLMA_REV,files_metadata=True).siblings}; rng = np.random.default_rng(719)
    tok = AutoTokenizer.from_pretrained(BASE, revision=BASE_REV,local_files_only=True); jobs = []
    for src, quota in QUOTAS.items():
        options = sorted(f for f in files if f.endswith('.zst') and f not in used and f.split('/')[1].split('-')[0]==src)
        sizes = np.array([files[f] for f in options],dtype=float)
        for i, name in enumerate(rng.choice(options, size=8, replace=False, p=sizes/sizes.sum())):
            jobs.append((src,str(name),quota//8+(i<quota%8)))
    def sample(job):
        src,name,count = job; out = []; seen = set()
        with requests.get(hf_hub_url(DOLMA,name,revision=DOLMA_REV,repo_type='dataset'),stream=True,timeout=(15,90)) as resp:
            resp.raise_for_status()
            with io.TextIOWrapper(io.BufferedReader(pa.CompressedInputStream(resp.raw,'zstd'))) as f:
                for line in f:
                    d=json.loads(line); h=sha256(d['text'].encode()).hexdigest()
                    if h in seen: continue
                    ids=tok(d['text'][:40000],add_special_tokens=False,split_special_tokens=True).input_ids
                    if len(ids)<129: continue
                    i=int(h[:16],16)%(len(ids)-128); ids=ids[i:i+129]; a=np.array(ids,dtype=np.int32)
                    if max(ids)>=RESERVED or any(a[j:j+16].tobytes() in train_blocks for j in range(len(a)-15)): continue
                    seen.add(h); out.append(dict(source=src,shard=name,id=str(d['id']),text_hash=h,offset=i,ids=ids))
                    if len(out)==count: break
        assert len(out)==count,name
        return out
    with ThreadPoolExecutor(max_workers=8) as pool: docs=[d for group in pool.map(sample,jobs) for d in group]
    assert len({d['text_hash'] for d in docs})==len({tuple(d['ids']) for d in docs})==len(docs)==1000
    assert Counter(d['source'] for d in docs)==QUOTAS
    DEST.write_text(json.dumps(docs)); print(DEST, sha256(DEST.read_bytes()).hexdigest(), QUOTAS, flush=True)


if __name__=='__main__': main()
