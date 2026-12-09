"""Fresh one-pass pool for 40M supervised targets after chat wrapping; reuse the original eval windows."""
from array import array
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
from pathlib import Path
import shutil

from huggingface_hub import HfApi, hf_hub_url
import numpy as np
import pyarrow as pa
import requests
from transformers import AutoTokenizer

from prepare_dolma import BASE, BASE_REV, DOLMA, DOLMA_REV, OUT as OLD, RESERVED, WIDTH

OUT = OLD.parent/'data-fresh40m'
N_SHARDS, SEED, PER_FILE = 128, 718, 320_000


def main():
    OUT.mkdir(exist_ok=True); cached = OUT/'parts'; cached.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE, revision=BASE_REV, local_files_only=True)
    old = {k for k,_ in json.loads((OLD/'shards.json').read_text())}
    files = [(f.rfilename,f.size) for f in HfApi().dataset_info(DOLMA,revision=DOLMA_REV,files_metadata=True).siblings if f.rfilename.endswith('.zst') and f.rfilename not in old]
    sizes = np.array([s for _,s in files],dtype=float); indices = sorted(np.random.default_rng(SEED).choice(len(files),N_SHARDS,replace=False,p=sizes/sizes.sum()))
    chosen = [files[i][0] for i in indices]; assert len(old)==64 and not set(chosen)&old
    def sample(k):
        path=cached/f'{k:03d}.npy'; name=chosen[k]
        if not path.exists():
            stream=array('i'); url=hf_hub_url(DOLMA,name,revision=DOLMA_REV,repo_type='dataset')
            with requests.get(url,stream=True,timeout=(15,90)) as resp:
                resp.raise_for_status()
                with io.TextIOWrapper(io.BufferedReader(pa.CompressedInputStream(resp.raw,'zstd'))) as reader:
                    for line in reader:
                        text=json.loads(line)['text']
                        if len(text)<2 or int(sha256(text.encode()).hexdigest()[:8],16)%100<2: continue
                        ids=tok(text[:40000],add_special_tokens=False,split_special_tokens=True).input_ids[:WIDTH-1]
                        if max(ids,default=0)>=RESERVED: continue
                        stream.extend(ids); stream.append(tok.eos_token_id)
                        if len(stream)>=PER_FILE: break
            with path.with_suffix('.tmp').open('wb') as f: np.save(f,np.asarray(stream,dtype=np.int32))
            path.with_suffix('.tmp').replace(path); print(k,name,len(stream),flush=True)
        return path
    with ThreadPoolExecutor(max_workers=6) as pool: paths=list(pool.map(sample,range(N_SHARDS)))
    arrays=[np.load(p) for p in paths]; raw=np.concatenate(arrays); x=raw[:len(raw)//WIDTH*WIDTH].reshape(-1,WIDTH)
    wiki=json.loads((OLD/'wikitext.json').read_text()); held=json.loads((OLD/'held.json').read_text()); blocks=set()
    for doc in [*held,*wiki['test'],*wiki['validation']]:
        ids=np.array(doc['ids'],dtype=np.int32); blocks.update(ids[i:i+16].tobytes() for i in range(len(ids)-15))
    ok=np.array([not any(chunk.tobytes() in blocks for chunk in row.reshape(-1,16)) for row in x]); x=x[ok]; mask=np.ones_like(x,dtype=bool); mask[:,0]=False; mask[:,1:] = x[:,:-1] != tok.eos_token_id
    assert int(mask.sum())>40_100_000, (len(raw),mask.sum(),ok.sum())
    np.save(OUT/'train.npy',x); np.save(OUT/'targets.npy',mask)
    for f in ('held.json','wikitext.json'): shutil.copyfile(OLD/f,OUT/f)
    (OUT/'shards.json').write_text(json.dumps(list(zip(chosen,map(len,arrays))),indent=2)); manifest=dict(revision=DOLMA_REV,seed=SEED,shards=N_SHARDS,excluded_previous_shards=len(old),per_file=PER_FILE,overlap_rows_removed=int((~ok).sum()),rows=len(x),targets=int(mask.sum()),sha256={f:sha256((OUT/f).read_bytes()).hexdigest() for f in ('train.npy','targets.npy','held.json','wikitext.json','shards.json')})
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)); print(manifest,flush=True)


if __name__=='__main__': main()
