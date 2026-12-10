"""Per-document plain-text NLL and full-vocabulary KL(Base || model); stage-1 weights from OLMo 3 Table 4."""
import csv
from pathlib import Path

import numpy as np
import torch

WEIGHTS = dict(common_crawl=76.1, olmocr_science_pdfs=13.6, stack_edu=6.89, finemath=2.56, rpj=.86, dolma1_7=.04)


@torch.inference_mode()
def score_stage1(docs, base, model, path: Path):
    device = next(model.parameters()).device; sums = {k:np.zeros(3) for k in WEIGHTS}
    with path.open('x') as f:
        rows=csv.writer(f,delimiter='\t'); rows.writerow(['source','doc_id','targets','nll_sum','kl_sum'])
        for group in range(0,len(docs),4):
            ds=docs[group:group+4]; a=torch.tensor([d['ids'] for d in ds],device=device)
            lp=model(a,use_cache=False).logits[:,:-1].float().log_softmax(-1)
            lb=base(a,use_cache=False).logits[:,:-1].float().log_softmax(-1)
            nll=-lp.gather(-1,a[:,1:,None]).sum((1,2))
            kl=(lb.exp()*(lb-lp)).sum((1,2)); n=a.shape[1]-1
            for d,x,y in zip(ds,nll.tolist(),kl.tolist(),strict=True):
                rows.writerow([d['source'],d['id'],n,x,y]); sums[d['source']]+=[n,x,y]
    assert all(s[0]>0 for s in sums.values())
    return np.average([s[1:]/s[0] for s in sums.values()],axis=0,weights=list(WEIGHTS.values()))
