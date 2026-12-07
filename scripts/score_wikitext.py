"""Evaluate saved adapters on fixed, overlap-screened WikiText windows (no model training)."""
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from torch.nn import functional as F

from prepare_pilot import BASE, CHAT
from prepare_wikitext import WIKI_FILE
from run_pilot import CURVE_DIR, CURVE_STEPS, load
from demo import demo

ORIGINAL = Path('outputs/qwen3-4b-10m/adapter')
TEMPERATURES = (.60, .75, .85, 1., 1.10, 1.20, 1.35, 1.50, 1.75, 2., 2.5, 3.)


def checkpoints():
    """(step, targets, seconds) for the replay to 10M and, if present, its continuation."""
    out = []
    for part in ['replay', 'extend']:
        f = CURVE_DIR/part/'timing.tsv'
        if f.exists():
            out += [(int(s),int(n),float(sec)) for s,n,sec in csv.reader(f.open(), delimiter='\t')]
    assert tuple(s for s,_,_ in out[:len(CURVE_STEPS)]) == CURVE_STEPS and out[len(CURVE_STEPS)-1][1] == 10_000_000
    return out


def adapter_dir(step):
    return CURVE_DIR/('replay' if step <= CURVE_STEPS[-1] else 'extend')/f'step-{step}'


@torch.inference_mode()
def main():
    start = time.monotonic()
    docs = json.loads(WIKI_FILE.read_text()); timing = checkpoints()
    base = load('Qwen/Qwen3-4B-Base',BASE).cuda().eval()
    chat = load('Qwen/Qwen3-4B',CHAT).cuda()
    model = PeftModel.from_pretrained(chat, str(ORIGINAL), adapter_name='original').eval()
    for step,_,_ in timing:
        model.load_adapter(str(adapter_dir(step)), adapter_name=f's{step}', is_trainable=False)
    model.eval()
    # Only hidden states are cached; all KL calculations use the full base head and vocabulary.
    refs = {}; ids = {}
    for split, articles in docs.items():
        for d in articles:
            key = (split,d['title']); x = torch.tensor(d['ids'],device='cuda')[None]
            ids[key] = x; refs[key] = base.model(x, use_cache=False).last_hidden_state[0,:-1].cpu()
    def score(split, name, temperatures):
        rows = []
        if name not in ('base','chat'): model.set_adapter(name)
        with model.disable_adapter() if name=='chat' else torch.inference_mode():
            for d in docs[split]:
                key = (split,d['title']); x = ids[key]; y = x[0,1:]; hr = refs[key].cuda()
                hc = hr if name=='base' else chat.model(x,use_cache=False).last_hidden_state[0,:-1]
                sums = torch.zeros((len(temperatures),2),device='cuda',dtype=torch.float64)
                for i in range(0,len(y),64):
                    ref = base.lm_head(hr[i:i+64]).float().log_softmax(-1); prob=ref.exp()
                    logits = (base if name=='base' else chat).lm_head(hc[i:i+64]).float()
                    for j,temp in enumerate(temperatures):
                        lp=(logits/temp).log_softmax(-1)
                        sums[j,0]+=(prob*(ref-lp)).sum(); sums[j,1]+=F.nll_loss(lp,y[i:i+64],reduction='sum')
                for temp,(kl,nll) in zip(temperatures,sums.tolist(),strict=True):
                    assert np.isfinite(nll+kl) and kl>=-1e-5 and (name!='base' or abs(kl)<1e-7)
                    rows.append((split,d['title'],len(y),name,temp,kl,nll))
        return rows
    val = score('validation','chat',TEMPERATURES)
    best = min(TEMPERATURES,key=lambda t:sum(r[5] for r in val if r[4]==t))
    print('Temperature control: select minimum base KL on validation only:',best,flush=True)
    rows = val + score('test','base',[1.]) + score('test','chat',sorted({1.,best}))
    for name in ['original', *[f's{s}' for s,_,_ in timing]]:
        points=score('test',name,[1.]); rows+=points
        print(name, 'test KL', sum(r[5] for r in points)/sum(r[2] for r in points), flush=True)
    with (CURVE_DIR/'scores.tsv').open('w') as f:
        w=csv.writer(f, delimiter='\t', lineterminator='\n'); w.writerow(['split','title','targets','model','temperature','kl_sum','nll_sum']); w.writerows(rows)
    print('Total scoring seconds, including model loading:', round(time.monotonic()-start,2),flush=True)
    last = timing[-1]; model.set_adapter(f's{last[0]}'); demo(model, f'Recovered (step {last[0]}, {last[1]/1e6:.1f}M targets)')


if __name__ == '__main__':
    main()
