"""Loss landscape between Chat and Base, no training.

1. Straight path W(t) = Chat + t*(Base - Chat): FineWeb NLL (held-out validation) and WikiText KL to Base.
2. FineWeb gradient at Chat and at Base: is Base nearer a minimum? Does Chat's descent direction point at Base?
"""
import csv
import json

import numpy as np
import torch
from torch.nn import functional as F

from prepare_pilot import BASE, CHAT, DATA
from prepare_wikitext import WIKI_FILE
from run_pilot import load
from demo import demo

OUT = DATA.parent/'probe-path'
T_GRID = (0, .02, .05, .1, .25, .5, .75, .9, .95, .98, 1)
GRAD_ROWS = 32  # 2048-token FineWeb training rows, ~65k targets


def main():
    OUT.mkdir(exist_ok=True)
    chat = load('Qwen/Qwen3-4B', CHAT).cuda().eval(); base = load('Qwen/Qwen3-4B-Base', BASE).cuda().eval()
    names = [n for n, _ in chat.named_parameters()]
    pc, pb = dict(chat.named_parameters()), dict(base.named_parameters())
    held = json.loads((DATA/'held.json').read_text())['validation']; wiki = json.loads(WIKI_FILE.read_text())['test']
    x, mask = (np.load(DATA/p, mmap_mode='r') for p in ('train.npy', 'targets.npy'))
    rows = []

    # Gradients of FineWeb training loss (mean per target) at Chat and Base, same rows.
    def grad(model):
        model.zero_grad(set_to_none=True); model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        n = int(mask[:GRAD_ROWS].sum())
        for ids, keep in zip(x[:GRAD_ROWS], mask[:GRAD_ROWS], strict=True):
            a = torch.tensor(ids.copy(), dtype=torch.long, device='cuda'); y = a.masked_fill(~torch.tensor(keep.copy(), device='cuda'), -100)[1:]
            logits = model(input_ids=a[None], use_cache=False).logits[0,:-1].float()
            (F.cross_entropy(logits, y, ignore_index=-100, reduction='sum')/n).backward()
        model.gradient_checkpointing_disable()
        return {k: p.grad.float() for k, p in model.named_parameters()}
    for label, model in [('chat', chat), ('base', base)]:
        g = grad(model)
        for k in names:
            d = (pb[k].float() - pc[k].float())
            rows.append((label, k, 'grad_sq', g[k].square().sum().item()))
            rows.append((label, k, 'grad_dot_diff', (g[k]*d).sum().item()))
            if label == 'chat': rows.append(('ref', k, 'diff_sq', d.square().sum().item()))
        del g; model.zero_grad(set_to_none=True)
        print(label, 'gradient done', flush=True)

    # Straight path. Base's own log-probs are the KL reference, cached on the GPU in fp16 (~4.7 GB).
    with torch.inference_mode():
        ref = [base(torch.tensor(d['ids'], device='cuda')[None], use_cache=False).logits[0,:-1].float().log_softmax(-1).half() for d in wiki]
        c0 = {k: pc[k].detach().clone() for k in names}
        for t in T_GRID:
            for k in names:
                pc[k].copy_((c0[k].float() + t*(pb[k].float() - c0[k].float())).to(pc[k].dtype))
            nll = n = 0.
            for d in held:
                a = torch.tensor(d['ids'], device='cuda')[None]
                nll += F.cross_entropy(chat(a, use_cache=False).logits[0,:-1].float(), a[0,1:], reduction='sum').item(); n += a.shape[1]-1
            kl = wn = wl = 0.
            for d, r in zip(wiki, ref, strict=True):
                a = torch.tensor(d['ids'], device='cuda')[None]; lp = chat(a, use_cache=False).logits[0,:-1].float().log_softmax(-1); r = r.float()
                kl += (r.exp()*(r-lp)).sum().item(); wl += -lp.gather(1, a[0,1:,None]).sum().item(); wn += a.shape[1]-1
            rows += [('path', str(t), 'fineweb_nll', nll/n), ('path', str(t), 'wikitext_kl', kl/wn), ('path', str(t), 'wikitext_nll', wl/wn)]
            print(f't={t}: FineWeb NLL {nll/n:.4f}  WikiText KL {kl/wn:.4f}  WikiText NLL {wl/wn:.4f}', flush=True)
            if t == .5: demo(chat, 'Chat + 0.5 (Base - Chat), halfway on the straight line')
    with (OUT/'probe.tsv').open('w') as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n'); w.writerow(['who','where','quantity','value']); w.writerows(rows)
    print(OUT/'probe.tsv')


if __name__ == '__main__':
    main()
