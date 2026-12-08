"""Premise check for the merged-weight constraints (AGENTS.md ladder), no training.

Is Instruct's weight larger than Base's in each rung's metric? Metrics come from K-FAC factors of the pre-training
NLL on Dolma 3 (labels sampled from the model: true Fisher), measured at Instruct (what a real recovery has) and,
as an oracle view, at Base. For each linear matrix W and metric (A = input covariance, G = output-gradient covariance):
  rung 1  ||W||_F                  rung 2  sigma_max(W)
  rung 3  sum_ij g_i W_ij^2 a_j    rung 4  tr(G W A W^T) and sigma_max(G^1/2 W A^1/2)
  rung 5  tr(A) tr(G), the Fisher trace of the model itself (sharpness of its own NLL)
"""
import csv
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))
from olmo.prepare_dolma import BASE, BASE_REV, INSTRUCT, INSTRUCT_REV, OUT as DATA
from run_pilot import ALL_LINEAR, load

OUT = Path('outputs/olmo/curvature-premise.tsv')
ROWS, CHUNK, GROUP = 32, 512, 4


def factors(model, layers, x):
    stats, handles = {}, []
    for l in layers:
        for name, mod in model.model.layers[l].named_modules():
            if name.split('.')[-1] not in ALL_LINEAR: continue
            key = (l, name)
            def fwd(m, inp, out, key=key):
                with torch.no_grad():
                    a = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                    if key+('A',) in stats: stats[key+('A',)].addmm_(a.T, a)
                    else: stats[key+('A',)] = a.T @ a
                def hook(g, key=key):
                    with torch.no_grad():
                        g = g.reshape(-1, g.shape[-1]).float()
                        if key+('G',) in stats: stats[key+('G',)].addmm_(g.T, g)
                        else: stats[key+('G',)] = g.T @ g
                if out.requires_grad: out.register_hook(hook)
            handles.append(mod.register_forward_hook(fwd))
    handles.append(model.model.embed_tokens.register_forward_hook(lambda m, i, o: o.requires_grad_(True)))
    gen = torch.Generator(device='cuda').manual_seed(717); n = 0
    for ids in np.asarray(x[:ROWS]).reshape(-1, CHUNK):
        a = torch.tensor(ids, dtype=torch.long, device='cuda')[None]
        logits = model(input_ids=a, use_cache=False).logits[0].float()
        with torch.no_grad(): y = torch.multinomial(logits.softmax(-1), 1, generator=gen)[:,0]
        F.cross_entropy(logits, y, reduction='sum').backward(); n += a.shape[1]
    for h in handles: h.remove()
    return {k: v/n for k, v in stats.items()}


def sqrtm(c):
    lam, u = torch.linalg.eigh(c); return (u * lam.clamp_min(0).sqrt()) @ u.T


def main():
    instruct, base = load(INSTRUCT, INSTRUCT_REV).cuda().eval(), load(BASE, BASE_REV).cuda().eval()
    for m in (instruct, base):
        for p in m.parameters(): p.requires_grad_(False)
    x = np.load(DATA/'train.npy', mmap_mode='r'); rows = []
    pi, pb = dict(instruct.named_parameters()), dict(base.named_parameters())
    for start in range(0, len(instruct.model.layers), GROUP):
        layers = range(start, start+GROUP)
        for at, model in (('instruct', instruct), ('base', base)):
            s = factors(model, layers, x)
            for (l, name, f) in [k for k in s if k[2] == 'A']:
                A, G = s[(l, name, 'A')], s[(l, name, 'G')]; key = f'model.layers.{l}.{name}.weight'
                ws = {'instruct': pi[key].float(), 'base': pb[key].float()}; ws['base_minus_instruct'] = ws['base'] - ws['instruct']
                rA, rG = sqrtm(A), sqrtm(G); a, g = A.diagonal(), G.diagonal()
                rows.append((at, f'{l}.{name}', 'fisher_trace', 'model', (A.trace()*G.trace()).item()))
                for wn, w in ws.items():
                    vals = {'frobenius': w.norm().item(), 'sigma_max': torch.linalg.matrix_norm(w, ord=2).item(),
                            'diag_kfac': (g[:,None] * w.square() * a[None,:]).sum().item(), 'kfac_trace': ((G @ w) * (w @ A)).sum().item(),
                            'kfac_sigma_max': torch.linalg.matrix_norm(rG @ w @ rA, ord=2).item()}
                    rows += [(at, f'{l}.{name}', q, wn, v) for q, v in vals.items()]
            del s; torch.cuda.empty_cache()
        print('blocks', start, 'to', start+GROUP-1, 'done', flush=True)
    with OUT.open('w') as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n'); w.writerow(['metric_from','matrix','quantity','weights','value']); w.writerows(rows)
    import collections
    v = collections.defaultdict(dict)
    for at, mat, q, wn, val in rows: v[at, q][mat, wn] = val
    for at in ('instruct', 'base'):
        mats = sorted({m for (m, wn) in v[at, 'frobenius']})
        for q in ('frobenius', 'sigma_max', 'diag_kfac', 'kfac_trace', 'kfac_sigma_max'):
            r = np.array([v[at, q][m, 'instruct'] / v[at, q][m, 'base'] for m in mats])
            print(f'metric at {at:8s} {q:15s}: Instruct/Base median {np.median(r):.4f}, IQR {np.quantile(r,.25):.4f}-{np.quantile(r,.75):.4f}, Instruct larger in {np.mean(r > 1):.0%} of {len(r)}')
    ft = {at: np.array([v[at, 'fisher_trace'][m, 'model'] for m in mats]) for at in ('instruct', 'base')}
    r = ft['instruct'] / ft['base']
    print(f'Fisher trace, each model on its own NLL: Instruct/Base median {np.median(r):.3f}, IQR {np.quantile(r,.25):.3f}-{np.quantile(r,.75):.3f}, Instruct larger in {np.mean(r > 1):.0%}')
    print(OUT)


if __name__ == '__main__':
    main()
