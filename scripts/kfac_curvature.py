"""Where does Base - Chat sit in the curvature of Chat's FineWeb loss? Does deleting flat components move Chat toward Base?

K-FAC for each MLP matrix W (out x in): Fisher ~ A (x) G, with A = E[x x^T] over the matrix's inputs and
G = E[g g^T] over gradients at its outputs, labels sampled from Chat (true Fisher). In the eigenbases,
component (i, j) of U_G^T W U_A has curvature lambda_G[i] * lambda_A[j]. Following Merullo et al., an edit
removes the lowest-curvature components of Chat's own weights. No Base, no training.
"""
import csv
import json

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from prepare_pilot import BASE, CHAT, DATA
from prepare_wikitext import WIKI_FILE
from run_pilot import CURVE_DIR, load
from score_wikitext import TEMPERATURES
from demo import demo

OUT = DATA.parent/'kfac'
ROWS = 128                      # FineWeb training rows of 2048 tokens: ~262k positions
GROUP = 6                       # blocks per covariance pass (GPU memory)
CHUNK = 512                     # tokens per backward pass; each 2048-token row is split in four
QUANTILES = (.01, .05, .10, .25, .50, .75, .90)
EDITS = (('low', .01), ('low', .05), ('low', .10), ('low', .25), ('low', .50), ('random', .10), ('random', .50))
LORA = CURVE_DIR/'extend'/'step-4894'


def covariances(model, layers, x):
    """Accumulate K-FAC factors for gate/up/down of the given blocks."""
    stats = {}; handles = []
    for l in layers:
        mlp = model.model.layers[l].mlp
        for name in ('gate_proj', 'up_proj', 'down_proj'):
            mod = mlp.get_submodule(name); key = (l, name)
            def fwd(m, inp, out, key=key):
                with torch.no_grad():
                    a = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                    if key+('A',) in stats: stats[key+('A',)].addmm_(a.T, a)
                    else: stats[key+('A',)] = a.T @ a
                def grad_hook(g, key=key):
                    with torch.no_grad():
                        g = g.reshape(-1, g.shape[-1]).float()
                        if key+('G',) in stats: stats[key+('G',)].addmm_(g.T, g)
                        else: stats[key+('G',)] = g.T @ g
                if out.requires_grad: out.register_hook(grad_hook)
            handles.append(mod.register_forward_hook(fwd))
    handles.append(model.model.embed_tokens.register_forward_hook(lambda m, i, o: o.requires_grad_(True)))
    gen = torch.Generator(device='cuda').manual_seed(717); n = 0
    for ids in np.asarray(x[:ROWS]).reshape(-1, CHUNK):
        a = torch.tensor(ids.copy(), dtype=torch.long, device='cuda')[None]
        logits = model(input_ids=a, use_cache=False).logits[0].float()
        with torch.no_grad():
            y = torch.multinomial(logits.softmax(-1), 1, generator=gen)[:,0]
        F.cross_entropy(logits, y, reduction='sum').backward(); n += a.shape[1]
        if n <= 3*CHUNK: print('chunk', n//CHUNK, 'GPU GiB allocated', round(torch.cuda.memory_allocated()/2**30, 2), flush=True)
    for h in handles: h.remove()
    return {k: v/n for k, v in stats.items()}


def main():
    OUT.mkdir(exist_ok=True)
    chat = load('Qwen/Qwen3-4B', CHAT).cuda().eval()
    for p in chat.parameters(): p.requires_grad_(False)
    x = np.load(DATA/'train.npy', mmap_mode='r')
    eig = {}  # (layer, proj) -> (lamG, UG, lamA, UA) on CPU, fp32
    for start in range(0, 36, GROUP):
        layers = range(start, start+GROUP); s = covariances(chat, layers, x)
        for l in layers:
            for name in ('gate_proj', 'up_proj', 'down_proj'):
                parts = []
                for f in ('G', 'A'):
                    lam, u = torch.linalg.eigh(s.pop((l, name, f))); parts += [lam.clamp_min(0).float().cpu(), u.float().cpu()]
                eig[l, name] = tuple(parts)
        del s; torch.cuda.empty_cache(); print('blocks', start, 'to', start+GROUP-1, 'eigendecomposed', flush=True)

    base = load('Qwen/Qwen3-4B-Base', BASE).cuda().eval(); lora = load_file(str(LORA/'adapter_model.safetensors'))
    rows = []
    def rotated(m, lG, uG, lA, uA):
        return uG.T @ m @ uA
    def shares(mt, c, thresholds):
        e = mt.square(); tot = e.sum()
        return [(e[c <= t].sum()/tot).item() for t in thresholds]
    for (l, name), (lG, uG, lA, uA) in eig.items():
        lG, uG, lA, uA = (t.cuda() for t in (lG, uG, lA, uA))
        c = lG[:,None]*lA[None,:]; flat = c.flatten()
        k = [max(1, int(q*flat.numel())) for q in QUANTILES]; th = [flat.kthvalue(kk).values.item() for kk in k]
        w = chat.model.layers[l].mlp.get_submodule(name).weight.float()
        d = base.model.layers[l].mlp.get_submodule(name).weight.float() - w
        mats = {'base_minus_chat': d, 'chat_weights': w}
        key = f'base_model.model.model.layers.{l}.mlp.{name}'
        if f'{key}.lora_A.weight' in lora:
            mats['lora_update_40m'] = 2.0 * lora[f'{key}.lora_B.weight'].float().cuda() @ lora[f'{key}.lora_A.weight'].float().cuda()
        for label, m in mats.items():
            for q, v in zip(QUANTILES, shares(rotated(m, lG, uG, lA, uA), c, th), strict=True):
                rows.append(('diagnostic', label, f'{l}.{name}', q, v))
            rows.append(('diagnostic', label, f'{l}.{name}', 'norm_sq', m.square().sum().item()))
    del lora; torch.cuda.empty_cache()
    print('diagnostic done', flush=True)

    docs = json.loads(WIKI_FILE.read_text()); held = json.loads((DATA/'held.json').read_text())['validation']
    @torch.inference_mode()
    def evaluate(label):
        def kl_at(split, temps):
            tot = torch.zeros((len(temps), 2), dtype=torch.float64, device='cuda'); n = 0
            for d in docs[split]:
                a = torch.tensor(d['ids'], device='cuda')[None]; y = a[0,1:]
                ref = base(a, use_cache=False).logits[0,:-1].float().log_softmax(-1); p = ref.exp()
                logits = chat(a, use_cache=False).logits[0,:-1].float(); n += len(y)
                for j, t in enumerate(temps):
                    lp = (logits/t).log_softmax(-1); tot[j,0] += (p*(ref-lp)).sum(); tot[j,1] += F.nll_loss(lp, y, reduction='sum')
            return (tot/n).tolist()
        val = kl_at('validation', TEMPERATURES); t_best = TEMPERATURES[int(np.argmin([v[1] for v in val]))]  # Base-free: lowest NLL
        (kl1, nll1), (klt, nllt) = kl_at('test', (1., t_best))
        fw = n = 0.
        for d in held:
            a = torch.tensor(d['ids'], device='cuda')[None]; fw += F.cross_entropy(chat(a, use_cache=False).logits[0,:-1].float(), a[0,1:], reduction='sum').item(); n += a.shape[1]-1
        rows.extend([('edit', label, 'wikitext_kl', 1., kl1), ('edit', label, 'wikitext_nll', 1., nll1), ('edit', label, 'wikitext_kl_retuned', t_best, klt), ('edit', label, 'fineweb_nll', 1., fw/n)])
        print(f'{label}: WikiText KL {kl1:.4f} (T={t_best} {klt:.4f}), NLL {nll1:.4f}, FineWeb NLL {fw/n:.4f}', flush=True)

    original = {(l, n): chat.model.layers[l].mlp.get_submodule(n).weight.detach().clone().cpu() for l, n in eig}
    evaluate('chat')
    gen = torch.Generator(device='cuda').manual_seed(717)
    for kind, q in EDITS:
        for (l, name), (lG, uG, lA, uA) in eig.items():
            lG, uG, lA, uA = (t.cuda() for t in (lG, uG, lA, uA))
            w0 = original[l, name].cuda().float(); wt = uG.T @ w0 @ uA
            if kind == 'low':
                c = lG[:,None]*lA[None,:]; th = c.flatten().kthvalue(max(1, int(q*c.numel()))).values
                drop = c <= th
            else:
                drop = torch.rand(wt.shape, generator=gen, device='cuda') < q
            mod = chat.model.layers[l].mlp.get_submodule(name)
            mod.weight.data.copy_((w0 - uG @ (wt*drop) @ uA.T).to(mod.weight.dtype))
        evaluate(f'{kind}_{q:g}')
        if (kind, q) == ('low', .05): demo(chat, 'Chat, flattest 5% of MLP curvature components removed')
        for (l, name), w0 in original.items():
            chat.model.layers[l].mlp.get_submodule(name).weight.data.copy_(w0.cuda())

    with (OUT/'kfac.tsv').open('w') as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n'); w.writerow(['part','what','where','q','value']); w.writerows(rows)
    print(OUT/'kfac.tsv')


if __name__ == '__main__':
    main()
