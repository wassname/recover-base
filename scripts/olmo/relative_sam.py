"""One ascent direction per block matrix; sharpness uses the loss and first-order change at the stored precision."""
from contextlib import contextmanager
import math

import torch
from torch.nn import functional as F


@contextmanager
def perturbed(matrices, rho, measure=False):
    old, actual, ideal = [], [], []
    try:
        for _, p in matrices:
            w = p.detach(); g = p.grad.detach().float(); gn = g.norm(); wn = w.float().norm()
            scale = torch.where(gn>0, rho*wn/gn, 0.)
            trial = (w.float() + scale*g).to(w.dtype)
            if measure:
                actual.append(torch.dot(g.flatten(), (trial.float()-w.float()).flatten())); ideal.append(rho*wn*gn)
            old.append((p,w)); p.data = trial
        dots = (torch.stack(actual).sum().item(), torch.stack(ideal).sum().item()) if measure else (None,None)
        yield dots
    finally:
        for p,w in old:
            p.data = w  # restore the untouched storage, not an inverse bf16 addition
            assert p.data_ptr()==w.data_ptr()


def probe_loss(model, docs):
    return sum(F.cross_entropy(model(a,use_cache=False).logits[0,:-1].float(), a[0,1:], reduction='sum') for a in docs)/sum(a.shape[1]-1 for a in docs)


def sharpness(model, matrices, docs, rho=None):
    was = model.training; model.eval(); model.zero_grad(set_to_none=True)
    n = sum(a.shape[1]-1 for a in docs); clean = 0.
    for a in docs:
        piece = probe_loss(model,[a]) * ((a.shape[1]-1)/n); piece.backward(); clean += piece.item()
    def at(radius):
        with perturbed(matrices,radius,True) as (dot,ideal), torch.no_grad(): rise = probe_loss(model,docs).item()-clean
        return radius,clean,rise,dot,ideal
    if rho is None:
        lo,hi = 0.,None; radius = 0.001
        for _ in range(24):
            r = at(radius); assert math.isfinite(r[2]), r
            if 0.05<=r[2]<=0.1: break
            if r[2]>0.1: hi=radius
            else: lo=radius
            radius = (lo+hi)/2 if hi is not None else 2*radius
        else: raise ValueError(f'SAM loss-rise calibration failed: {r}')
    else: r=at(rho)
    model.zero_grad(set_to_none=True); model.train(was); return r
