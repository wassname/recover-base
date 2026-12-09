"""One ascent direction per block matrix; sharpness uses the loss and first-order change at the stored precision."""
from contextlib import contextmanager
import math

import torch
from torch.nn import functional as F


class SplitLinear(torch.autograd.Function):
    """Compute x(W + ε)ᵀ without rounding W + ε to bf16. Both products accumulate in fp32."""
    @staticmethod
    def forward(ctx, x, w, e):
        ctx.save_for_backward(x,w,e); a = x.reshape(-1,x.shape[-1])
        mm = lambda b: torch.mm(a,b.T,out_dtype=torch.float32) if a.is_cuda else a.float() @ b.float().T
        return (mm(w)+mm(e)).to(x.dtype).reshape(*x.shape[:-1],w.shape[0])

    @staticmethod
    def backward(ctx, dy):
        x,w,e = ctx.saved_tensors; d = dy.reshape(-1,dy.shape[-1]); a = x.reshape(-1,x.shape[-1])
        dx = ((d@w).float()+(d@e).float()).to(x.dtype).reshape_as(x) if ctx.needs_input_grad[0] else None
        return dx, d.T@a if ctx.needs_input_grad[1] else None, None


@contextmanager
def perturbed(model, matrices, rho, measure=False):
    old, actual, ideal = [], [], []
    try:
        for name, p in matrices:
            w = p.detach(); g = p.grad.detach().float(); gn = g.norm(); wn = w.float().norm()
            scale = torch.where(gn>0, rho*wn/gn, 0.); e = (scale*g).to(w.dtype)
            if measure:
                actual.append(torch.dot(g.flatten(),e.float().flatten())); ideal.append(rho*wn*gn)
            mod = model.get_submodule(name.rsplit('.',1)[0]); assert mod.bias is None and 'forward' not in mod.__dict__
            old.append((mod,p,p.data_ptr(),p._version)); mod.forward = lambda x,p=p,e=e: SplitLinear.apply(x,p,e)
        dots = (torch.stack(actual).sum().item(), torch.stack(ideal).sum().item()) if measure else (None,None)
        yield dots
    finally:
        for mod,p,ptr,version in old:
            del mod.forward
            assert p.data_ptr()==ptr and p._version==version  # the original weight was never written


def probe_loss(model, docs):
    return sum(F.cross_entropy(model(a,use_cache=False).logits[0,:-1].float(), a[0,1:], reduction='sum') for a in docs)/sum(a.shape[1]-1 for a in docs)


def sharpness(model, matrices, docs, rho=None):
    was = model.training; model.eval(); model.zero_grad(set_to_none=True)
    n = sum(a.shape[1]-1 for a in docs); clean = 0.
    for a in docs:
        piece = probe_loss(model,[a]) * ((a.shape[1]-1)/n); piece.backward(); clean += piece.item()
    def at(radius):
        with perturbed(model,matrices,radius,True) as (dot,ideal), torch.no_grad(): rise = probe_loss(model,docs).item()-clean
        return radius,clean,rise,dot,ideal
    kernel_offset = at(0.)[2]
    print(f'SAM zero-perturbation kernel offset {kernel_offset:+.6f} nats (ordinary NLL {clean:.5f})',flush=True)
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
