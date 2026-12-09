"""Post-hoc size control: soft-threshold Instruct without seeing Base or any training gradient."""
import math

import numpy as np
import torch


@torch.no_grad()
def threshold_control(matrices, w0, wb, trained, out, log):
    rng=np.random.default_rng(717); records=[]
    def tangent_sq(w,d):
        return (d.square().sum()-(d*w).sum().square()/w.square().sum()).clamp_min(0).item()
    for kind in trained:
        group=[(n,p) for n,p in matrices if n.split('.')[-2]==kind]; desired=den=0.; samples=[]
        for n,p in group:
            w=w0[n].to(p.device,torch.float32); desired+=tangent_sq(w,p.float()-w); den+=w.square().sum().item()
            wi=w.flatten(); idx=rng.integers(wi.numel(),size=min(32768,wi.numel())); samples.append(wi[idx].abs().cpu().numpy())
        target=math.sqrt(desired/den); z=np.array(samples,dtype=np.float64); zz=(z*z).sum(1)
        def relative(t):
            d=np.minimum(z,t); return np.sqrt(max(0.,((d*d).sum(1)-(d*z).sum(1)**2/zz).sum()/zz.sum()))
        lo=0.; hi=None
        for t in np.geomspace(z.max()*1e-7,z.max(),90):
            if relative(t)>=target: hi=t; break
            lo=t
        if hi is None:
            log(f'Threshold control: {kind} has no lower-branch size match on the calibration sample (target {target:.5f}).'); continue
        for _ in range(24):
            mid=(lo+hi)/2
            if relative(mid)<target: lo=mid
            else: hi=mid
        actual=b2=b02=0.
        for n,p in group:
            w=w0[n].to(p.device,torch.float32); base=wb[n].to(p.device,torch.float32); shrunk=w.sign()*(w.abs()-hi).clamp_min(0)
            actual+=tangent_sq(w,shrunk-w); b=base/base.norm(); b2+=(shrunk/shrunk.norm()-b).square().sum().item(); b02+=(w/w.norm()-b).square().sum().item()
        records.append((kind,hi,target,math.sqrt(actual/den),1-trained[kind][2],1-math.sqrt(b2/b02)))
    header='type\tthreshold\ttrained_tangent_move\tcontrol_tangent_move\ttrained_direction_progress\tcontrol_direction_progress'
    text=header+'\n'+''.join('\t'.join(map(str,row))+'\n' for row in records); (out/'threshold-control.tsv').write_text(text)
    log('\n## Soft threshold at matched tangential displacement\n\nLower threshold fit per type on sampled Instruct entries; achieved sizes and direction progress evaluated on all entries.\n\n```tsv\n'+text+'```')
