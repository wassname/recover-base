"""OLMo 3 7B Instruct -> Base: LoRA on Dolma 3, scored at checkpoints. One run per method, one curve each.

Question: trained on the base model's own pre-training data, how far back toward Base does Instruct move,
in next-token distribution (KL gap closed) and in hidden states (hidden-state gap closed)?
Gap closed = 1 - D(adapted, Base) / D(Instruct, Base); 0 = unchanged Instruct, 1 = identical to Base.

Methods (identical data order, seed, LR; only the penalty differs):
  plain  LoRA on every linear layer of every block.
  l2     plus OLMo's own pre-training weight decay (AdamW, 0.1 at LR 2.074e-4, per step) applied to the merged
         weights M = W + s B A. The LoRA cannot scale W, so the decay is the gradient of 0.5 ||M||^2 taken on the
         factors, applied outside Adam (decoupled, as in AdamW): B -= c s M A^T, A -= c s B^T M, c = lr * wd.
         The NLL can oppose it, so only components the NLL pays for survive (see AGENTS.md).
         Limit: the decay acts only in the LoRA span, about 0.3-0.8% of ||W||^2 per matrix.
  l2loss the user's design: (lam/2) sum ||W + s B A||_F^2 added to the loss, so its gradient goes through Adam with the NLL's
         and the LoRA learns -W wherever the NLL lets it. Gradient (analytic, W frozen): dB = lam s M A^T, dA = lam s B^T M.
         lam is fixed at step 1 so that ||grad penalty|| = ||grad NLL|| over the LoRA factors (neither dominates at the start).
  l2dec  the same penalty on W + s B A, applied as a decoupled step after Adam (AdamW style): A -= c dA, B -= c dB with
         dA, dB the penalty gradients. c is fixed once, at the end of warmup, so that the penalty's step is `--strength`
         times the size of Adam's step on the LoRA factors (measured). Through Adam (l2loss) a steady penalty gradient
         took over the update and cancelled W's top directions; decoupling keeps its share of each update fixed.
  l2full the same decay rate applied to the whole merged weight: M <- (1 - c) M every step, exactly as AdamW decays
         a full weight. W is frozen bf16, so the shrink is kept as one fp32 scalar g on every adapted base layer's
         output (g W x) and on B. The NLL can push back only through the LoRA (rank 32).

    uv run python scripts/olmo/run_curve.py plain          # GPU
    uv run python scripts/olmo/run_curve.py l2 --smoke     # CPU, tiny random model, seconds
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).parent.parent))
from demo import demo
from olmo.prepare_dolma import BASE, BASE_REV, INSTRUCT, INSTRUCT_REV, OUT as DATA, TARGETS
from run_pilot import ALL_LINEAR, load
from score_internals import unit_rms
from score_wikitext import TEMPERATURES

RANK, LR, WARMUP, ROWS_PER_STEP = 32, 1e-4, 50, 4
OLMO_LR, OLMO_WD = 2.074e-4, 0.1  # OLMo 3 7B midtraining peak LR and AdamW weight decay (docs/sources/olmo/)
CKPT_TARGETS = (250_000, 500_000, 1_000_000, 2_000_000, 4_000_000, 8_000_000, 12_000_000, 16_000_000, 20_000_000)
MON_EVERY, KILL_AT, KILL_BELOW = 60, 2_000_000, 0.30  # monitor every ~0.5M targets; stop if KL gap closed < 30% after 2M
PAIR = {'base': (BASE, BASE_REV), 'chat': (INSTRUCT, INSTRUCT_REV), 'cache': Path('outputs/olmo/demo-cache.json')}
CFG = dict(device='cuda', data=DATA, targets=TARGETS, ckpts=CKPT_TARGETS, mon_every=MON_EVERY, kill_at=KILL_AT,
           load_base=lambda: load(BASE, BASE_REV), load_chat=lambda: load(INSTRUCT, INSTRUCT_REV), demo=True)


def main(method, smoke, lam_scale=1.0, max_targets=None):
    if smoke: setup_smoke()
    LAM_SCALE[0] = lam_scale
    out = Path('outputs/olmo/smoke' if smoke else 'outputs/olmo') / (f'run-{method}' + (f'-x{lam_scale:g}' if lam_scale != 1.0 else '') + (f'-{max_targets//10**6}M' if max_targets else '') + ('-shuf' if SHUFFLE else ''))
    out.mkdir(parents=True, exist_ok=True); torch.manual_seed(717)
    def log(s):
        with (out/'run.md').open('a') as f: print(s, file=f)
        print(s, flush=True)
    log(f'\n# OLMo 3 7B Instruct -> Base, LoRA on Dolma 3, method `{method}`\n\n'
        f'SHOULD: KL gap closed rises and levels off; compare with Qwen3-4B on FineWeb (about 65% at 10M). '
        f'Rank {RANK} (alpha {2*RANK}) on {ALL_LINEAR}, all blocks; AdamW lr {LR:g}, {WARMUP}-step warmup then constant; '
        f'{ROWS_PER_STEP} x 2048-token rows per step; seed 717; checkpoints at {CFG["ckpts"]}.\n\n'
        + ('Merged-weight decay: c = %g x %g per step on M = W + sBA, decoupled from Adam. If unopposed by the NLL it shrinks M '
           'in the LoRA span by roughly 5-7%% over the run; Base is about 3.8%% smaller than Instruct. '
           'SHOULD: the median ||M||/||W_instruct|| logged below falls below 1 and the Fisher trace falls toward Base.\n\n' % (OLMO_LR, OLMO_WD) if method == 'l2' else '')
        + ('Also LoRA on lm_head (frozen in plain); Base and Instruct lm_head differ by 47% (40% of that is a softmax-invariant shared row shift). '
           'SHOULD: above plain-shuf at the same targets if the frozen output layer caps recovery.\n\n' if method == 'head' else '')
        + f'Live monitor every {CFG["mon_every"]} steps: KL gap closed on 10 WikiText validation windows, the K-FAC Fisher trace '
        f'of the model on 16 held-out Dolma chunks, and the median merged-weight norm ratio. '
        f'Stop rule, fixed before the run: KL gap closed < {KILL_BELOW:.0%} at the first check after {CFG["kill_at"]/1e6:g}M targets.')
    if max_targets: CFG['ckpts'] = tuple(c for c in CFG['ckpts'] if c <= max_targets); log(f'\nScout length: stop after {max_targets/1e6:g}M targets.')
    if not (out/'timing.tsv').exists(): train(out, log, method)
    score(out, log)


SHUFFLE = True  # False reproduces the first runs, which trained web -> PDFs -> arXiv -> code in that order
LAM_SCALE = [1.0]  # l2loss: multiplies the step-1 gradient-matched lam
SCALE = [1.0]  # l2full: the shrink factor g applied to every adapted base layer's output


def scale_base_layers(model):
    for m in lora_modules(model):
        m.base_layer.register_forward_hook(lambda mod, inp, out: out * SCALE[0] if SCALE[0] != 1.0 else out)


def lora_modules(model):
    return [m for m in model.modules() if hasattr(m, 'lora_A') and 'default' in m.lora_A]


@torch.no_grad()
def merged_decay(mods, c):
    """One decoupled step of weight decay on M = W + s B A, through the LoRA factors (gradient of 0.5 ||M||^2)."""
    for m in mods:
        W, A, B, s = m.base_layer.weight, m.lora_A['default'].weight, m.lora_B['default'].weight, m.scaling['default']
        WAt = (W @ A.to(W.dtype).T).float(); BtW = (B.to(W.dtype).T @ W).float(); Af, Bf = A.float(), B.float()
        gB = s * (WAt + s * Bf @ (Af @ Af.T)); gA = s * (BtW + s * (Bf.T @ Bf) @ Af)
        B.sub_((c * gB).to(B.dtype)); A.sub_((c * gA).to(A.dtype))


@torch.no_grad()
def penalty_grads(mods):
    """Gradients of 0.5 sum ||W + s B A||^2 on each LoRA factor (W frozen), without forming W + s B A."""
    out = []
    for m in mods:
        W, A, B, s = m.base_layer.weight, m.lora_A['default'].weight, m.lora_B['default'].weight, m.scaling['default']
        MAt = (W @ A.to(W.dtype).T).float() + s * B @ (A @ A.T); BtM = (B.to(W.dtype).T @ W).float() + s * (B.T @ B) @ A
        out.append((A, s * BtM, B, s * MAt))
    return out


@torch.no_grad()
def adapter_size(mods):
    """Median over matrices of ||s B A||_F / ||W||_F: how much of each weight the LoRA has rewritten."""
    r = []
    for m in mods:
        A, B, s, W = m.lora_A['default'].weight.float(), m.lora_B['default'].weight.float(), m.scaling['default'], m.base_layer.weight
        r.append(s * math.sqrt(((B.T @ B) * (A @ A.T)).sum().clamp_min(0).item()) / W.float().norm().item())
    return float(np.median(r))


@torch.no_grad()
def merged_norm_ratio(mods, w0):
    """Median over matrices of ||g W + s B A||_F / ||W||_F, without forming the merged matrix."""
    r = []; g = SCALE[0]
    for m, n0 in zip(mods, w0, strict=True):
        W, A, B, s = m.base_layer.weight, m.lora_A['default'].weight.float(), m.lora_B['default'].weight.float(), m.scaling['default']
        cross = (B * (W @ A.to(W.dtype).T).float()).sum(); ba = ((B.T @ B) * (A @ A.T)).sum()
        r.append(math.sqrt(g*g*n0**2 + 2*g*s*cross.item() + s*s*ba.item()) / n0)
    return float(np.median(r))


def train(out, log, method):
    dev = CFG['device']; data = CFG['data']
    x, mask = (np.load(data/p, mmap_mode='r') for p in ('train.npy', 'targets.npy')); assert mask.sum() == CFG['targets']
    model = get_peft_model(CFG['load_chat']().to(dev), LoraConfig(r=RANK, lora_alpha=2*RANK, lora_dropout=0, target_modules=ALL_LINEAR + (['lm_head'] if method == 'head' else []), task_type='CAUSAL_LM'))
    params = [p for p in model.parameters() if p.requires_grad]; mods = lora_modules(model)
    assert all(p.dtype == torch.float32 for p in params), 'LoRA factors must be fp32 for small decoupled steps'
    if method == 'l2full': scale_base_layers(model)
    w0 = [m.base_layer.weight.float().norm().item() for m in mods]
    log(f'Trainable parameters: {sum(p.numel() for p in params):,} in {len(mods)} adapted matrices.')
    probe = probe_set(dev)
    base = CFG['load_base']().to(dev).eval()
    for p in base.parameters(): p.requires_grad_(False)
    trb = monitor(base, probe, reference=True)[1]; del base
    if dev == 'cuda': torch.cuda.empty_cache()
    with model.disable_adapter(): kl0, tr0 = monitor(model, probe)
    log(f'\nMonitor at 0: Instruct KL to Base {kl0:.4f}; Fisher trace Instruct {tr0:.4g}, Base {trb:.4g}; held-out Dolma NLL Instruct {probe["nll"]:.4f}.')
    log('SHOULD [training objective]: held-out Dolma NLL falls and stays down. ELSE the penalty (or LR) is overpowering the NLL, as in l2loss at 1x.')
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.)
    warm = lambda i: min(1., (i+1)/WARMUP); sched = torch.optim.lr_scheduler.LambdaLR(opt, warm)
    if dev == 'cuda': model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train(); trunk, head = model.get_base_model().model, model.get_base_model().lm_head
    def token_loss(h, y): return F.cross_entropy(head(h).float(), y, ignore_index=-100, reduction='sum')
    counted, start, pending, checked = 0, time.monotonic(), list(CFG['ckpts']), False
    steps = math.ceil(len(x)/ROWS_PER_STEP)
    log('\n| targets (M) | KL gap closed↑ | Dolma NLL↓ | Fisher trace | merged norm ratio | adapter/W |\n|---:|---:|---:|---:|---:|---:|')
    # Rows are stored in source order (web, then science PDFs, then arXiv and code); train in a fixed random order.
    order = np.random.default_rng(717).permutation(len(x)); order.sort() if not SHUFFLE else None
    log(f'Row order: {"shuffled (seed 717)" if SHUFFLE else "source order (web, PDFs, arXiv, code)"}.')
    for step, row in enumerate(range(0, len(x), ROWS_PER_STEP), 1):
        rows = order[row:min(row+ROWS_PER_STEP, len(x))]; n = int(mask[rows].sum()); opt.zero_grad(set_to_none=True)
        for ids, keep in zip(x[rows], mask[rows], strict=True):
            a = torch.tensor(ids.copy(), dtype=torch.long, device=dev); y = a.masked_fill(~torch.tensor(keep.copy(), device=dev), -100)[1:]
            h = trunk(input_ids=a[None], use_cache=False).last_hidden_state[0,:-1]
            (sum(checkpoint(token_loss, h[i:i+256], y[i:i+256], use_reentrant=False) for i in range(0, len(y), 256))/n).backward()
        if method == 'l2loss':
            pg = penalty_grads(mods)
            nll_n = math.sqrt(sum(p.grad.float().square().sum().item() for p in params))
            pen_n = math.sqrt(sum(g.square().sum().item() for _, gA, _, gB in pg for g in (gA, gB)))
            if step == 1:
                lam = LAM_SCALE[0] * nll_n / pen_n; log(f'\nPenalty strength fixed at step 1: lam = {lam:.4g} = {LAM_SCALE[0]:g} x matched (||grad NLL|| {nll_n:.4g}, ||grad penalty / lam|| {pen_n:.4g}).\n')
            for A, gA, B, gB in pg: A.grad.add_(lam * gA); B.grad.add_(lam * gB)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        if method == 'l2dec' and step == WARMUP: before = [p.detach().float().clone() for p in params]
        opt.step(); sched.step(); counted += n
        if method == 'l2': merged_decay(mods, OLMO_LR * OLMO_WD * warm(step-1))
        if method == 'l2dec' and step >= WARMUP:
            pg = penalty_grads(mods); dn = math.sqrt(sum(g.square().sum().item() for _, gA, _, gB in pg for g in (gA, gB)))
            if step == WARMUP:  # calibrate once: Adam's step size on the factors, measured from this step's update
                an = math.sqrt(sum((p.detach().float() - q).square().sum().item() for p, q in zip(params, before)))
                c_dec = LAM_SCALE[0] * an / dn; del before
                log(f'\nDecoupled penalty fixed at step {step}: c = {c_dec:.4g} (Adam step {an:.4g}, penalty direction {dn:.4g}, strength {LAM_SCALE[0]:g}).\n')
            with torch.no_grad():
                for A, gA, B, gB in pg: A.sub_(c_dec * gA); B.sub_(c_dec * gB)
        if method == 'l2full':
            k = 1 - OLMO_LR * OLMO_WD * warm(step-1); SCALE[0] *= k
            with torch.no_grad():
                for m in mods: m.lora_B['default'].weight.mul_(k)
        if step % CFG['mon_every'] == 0 or step == steps:
            kl, tr = monitor(model, probe); gap = 1 - kl/kl0; nr = merged_norm_ratio(mods, w0)
            rel = adapter_size(mods)
            log(f'| {counted/1e6:.2f} | {gap:.1%} | {probe["nll"]:.4f} | {tr:.4g} | {nr:.4f} | {rel:.4f} |' + (f' penalty/NLL gradient {lam*pen_n/nll_n:.3f}' if method == 'l2loss' else ''))
            with (out/'monitor.tsv').open('a') as f: print(step, counted, kl, tr, nr, rel, probe['nll'], sep='\t', file=f)
            if counted >= CFG['kill_at'] and not checked:
                checked = True
                if gap < KILL_BELOW: log(f'\nSTOP: KL gap closed {gap:.1%} < {KILL_BELOW:.0%} after {CFG["kill_at"]/1e6:g}M targets.'); raise SystemExit(3)
        if pending and counted >= pending[0]:
            if dev == 'cuda': torch.cuda.synchronize()
            sec = time.monotonic()-start; pending.pop(0); model.save_pretrained(out/f'step-{step}')
            with (out/'timing.tsv').open('a') as f: print(step, counted, f'{sec:.1f}', repr(SCALE[0]), sep='\t', file=f)
        if step in (1, 50) or step % 200 == 0 or step == steps:
            mem = torch.cuda.max_memory_allocated()/2**30 if dev == 'cuda' else 0
            log(f'<!-- step {step}/{steps}: {counted:,} targets, {counted/(time.monotonic()-start):.0f} targets/s, grad norm {norm.item():.3f}, {mem:.1f} GiB peak -->')
        if counted >= CFG['ckpts'][-1] and not pending: break
    assert not pending and counted >= CFG['ckpts'][-1]
    del model, opt
    if dev == 'cuda': torch.cuda.empty_cache()


def probe_set(dev):
    wiki = json.loads((CFG['data']/'wikitext.json').read_text())['validation'][:10]
    held = json.loads((CFG['data']/'held.json').read_text())[:16]
    return {'wiki': [torch.tensor(d['ids'], device=dev)[None] for d in wiki], 'dolma': [torch.tensor(d['ids'], device=dev)[None] for d in held], 'ref': None, 'dev': dev}


def monitor(model, probe, reference=False):
    """KL to Base on the WikiText probe, and the K-FAC Fisher trace sum_W tr(A) tr(G) of the pre-training NLL on Dolma chunks."""
    was = model.training; model.eval(); kl = n = 0.
    with torch.no_grad():
        lps = [model(a, use_cache=False).logits[0,:-1].float().log_softmax(-1) for a in probe['wiki']]
        nll = sum(F.cross_entropy(model(a, use_cache=False).logits[0,:-1].float(), a[0,1:], reduction='sum').item() for a in probe['dolma'])
        probe['nll'] = nll / sum(a.shape[1]-1 for a in probe['dolma'])  # held-out pre-training NLL: does the training objective still improve?
    if reference: probe['ref'] = [lp.half() for lp in lps]
    else:
        for lp, ref in zip(lps, probe['ref'], strict=True):
            ref = ref.float(); kl += (ref.exp()*(ref-lp)).sum().item(); n += lp.shape[0]
    del lps
    xa, gg, handles = {}, {}, []
    for name, mod in model.named_modules():
        if name.split('.')[-1] not in ALL_LINEAR: continue
        def fwd(m, inp, out, name=name):
            xa[name] = xa.get(name, 0.) + inp[0].detach().float().square().sum().item()
            if out.requires_grad: out.register_hook(lambda g, name=name: gg.__setitem__(name, gg.get(name, 0.) + g.float().square().sum().item()))
        handles.append(mod.register_forward_hook(fwd))
    handles.append(model.get_input_embeddings().register_forward_hook(lambda m, i, o: o.requires_grad_(True)))
    gen = torch.Generator(device=probe['dev']).manual_seed(717); t = 0
    for a in probe['dolma']:
        logits = model(a, use_cache=False).logits[0].float()
        with torch.no_grad(): y = torch.multinomial(logits.softmax(-1), 1, generator=gen)[:,0]
        F.cross_entropy(logits, y, reduction='sum').backward(); t += a.shape[1]
    for h in handles: h.remove()
    model.zero_grad(set_to_none=True); model.train(was)
    assert len(gg) == len(xa) > 0, (len(gg), len(xa))
    return (kl/n if n else 0.), sum(xa[k]/t * gg[k]/t for k in xa)


@torch.inference_mode()
def score(out, log):
    dev = CFG['device']
    base = CFG['load_base']().to(dev).eval(); chat = CFG['load_chat']().to(dev).eval()
    timing = [tuple(map(float, r)) for r in csv.reader((out/'timing.tsv').open(), delimiter='\t')]
    gscale = {f's{int(r[0])}': r[3] for r in timing}  # l2full shrink factor per checkpoint; 1.0 otherwise
    sets = {'dolma': json.loads((CFG['data']/'held.json').read_text()), **{f'wikitext_{k}': v for k, v in json.loads((CFG['data']/'wikitext.json').read_text()).items()}}
    model = None
    for s, *_ in timing:
        if model is None: model = PeftModel.from_pretrained(chat, str(out/f'step-{int(s)}'), adapter_name=f's{int(s)}')
        else: model.load_adapter(str(out/f'step-{int(s)}'), adapter_name=f's{int(s)}')
    model.eval(); rows = []; scale_base_layers(model)
    def run(name, split, temps=(1.,)):
        tot = np.zeros((len(temps), 2)); act = 0.; n = 0
        if name.startswith('s'): model.set_adapter(name)
        SCALE[0] = gscale.get(name, 1.0)
        with model.disable_adapter() if name == 'chat' else torch.inference_mode():
            for d in sets[split]:
                a = torch.tensor(d['ids'], device=dev)[None]; y = a[0,1:]; n += len(y)
                ob = base(a, output_hidden_states=True, use_cache=False); ref = ob.logits[0,:-1].float().log_softmax(-1); p = ref.exp()
                om = ob if name == 'base' else chat(a, output_hidden_states=True, use_cache=False)
                logits = om.logits[0,:-1].float()
                for j, t in enumerate(temps):
                    lp = (logits/t).log_softmax(-1); tot[j] += [(p*(ref-lp)).sum().item(), F.nll_loss(lp, y, reduction='sum').item()]
                act += sum((unit_rms(hm[0,1:]) - unit_rms(hb[0,1:])).float().square().sum().item() for hm, hb in zip(om.hidden_states[1:], ob.hidden_states[1:], strict=True))
        return tot/n, act, n
    # Temperature calibration for every model: best T on WikiText validation by plain-text NLL (Base-free).
    # "Calibrated gap closed" = 1 - KL(Base || model at its T) / KL(Base || Instruct at its T): what training adds beyond recalibration.
    names = [('base', 0), ('chat', 0), *[(f's{int(s)}', int(c)) for s, c, *_ in timing]]
    t_of = {name: TEMPERATURES[int(np.argmin(run(name, 'wikitext_validation', TEMPERATURES)[0][:, 1]))] for name, _ in names if name != 'base'}
    t_best = t_of['chat']
    log(f'\n## Scores\n\nTemperature control: Instruct is best at T={t_best} on WikiText validation by NLL. '
        'Each checkpoint is also scored at its own best temperature (same rule); "calibrated" columns compare it with Instruct at its best temperature.\n')
    for split in ['dolma', 'wikitext_test']:
        res, cal = {}, {}
        for name, tokens in names:
            r = run(name, split); kl, nll = r[0][0]; res[name] = (tokens, kl, nll, r[1]); rows.append((split, name, tokens, 1., kl, nll, r[1], r[2]))
            if name != 'base':
                kc, nc = run(name, split, (t_of[name],))[0][0]; cal[name] = (kc, nc)
                rows.append((split, name + '@T', tokens, t_of[name], kc, nc, float('nan'), r[2]))
        assert abs(res['base'][1]) < 1e-6 and res['base'][3] == 0, 'Base vs Base must be 0'
        rows.append((split, 'chat_temperature', 0, t_best, *cal['chat'], float('nan'), 0))
        c, cc = res['chat'], cal['chat']
        log(f'\n### {split}\n\n| model | targets (M) | KL gap closed | best T | calibrated KL gap closed | hidden-state gap closed | perplexity |\n|:--|--:|--:|--:|--:|--:|--:|')
        log(f'| *Instruct at T={t_best}* | 0 | {1-cc[0]/c[1]:.1%} | {t_best} | 0.0% | 0 | {math.exp(cc[1]):.2f} |')
        for name, (tokens, kl, nll, act) in res.items():
            tb, kc = (1.0, 0.) if name == 'base' else (t_of[name], cal[name][0])
            log(f'| {name} | {tokens/1e6:.2f} | {1-kl/c[1]:.1%} | {tb} | {1-kc/cc[0]:.1%} | {1-act/c[3]:.1%} | {math.exp(nll):.2f} |')
    with (out/'scores.tsv').open('w') as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n'); w.writerow(['set','model','train_targets','temperature','kl','nll','activation_sum','targets']); w.writerows(rows)
    if CFG['demo']:
        last = f's{int(timing[-1][0])}'; model.set_adapter(last); SCALE[0] = gscale[last]; demo(model, f'Recovered ({out.name}, {timing[-1][1]/1e6:.0f}M Dolma 3 targets)', log, PAIR)
    log(f'\nRecords: `{out}/scores.tsv`, `{out}/monitor.tsv`.\n\n`{out}/run.md`')


def setup_smoke():
    """Tiny random OLMo 3 pair and synthetic data on CPU: exercises every code path except the real weights and the demo."""
    from transformers import Olmo3Config, Olmo3ForCausalLM
    torch.set_num_threads(4); globals()['WARMUP'] = 2  # so the l2dec calibration step happens within the smoke
    cfg = Olmo3Config(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=2048)
    def tiny(seed): torch.manual_seed(seed); return Olmo3ForCausalLM(cfg)
    d = Path('outputs/olmo/smoke/data'); d.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(0)
    x = rng.integers(0, 64, (24, 2048), dtype=np.int32); m = np.ones_like(x, dtype=bool); m[:, 0] = False
    np.save(d/'train.npy', x); np.save(d/'targets.npy', m)
    docs = lambda k: [{'id': str(i), 'title': str(i), 'ids': rng.integers(0, 64, 65).tolist()} for i in range(k)]
    (d/'held.json').write_text(json.dumps(docs(16))); (d/'wikitext.json').write_text(json.dumps({'validation': docs(10), 'test': docs(4)}))
    n = int(m.sum())
    CFG.update(device='cpu', data=d, targets=n, ckpts=(n//3, n), mon_every=2, kill_at=10**12,
               load_base=lambda: tiny(1), load_chat=lambda: tiny(2), demo=False)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(); cli.add_argument('method', choices=['plain', 'head', 'l2', 'l2loss', 'l2dec', 'l2full']); cli.add_argument('--smoke', action='store_true')
    cli.add_argument('--lam-scale', type=float, default=1.0, help='l2loss: x gradient-matched lam; l2dec: penalty step / Adam step')
    cli.add_argument('--max-targets', type=int, default=None, help='scout: stop after this many targets')
    cli.add_argument('--source-order', action='store_true', help='train/score the first runs, which used rows in source order')
    a = cli.parse_args(); SHUFFLE = not a.source_order; main(a.method, a.smoke, a.lam_scale, a.max_targets)
