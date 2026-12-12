"""OLMo 3 7B base-recovery scout trainer (ml-debug-scout): clean 53.9%/56.2% flagship base + swappable equilibrium regularizers.

Base recipe (matched to flagship40m: 50.9% @ 4M, 53.9% @ 16M, 56.2% @ 40M on data-dedup40m):
  - 32 rows/step (~65k targets), 25-step warmup, cosine 3e-5 -> 2e-6 (configurable)
  - 25% clean-cut chat wrapping with NO EOS/header loss in wrapped turns (restoring flagship mask)
  - Early checkpoints at 2M, 4M, 8M, 12M, 16M (first full score in ~9 min on H200) + automatic early-stop guard
  - Full evals inside one script: stage1-eval-1000 mixed KL + per-source KL, WikiText KL + E/M/L hidden states,
    24 No Robots chat KL + p(eos)/top1, 5 chat + 11 plain demos, per-type direction progress, norms, Fisher, Schatten-4.

Regularizer modes (--reg):
  - none            : plain Kahan-AdamW (wd=0, project=False)
  - rot_wd          : decoupled rotational WD on 6 RMSNorm-invariant types (--shrink), separate --gate-shrink on gate_proj,
                      zero WD on norm/embed/lm_head, NO radial projection (true pretraining rotational equilibrium)
  - schatten4       : RMSNorm-invariant Schatten-4 penalty sum(sigma_i^4)/||W||_F^4 added to p.grad (--reg-ratio),
                      naturally orthogonal to W; optional --gate-shrink on gate_proj
  - rot_wd_s4       : combined rotational WD (--shrink) + Schatten-4 (--reg-ratio) + --gate-shrink
  - decoupled_kfac  : uncanceled diagonal K-FAC tangent shrink P(sqrt(g*a)*W) applied AFTER Adam (--reg-ratio) + --gate-shrink
  - coupled_l2      : plain lambda_k * W added to p.grad on 6 projected types before Adam (= inverse-sqrt(v) erosion) + radial projection; gate_proj protected (wd=0 unless --gate-shrink > 0)

    HF_HUB_OFFLINE=1 uv run python scripts/olmo/run_scout.py --smoke --reg rot_wd --shrink 0.35 --gate-shrink 0.20
    HF_HUB_OFFLINE=1 uv run python scripts/olmo/run_scout.py --smoke --reg schatten4 --reg-ratio 0.15 --gate-shrink 0.15
    HF_HUB_OFFLINE=1 uv run python scripts/olmo/run_scout.py --smoke --reg decoupled_kfac --reg-ratio 0.15 --gate-shrink 0.15
"""
import argparse
import collections
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import shlex
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from olmo import run_curve as rc
from olmo.prepare_dolma import BASE
from olmo.run_full import (
    BETAS, CHUNK, PROJECTED, QUESTIONS, SPIKE_KINDS, STAGES,
    matrix_distances, spike_matrices, template_parts, tokenizer, weight_stats,
)
from olmo.run_moonshot import (
    CHAT_PROMPTS, EVAL_FILE, KFAC_DECAY, MIN_LR, PEAK_LR, PLAIN_PROMPTS,
    ROWS_PER_STEP, WARMUP, DiagonalKFAC, build_good_start_mask, eval_chat, lr_cosine,
    per_source_kl, setup_smoke_moonshot,
)
from olmo.stage1_eval import WEIGHTS, score_stage1
from run_pilot import load

DATA_DIR = Path('outputs/olmo/data-dedup40m')


def wrap_row_noeos(ids, keep, parts, eos, rng, good_start=None):
    """Flagship content-only chat wrapper: 50% short user prefix (5-40 tok) on docs >=64 tok, clean start, no header/EOS loss."""
    seq, mask = [], []
    short_cuts = wrapped_docs = clean_starts = 0
    start = 0
    for stop in [*np.flatnonzero(ids == eos), len(ids)]:
        doc_len = stop - start
        if doc_len >= 2:
            if doc_len >= 64 and rng.random() < 0.5:
                lo, hi = start + 5, start + 41
                short_cuts += 1
            else:
                lo, hi = start + 1, stop
            if good_start is not None:
                cands = np.flatnonzero(good_start[ids[lo:hi]])
                if len(cands):
                    cut = int(lo + cands[rng.integers(len(cands))])
                    clean_starts += 1
                else:
                    cut = int(rng.integers(lo, hi))
            else:
                cut = int(rng.integers(lo, hi))
            wrapped_docs += 1
            seq.extend(parts[0]); mask.extend([False] * len(parts[0]))
            seq.extend(ids[start:cut]); mask.extend(keep[start:cut])
            seq.extend(parts[1]); mask.extend([False] * len(parts[1]))
            seq.extend(ids[cut:stop]); mask.extend(keep[cut:stop])
            seq.extend(parts[2]); mask.extend([False] * len(parts[2]))
        start = stop + 1
    return np.asarray(seq, dtype=ids.dtype), np.asarray(mask, dtype=bool), (short_cuts, wrapped_docs, clean_starts)


@torch.no_grad()
def schatten4_grad(W: torch.Tensor):
    """Exact RMSNorm-invariant gradient of S4(W) = ||W^T W||_F^2 / ||W||_F^4, strictly orthogonal to W."""
    w = W.float()
    f2 = w.square().sum()
    if w.shape[0] <= w.shape[1]:
        g_mat = w @ w.T
        www = g_mat @ w
    else:
        g_mat = w.T @ w
        www = w @ g_mat
    s4_num = g_mat.square().sum()
    s4 = (s4_num / (f2 * f2)).item()
    # grad = (4 / f2^2) * (W W^T W - (s4_num / f2) * W)
    grad = (4.0 / (f2 * f2)) * (www - (s4_num / f2) * w)
    return s4, grad


@torch.no_grad()
def schatten4_table(matrices):
    vals = collections.defaultdict(list)
    for n, p in matrices:
        w = p.float()
        f2 = w.square().sum()
        g_mat = (w @ w.T) if w.shape[0] <= w.shape[1] else (w.T @ w)
        vals[n.split('.')[-2]].append((g_mat.square().sum() / (f2 * f2)).item())
    return {k: float(np.median(v)) for k, v in vals.items()}


@torch.no_grad()
def apply_schatten4_coupled(matrices, ratio, coeff, measure):
    """Add lambda_k * grad_S4(W) to p.grad on the 6 projected types before clipping & Adam."""
    readings = {}
    for kind in sorted(PROJECTED):
        items = [(n, p) for n, p in matrices if n.split('.')[-2] == kind]
        grads = [schatten4_grad(p)[1] for _, p in items]
        if measure or kind not in coeff:
            gn = math.sqrt(sum(p.grad.float().square().sum().item() for _, p in items))
            pn = math.sqrt(sum(g.square().sum().item() for g in grads))
            if kind not in coeff:
                assert math.isfinite(pn) and pn > 0 and math.isfinite(gn) and gn > 0, (kind, pn, gn)
                coeff[kind] = ratio * gn / pn
            readings[kind] = (coeff[kind] * pn / gn, coeff[kind])
        c = coeff[kind]
        for (_, p), g in zip(items, grads, strict=True):
            p.grad.add_(g, alpha=c)
    return readings


@torch.no_grad()
def apply_coupled_l2_proj6(matrices, ratio, coeff, measure):
    """Add lambda_k * W to p.grad on the 6 projected types only (gate_proj untouched), calibrated to ratio * ||g_nll||."""
    readings = {}
    for kind in sorted(PROJECTED):
        items = [(n, p) for n, p in matrices if n.split('.')[-2] == kind]
        if measure or kind not in coeff:
            gn = math.sqrt(sum(p.grad.float().square().sum().item() for _, p in items))
            wn = math.sqrt(sum(p.float().square().sum().item() for _, p in items))
            if kind not in coeff:
                assert math.isfinite(wn) and wn > 0 and math.isfinite(gn) and gn > 0, (kind, wn, gn)
                coeff[kind] = ratio * gn / wn
            readings[kind] = (coeff[kind] * wn / gn, coeff[kind])
        c = coeff[kind]
        for _, p in items:
            p.grad.add_(p.float(), alpha=c)
    return readings


@torch.no_grad()
def adamw_kahan_scout(named, state, lr, step, wd_map, project=False, decoupled_tangent=None, eps=1e-8):
    """Kahan-compensated bf16 AdamW with per-parameter decoupled WD and optional post-Adam tangent shrink."""
    b1, b2 = BETAS
    bc1, bc2 = 1.0 - b1 ** step, 1.0 - b2 ** step
    for name, p in named:
        m, v, c = state[name]
        pf, gf, mf, vf, cf = p.view(-1), p.grad.view(-1), m.view(-1), v.view(-1), c.view(-1)
        wd = wd_map.get(name, 0.0)
        tangent = project and p.ndim == 2 and name.split('.')[-2] in PROJECTED
        extra = decoupled_tangent.get(name) if decoupled_tangent is not None else None
        chunk = pf.numel() if (tangent or extra is not None) else CHUNK
        for i in range(0, pf.numel(), chunk):
            sl = slice(i, i + chunk)
            g = gf[sl].float()
            w = pf[sl].to(torch.float32, copy=True)
            exact = w + cf[sl].float()
            m32 = mf[sl].float().mul_(b1).add_(g, alpha=1.0 - b1)
            v32 = vf[sl].float().mul_(b2).addcmul_(g, g, value=1.0 - b2)
            u = (m32 / bc1) / (v32 / bc2).sqrt_().add_(eps)
            if tangent:
                u -= (torch.dot(u, w) / torch.dot(w, w)) * w
            if extra is not None:
                u = u + extra.view(-1)
            exact -= lr * (u + wd * exact)
            pf[sl] = exact
            cf[sl] = exact - pf[sl].float()
            mf[sl] = m32
            vf[sl] = v32
        p.grad = None


@torch.no_grad()
def compute_decoupled_kfac_tangent(matrices, state, kfac, step, ratio, coeff, measure):
    """Compute post-Adam tangent shrink c_k * P(sqrt(g_i * a_j) * W_ij) on the 6 projected types.

    Calibrated once against the projected Adam step norm ||P(u_nll)|| so Adam's 1/sqrt(v) cannot cancel sqrt(g*a).
    """
    b1, b2 = BETAS
    bc1, bc2 = 1.0 - b1 ** step, 1.0 - b2 ** step
    eps = 1e-8
    tangent_dirs = {}
    u_norms = collections.defaultdict(float)
    p_norms = collections.defaultdict(float)

    for n, p in matrices:
        kind = n.split('.')[-2]
        if kind not in PROJECTED:
            continue
        w = p.float()
        sa, sg = kfac.rms_factors(n)
        d = (sg[:, None] * sa[None, :]) * w
        d = d - (torch.sum(d * w) / torch.sum(w * w)) * w
        tangent_dirs[n] = d
        if measure or kind not in coeff:
            p_norms[kind] += d.square().sum().item()
            m, v, _ = state[n]
            g = p.grad.float()
            m32 = m.float().mul(b1).add(g, alpha=1.0 - b1)
            v32 = v.float().mul(b2).addcmul(g, g, value=1.0 - b2)
            u = (m32 / bc1) / (v32 / bc2).sqrt().add(eps)
            u = u - (torch.sum(u * w) / torch.sum(w * w)) * w
            u_norms[kind] += u.square().sum().item()

    readings = {}
    for kind in sorted(PROJECTED):
        if measure or kind not in coeff:
            un = math.sqrt(u_norms[kind])
            pn = math.sqrt(p_norms[kind])
            if kind not in coeff:
                assert math.isfinite(pn) and pn > 0 and math.isfinite(un) and un > 0, (kind, pn, un)
                coeff[kind] = ratio * un / pn
            readings[kind] = (coeff[kind] * pn / un, coeff[kind])

    return {n: tangent_dirs[n] * coeff[n.split('.')[-2]] for n in tangent_dirs}, readings


def lr_schedule(step, peak, min_lr, warmup, total_steps, schedule='cosine', decay_steps=0):
    if step <= warmup:
        return peak * (step / warmup)
    if schedule == 'wsd':
        stable_end = max(warmup, total_steps - decay_steps)
        if step <= stable_end:
            return peak
        t = min(1.0, (step - stable_end) / max(1, total_steps - stable_end))
        return peak + t * (min_lr - peak)
    return lr_cosine(step, peak, min_lr, warmup, total_steps)


def main(
    smoke=False,
    reg='rot_wd',
    shrink=0.35,
    gate_shrink=0.20,
    reg_ratio=0.12,
    data_dir=DATA_DIR,
    max_targets=16_000_000,
    peak_lr=PEAK_LR,
    min_lr=MIN_LR,
    chat_every=4,
    schedule_targets=0,
    out_name=None,
    early_stop=True,
    schedule='cosine',
    decay_targets=4_000_000,
    ema_decay=0.0,
):
    assert reg in ('none', 'rot_wd', 'schatten4', 'rot_wd_s4', 'decoupled_kfac', 'coupled_l2'), reg
    assert schedule in ('cosine', 'wsd'), schedule
    assert 0.0 <= shrink < 0.95 and 0.0 <= gate_shrink < 0.95 and reg_ratio >= 0.0 and 0.0 <= ema_decay < 1.0
    sched_t = schedule_targets or max_targets
    data_tag = Path(data_dir).name.replace('data-', '')
    chat_pct = int(round(100 / chat_every))
    reg_tag = {
        'none': 'none',
        'rot_wd': f'rotwd{shrink:g}-g{gate_shrink:g}',
        'schatten4': f's4r{reg_ratio:g}-g{gate_shrink:g}',
        'rot_wd_s4': f'rotwd{shrink:g}-s4r{reg_ratio:g}-g{gate_shrink:g}',
        'decoupled_kfac': f'dkfac{reg_ratio:g}-g{gate_shrink:g}',
        'coupled_l2': f'cl2r{reg_ratio:g}-g{gate_shrink:g}',
    }[reg]
    default_name = f'run-scout-{data_tag}-{schedule}-lr{peak_lr:g}-{reg_tag}-chat{chat_pct}pct-{max_targets//10**6}M'

    if smoke:
        rows_per_step, warmup, ckpts = setup_smoke_moonshot()
        data = rc.CFG['data']
        name = out_name or default_name
        out = Path('outputs/olmo/smoke') / name
        dev = 'cpu'
        mon_every = 1
    else:
        rows_per_step, warmup = ROWS_PER_STEP, WARMUP
        if max_targets == 16_000_000:
            ckpts = (2_000_000, 4_000_000, 8_000_000, 12_000_000, 16_000_000)
        elif max_targets == 40_000_000 and schedule == 'wsd':
            ckpts = (2_000_000, 4_000_000, 8_000_000, 16_000_000, 24_000_000, 32_000_000, 36_000_000, 40_000_000)
        elif max_targets == 40_000_000:
            ckpts = (2_000_000, 4_000_000, 8_000_000, 12_000_000, 16_000_000, 24_000_000, 32_000_000, 40_000_000)
        else:
            ckpts = tuple(sorted({2_000_000, *range(4_000_000, max_targets + 1, 4_000_000), max_targets}))
        data = Path(data_dir)
        name = out_name or default_name
        out = Path('outputs/olmo') / name
        dev = 'cuda'
        mon_every = 15
        manifest = json.loads((data / 'manifest.json').read_text())
        for filename, expected in manifest['sha256'].items():
            assert sha256((data / filename).read_bytes()).hexdigest() == expected, filename
        rc.CFG.update(data=data, targets=manifest['targets'], ckpts=ckpts, mon_every=mon_every,
                      load_base=lambda: load(BASE, STAGES['stage1']))

    out.mkdir(parents=True, exist_ok=True)
    if not smoke:
        assert not (out / 'curve.tsv').exists(), f'Refusing to overwrite existing run in {out}'
    torch.manual_seed(717)

    def log(s):
        with (out / 'run.md').open('a') as f:
            print(s, file=f)
        print(s, flush=True)

    x = np.load(data / 'train.npy', mmap_mode='r')
    mask = np.load(data / 'targets.npy', mmap_mode='r')
    assert int(mask.sum()) == rc.CFG['targets']
    wiki = json.loads((data / 'wikitext.json').read_text())
    if dev == 'cpu':
        mixed_docs = [dict(d, source=s) for d, s in zip(json.loads((data / 'held.json').read_text()), WEIGHTS)]
    else:
        mixed_docs = json.loads(EVAL_FILE.read_text())
        assert len(mixed_docs) == 1000

    targets_per_row = rc.CFG['targets'] / len(x)
    total_steps = math.ceil((ckpts[-1] if smoke else sched_t) / (targets_per_row * rows_per_step))
    run_steps = math.ceil((ckpts[-1] if smoke else max_targets) / (targets_per_row * rows_per_step))
    decay_steps = (max(2, total_steps // 4) if smoke else math.ceil(decay_targets / (targets_per_row * rows_per_step))) if schedule == 'wsd' else 0
    # Compute exact sum_lr over the post-warmup steps so prod(1 - lr_t * wd) = 1 - shrink.
    sum_lr = sum(lr_schedule(t, peak_lr, min_lr, warmup, total_steps, schedule, decay_steps) for t in range(warmup + 1, run_steps + 1))
    wd_proj = (math.log(1.0 / (1.0 - shrink)) / sum_lr) if (reg in ('rot_wd', 'rot_wd_s4') and shrink > 0) else 0.0
    wd_gate = (math.log(1.0 / (1.0 - gate_shrink)) / sum_lr) if (reg != 'none' and gate_shrink > 0) else 0.0
    use_project = reg in ('schatten4', 'decoupled_kfac', 'coupled_l2')
    use_kfac = reg == 'decoupled_kfac'
    use_s4 = reg in ('schatten4', 'rot_wd_s4')
    use_cl2 = reg == 'coupled_l2'

    model = rc.CFG['load_chat']().to(dev, torch.bfloat16)
    named = [(n, p) for n, p in model.named_parameters()]
    for _, p in named:
        p.requires_grad_(True)
    w0 = {n: p.detach().to('cpu', copy=True) for n, p in named}
    ema_w = {n: p.detach().to(dev, dtype=torch.float32, copy=True) for n, p in named} if ema_decay > 0 else None
    ema_steps = 0
    state = {n: (torch.zeros_like(p), torch.zeros_like(p), torch.zeros_like(p)) for n, p in named}
    matrices = spike_matrices(named)
    wd_map = {}
    for n, p in named:
        if p.ndim == 2:
            kind = n.split('.')[-2]
            if kind in PROJECTED:
                wd_map[n] = wd_proj
            elif kind == 'gate_proj':
                wd_map[n] = wd_gate

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    kfac = DiagonalKFAC(model, decay=KFAC_DECAY) if use_kfac else None

    probe = rc.probe_set(dev)
    base = rc.CFG['load_base']().to(dev).eval()
    for p in base.parameters():
        p.requires_grad_(False)
    wb = {n: p.detach().to('cpu', copy=True) for n, p in base.named_parameters()}
    mb = rc.monitor(base, probe, reference=True)
    m0 = rc.monitor(model, probe)
    kl0_probe = m0['kl']
    s4_base = schatten4_table(spike_matrices(list(base.named_parameters())))
    s4_init = schatten4_table(matrices)

    tok = tokenizer() if dev != 'cpu' else None
    if dev == 'cpu':
        parts, eos, im_end_id = ([60], [61], [63]), 63, 61
        good_start = np.ones(64, dtype=bool); good_start[[0, 60, 61, 62, 63]] = False
        qs = QUESTIONS[:2]
        chat_contexts = [torch.tensor([[1, 2, 3, 4, 5]], device=dev), torch.tensor([[6, 7, 8, 9, 10]], device=dev)]
        fmt_prompts = []
    else:
        parts = template_parts(tok)
        eos = tok.eos_token_id
        im_end_id = tok.convert_tokens_to_ids('<|im_end|>')
        good_start = build_good_start_mask(tok)
        assert parts[2] == [eos], parts[2]
        fmt = lambda q: tok.apply_chat_template([{'role': 'user', 'content': q}], tokenize=False, add_generation_prompt=True)
        chat_contexts = [tok(fmt(q), add_special_tokens=False, return_tensors='pt').input_ids.to(dev) for q in QUESTIONS]
        fmt_prompts = [fmt(q) for q in CHAT_PROMPTS]

    with torch.inference_mode():
        model.eval()
        base_chat_lp = torch.stack([base(c, use_cache=False).logits[0, -1].float().log_softmax(-1) for c in chat_contexts])
        base_chat_prob = base_chat_lp.exp()
        instruct_chat_lp = torch.stack([model(c, use_cache=False).logits[0, -1].float().log_softmax(-1) for c in chat_contexts])
        instruct_chat_p = instruct_chat_lp.exp()
        chat_kl_instruct = float((base_chat_prob * (base_chat_lp - instruct_chat_lp)).sum(-1).mean().item())
        base_p_eos = float(base_chat_prob[:, eos].mean().item())
        inst_p_eos = float(instruct_chat_p[:, eos].mean().item())
        base_mix_nll, base_mix_kl = score_stage1(mixed_docs, base, model, out / 'mixed-instruct.tsv')
        wiki_val_chat, _, _ = rc.measure(model, base, wiki['validation'], dev, rc.TEMPERATURES)
        t_chat = rc.TEMPERATURES[int(np.argmin(wiki_val_chat[:, 1]))]
        wiki_chat_t, wiki_chat_act, _ = rc.measure(model, base, wiki['test'], dev, (1.0, t_chat))
        wiki_kl_instruct, wiki_kl_instruct_cal = float(wiki_chat_t[0, 0]), float(wiki_chat_t[1, 0])

    del base
    if dev == 'cuda':
        torch.cuda.empty_cache()

    log(f'# OLMo 3 7B Scout ({name})\n\nargv: `{shlex.join(sys.argv)}`\n\n'
        + rc.config_table({
            'reg': f'{reg} (wd_proj={wd_proj:.2f} [shrink={shrink:g}], wd_gate={wd_gate:.2f} [gate_shrink={gate_shrink:g}], reg_ratio={reg_ratio:g}, project={use_project})',
            'batch': f'{rows_per_step} x 2048 rows/step (~{int(rows_per_step * targets_per_row):,} targets/step), {chat_pct}% wrapped (content-only, NO EOS loss)',
            'schedule': (f'{warmup}-step warmup to {peak_lr:g}, WSD stable through step {total_steps - decay_steps} then {decay_steps}-step linear decay to {min_lr:g} (post-warmup sum_lr={sum_lr:.5f}, ema={ema_decay:g})'
                         if schedule == 'wsd' else
                         f'{warmup}-step warmup to {peak_lr:g}, cosine to {min_lr:g} over ~{total_steps} steps (post-warmup sum_lr={sum_lr:.5f}, ema={ema_decay:g})'),
            'data': f'`{data}` (seed 717, one pass)',
            'checkpoints': ', '.join(f'{c/1e6:g}M' for c in ckpts),
        }) + '\n\n'
        'SHOULD [beat flagship plain-text recovery]: mix_kl < 0.436 (>50.9%) at 4M and < 0.409 (>53.9%) at 16M.\n\n'
        'SHOULD [real directional erosion toward Base]: positive direction_progress > +0.05% across projected block types and lower Fisher than flagship (212k at 16M) without raising Dolma NLL.\n\n'
        'SHOULD [clean chat behavior]: chat_p_eos < 0.05 (content-only mask preserved).\n\n'
        f'Baseline (Instruct -> stage-1 Base): mixed NLL {base_mix_nll:.4f}, mixed KL {base_mix_kl:.4f}, '
        f'WikiText test KL {wiki_kl_instruct:.4f} (T*={t_chat}: {wiki_kl_instruct_cal:.4f}), '
        f'chat KL {chat_kl_instruct:.4f} (p_eos Instruct {inst_p_eos:.4f}, Base {base_p_eos:.4f}), '
        f'Fisher {m0["fisher"]:.4g} (Base {mb["fisher"]:.4g}), Dolma monitor NLL {m0["nll"]:.4f} (Base {mb["nll"]:.4f}).\n'
        f'Initial median Schatten-4 S4 (Instruct / Base): ' + ', '.join(f'{k.replace("_proj","")}={s4_init[k]:.5f}/{s4_base[k]:.5f}' for k in SPIKE_KINDS) + '\n')
    log('| targets (M) | probe KL gap↑ | Dolma NLL↓ | train NLL↓ | lr | grad mean | clipped | Fisher | trunk ΔW/W0 | trunk dist↓ | proj6 norm | gate norm | reg/NLL | targets/s | peak GiB |\n'
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')

    model.train()
    trunk, head = model.model, model.lm_head

    def token_loss(h, y):
        return F.cross_entropy(head(h).float(), y, ignore_index=-100, reduction='sum')

    def row_loss(item):
        ids, keep = item
        a = torch.tensor(ids.copy(), dtype=torch.long, device=dev)
        y = a.masked_fill(~torch.tensor(keep.copy(), device=dev), -100)[1:]
        h = trunk(input_ids=a[None], use_cache=False).last_hidden_state[0, :-1]
        return sum(checkpoint(token_loss, h[i:i + 256], y[i:i + 256], use_reentrant=False) for i in range(0, len(y), 256))

    order = np.random.default_rng(717).permutation(len(x))
    split_rng = np.random.default_rng(718)
    stats = rc.Window()
    coeff = {}
    pending = list(ckpts)
    best_mix_kl = float('inf')
    curve_rows = []
    counted = wrapped_targets = plain_rows_seen = 0
    start = time.monotonic()

    for step, row in enumerate(range(0, len(x), rows_per_step), 1):
        rows = order[row:min(row + rows_per_step, len(x))]
        batch, is_plain = [], []
        for j, (ids, keep) in enumerate(zip(x[rows], mask[rows], strict=True)):
            if j % chat_every == chat_every - 1:
                w_ids, w_keep, _ = wrap_row_noeos(ids, keep, parts, eos, split_rng, good_start)
                if smoke:
                    assert np.array_equal(w_ids[w_keep], ids[keep & (ids != eos)])
                    assert not np.isin(w_ids[w_keep], [60, 61, eos]).any()
                batch.append((w_ids, w_keep)); is_plain.append(False)
                wrapped_targets += int(w_keep[1:].sum())
            else:
                batch.append((ids, keep)); is_plain.append(True)

        n = sum(int(keep[1:].sum()) for _, keep in batch)
        step_nll = 0.0
        if kfac is not None:
            kfac.batch_n = float(n)
        for item, plain in zip(batch, is_plain, strict=True):
            if kfac is not None:
                kfac.active = plain
            loss = row_loss(item)
            (loss / n).backward()
            step_nll += loss.item()
            if plain:
                if kfac is not None:
                    kfac.commit_row()
                plain_rows_seen += 1
        if kfac is not None:
            kfac.active = False

        at_check = bool(pending) and counted + n >= pending[0]
        mon = step % mon_every == 0 or at_check
        reg_ratio_med = float('nan')

        if use_s4 and step > warmup:
            readings = apply_schatten4_coupled(matrices, reg_ratio, coeff, mon or step == warmup + 1)
            if readings:
                reg_ratio_med = float(np.median([v[0] for v in readings.values()]))
                if step == warmup + 1:
                    log('\nSchatten-4 calibrated: ' + ', '.join(f'{k}:{v[1]:.3e}' for k, v in readings.items()) + '\n')

        if use_cl2 and step > warmup:
            readings = apply_coupled_l2_proj6(matrices, reg_ratio, coeff, mon or step == warmup + 1)
            if readings:
                reg_ratio_med = float(np.median([v[0] for v in readings.values()]))
                if step == warmup + 1:
                    log('\nCoupled L2 (proj6 inverse-sqrt(v)) calibrated: ' + ', '.join(f'{k}:{v[1]:.3e}' for k, v in readings.items()) + '\n')

        gn = torch.nn.utils.clip_grad_norm_([p for _, p in named], 1.0, error_if_nonfinite=True).item()
        stats.add(step_nll, n, gn)
        lr = lr_schedule(step, peak_lr, min_lr, warmup, total_steps, schedule, decay_steps)

        decoupled_tangent = None
        if use_kfac and step > warmup:
            decoupled_tangent, readings = compute_decoupled_kfac_tangent(
                matrices, state, kfac, step, reg_ratio, coeff, mon or step == warmup + 1,
            )
            if readings:
                reg_ratio_med = float(np.median([v[0] for v in readings.values()]))
                if step == warmup + 1:
                    log('\nDecoupled K-FAC tangent calibrated: ' + ', '.join(f'{k}:{v[1]:.3e}' for k, v in readings.items()) + '\n')

        active_wd = wd_map if step > warmup else {}
        adamw_kahan_scout(named, state, lr, step, active_wd, project=use_project, decoupled_tangent=decoupled_tangent)
        if ema_w is not None and step > warmup:
            ema_steps += 1
            a = max(1.0 - ema_decay, 1.0 / ema_steps)  # exact warm-started EMA after warmup
            with torch.no_grad():
                for nm, p in named:
                    ema_w[nm].mul_(1.0 - a).add_(p.detach(), alpha=a)
        counted += n

        if mon:
            tnll, gmean, _gmax, clip = stats.row()
            m = rc.monitor(model, probe)
            ws = weight_stats(named, w0, wb)
            dists_quick = matrix_distances(matrices, w0, wb)
            proj6_norm = float(np.mean([dists_quick[k][0] for k in PROJECTED]))
            gate_n = dists_quick['gate_proj'][0]
            mem = torch.cuda.max_memory_allocated() / 2**30 if dev == 'cuda' else 0.0
            log(f'| {counted/1e6:.2f} | {1-m["kl"]/kl0_probe:.1%} | {m["nll"]:.4f} | {tnll:.4f} | {lr:.2e} | {gmean:.3f} | '
                f'{clip:.0%} | {m["fisher"]:.3e} | {ws["trunk"][0]:.4f} | {ws["trunk"][3]:.4f} | {proj6_norm:.4f} | '
                f'{gate_n:.4f} | {reg_ratio_med:.4f} | {counted/(time.monotonic()-start):.0f} | {mem:.1f} |')

        if at_check:
            budget = pending.pop(0)
            ck_out = out / f'chat-at-{counted}'
            ck_out.mkdir(exist_ok=True)
            model.eval()
            if dev == 'cuda':
                torch.cuda.empty_cache()
            base = rc.CFG['load_base']().to(dev).eval()
            for p in base.parameters():
                p.requires_grad_(False)
            distances = matrix_distances(matrices, w0, wb)
            s4_cur = schatten4_table(matrices)
            with (out / 'matrix-distances.tsv').open('a') as f:
                csv.writer(f, delimiter='\t', lineterminator='\n').writerows(
                    [step, counted, k, *v, s4_cur[k]] for k, v in distances.items()
                )
            dir_prog = float(np.mean([1.0 - v[2] for v in distances.values()]))
            proj6_norm = float(np.mean([distances[k][0] for k in PROJECTED]))
            gate_norm = distances['gate_proj'][0]
            mix_nll, mix_kl = score_stage1(mixed_docs, base, model, ck_out / 'mixed.tsv')
            wiki_val, _, _ = rc.measure(model, base, wiki['validation'], dev, rc.TEMPERATURES)
            t_rec = rc.TEMPERATURES[int(np.argmin(wiki_val[:, 1]))]
            wiki_test, wiki_act, _ = rc.measure(model, base, wiki['test'], dev, (1.0, t_rec))
            wiki_kl_gap = 1.0 - float(wiki_test[0, 0]) / wiki_kl_instruct
            wiki_kl_cal_gap = 1.0 - float(wiki_test[1, 0]) / wiki_kl_instruct_cal
            wiki_hidden_gap = 1.0 - float(wiki_act.sum() / wiki_chat_act.sum())
            depth_gaps = {
                dk: (1.0 - float(wiki_act[sl].sum() / wiki_chat_act[sl].sum()) if wiki_chat_act[sl].sum() > 0 else float('nan'))
                for dk, sl in rc.DEPTHS.items()
            }
            chat_kl, p_eos, p_im_end, top1_counts, demos = eval_chat(
                model, base, chat_contexts, base_chat_lp, base_chat_prob, tok, fmt_prompts,
                ck_out, f'Scout ({counted:,})', eos, im_end_id, smoke,
            )
            chat_kl_gap = 1.0 - chat_kl / chat_kl_instruct
            mix_kl_gap = 1.0 - float(mix_kl) / float(base_mix_kl)
            src_kl = per_source_kl(ck_out / 'mixed.tsv')
            ema_mix_kl = ema_mix_kl_gap = ema_mix_nll = float('nan')
            if ema_w is not None and ema_steps > 0:
                w_cur = {nm: p.detach().to('cpu', copy=True) for nm, p in named}
                for nm, p in named:
                    p.data.copy_(ema_w[nm])
                e_nll, e_kl = score_stage1(mixed_docs, base, model, ck_out / 'mixed-ema.tsv')
                ema_mix_nll, ema_mix_kl = float(e_nll), float(e_kl)
                ema_mix_kl_gap = 1.0 - ema_mix_kl / float(base_mix_kl)
                if ema_mix_kl < best_mix_kl:
                    best_mix_kl = ema_mix_kl
                    model.save_pretrained(out / 'best-mix-model')
                    (out / 'best-targets.txt').write_text(f'{counted}-ema')
                for nm, p in named:
                    p.data.copy_(w_cur[nm].to(p.device, dtype=p.dtype))
                del w_cur
            if mix_kl < best_mix_kl:
                best_mix_kl = float(mix_kl)
                model.save_pretrained(out / 'best-mix-model')
                (out / 'best-targets.txt').write_text(str(counted))
            if not pending:
                model.save_pretrained(out / 'final-model')
            del base
            if dev == 'cuda':
                torch.cuda.empty_cache()
            model.train()

            row_rec = dict(
                budget=budget, targets=counted, step=step, lr=lr,
                mix_kl=float(mix_kl), mix_kl_gap=mix_kl_gap, mix_nll=float(mix_nll),
                ema_mix_kl=ema_mix_kl, ema_mix_kl_gap=ema_mix_kl_gap, ema_mix_nll=ema_mix_nll,
                wiki_kl_gap=wiki_kl_gap, wiki_kl_cal_gap=wiki_kl_cal_gap, wiki_t=t_rec,
                wiki_hidden_gap=wiki_hidden_gap,
                hidden_early=depth_gaps['early'], hidden_mid=depth_gaps['mid'], hidden_late=depth_gaps['late'],
                chat_kl_gap=chat_kl_gap, chat_p_eos=p_eos, chat_p_im_end=p_im_end,
                direction_progress=dir_prog, proj6_norm_W0=proj6_norm, gate_norm_W0=gate_norm,
                dolma_nll=m['nll'], fisher=m['fisher'],
            )
            curve_rows.append(row_rec)
            first_row = not (out / 'curve.tsv').exists()
            with (out / 'curve.tsv').open('a') as f:
                w = csv.DictWriter(f, fieldnames=list(row_rec), delimiter='\t', lineterminator='\n')
                if first_row:
                    w.writeheader()
                w.writerow(row_rec)
            ema_str = f' | EMA mix KL {ema_mix_kl:.4f} ({ema_mix_kl_gap:.1%})' if math.isfinite(ema_mix_kl) else ''
            log(f'\nCheckpoint {budget:,} ({counted:,} targets, step {step}): mix KL {mix_kl:.4f} ({mix_kl_gap:.1%}){ema_str}, '
                f'mix NLL {mix_nll:.4f}, Wiki KL {wiki_kl_gap:.1%} (T*={t_rec}: {wiki_kl_cal_gap:.1%}), '
                f'hidden {wiki_hidden_gap:.1%} (E {depth_gaps["early"]:.1%} / M {depth_gaps["mid"]:.1%} / L {depth_gaps["late"]:.1%}), '
                f'chat KL {chat_kl_gap:.1%} (p_eos={p_eos:.3f}, top1={top1_counts}), '
                f'dir_prog {dir_prog:+.2%}, proj6_norm {proj6_norm:.4f}, gate_norm {gate_norm:.4f}.')
            log('Per-source KL: ' + ', '.join(f'{k}={v[1]:.4f}' for k, v in src_kl.items())
                + ' | Per-type dir: ' + ', '.join(f'{k.replace("_proj","")}={v[2]:.4f}' for k, v in distances.items()))
            log('Median S4: ' + ', '.join(f'{k.replace("_proj","")}={s4_cur[k]:.5f}' for k in SPIKE_KINDS))
            if demos:
                log(f'Chat demos ({counted:,}): name={demos["chat"][0]!r} | france={demos["chat"][1]!r} | lock={demos["chat"][3]!r}')
            print(f'CHECKPOINT SAVED {budget:,} (mix_kl={mix_kl:.4f}, mix_kl_gap={mix_kl_gap:.1%}, hidden={wiki_hidden_gap:.1%}, dir_prog={dir_prog:+.2%}, proj6={proj6_norm:.4f}, gate={gate_norm:.4f})', flush=True)
            if early_stop and not smoke and budget == 4_000_000 and (m['nll'] > 2.75 or mix_kl > 0.48):
                log(f'EARLY STOPPED at 4M: Dolma NLL {m["nll"]:.4f} (>2.75) or mix KL {mix_kl:.4f} (>0.48).')
                break
            if not pending:
                break

    if kfac is not None:
        kfac.remove()
    elapsed = time.monotonic() - start
    log(f'\nFinished {counted:,} targets in {elapsed:.0f}s. Best mix KL: {best_mix_kl:.4f}.')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--reg', type=str, default='rot_wd', choices=('none', 'rot_wd', 'schatten4', 'rot_wd_s4', 'decoupled_kfac', 'coupled_l2'))
    ap.add_argument('--shrink', type=float, default=0.35)
    ap.add_argument('--gate-shrink', type=float, default=0.20)
    ap.add_argument('--reg-ratio', type=float, default=0.12)
    ap.add_argument('--data', type=Path, default=DATA_DIR)
    ap.add_argument('--max-targets', type=int, default=16_000_000)
    ap.add_argument('--peak-lr', type=float, default=PEAK_LR)
    ap.add_argument('--min-lr', type=float, default=MIN_LR)
    ap.add_argument('--chat-every', type=int, default=4)
    ap.add_argument('--schedule-targets', type=int, default=0)
    ap.add_argument('--out-name', type=str, default=None)
    ap.add_argument('--no-early-stop', action='store_true')
    ap.add_argument('--schedule', type=str, default='cosine', choices=('cosine', 'wsd'))
    ap.add_argument('--decay-targets', type=int, default=4_000_000)
    ap.add_argument('--ema-decay', type=float, default=0.0)
    a = ap.parse_args()
    main(a.smoke, a.reg, a.shrink, a.gate_shrink, a.reg_ratio, a.data, a.max_targets, a.peak_lr, a.min_lr, a.chat_every, a.schedule_targets, a.out_name, not a.no_early_stop, a.schedule, a.decay_targets, a.ema_decay)
