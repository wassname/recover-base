"""Moon-shot OLMo 3 7B base recovery: 16M targets on fresh Dolma 3 with all four bottlenecks fixed together.

Changes vs fixed40m (r=0.04):
  1. No Hoyer penalty (zero gain at 4M, positive-feedback blowup to 39% of NLL grad on gate_proj).
  2. 32 rows/step (~65k targets, 8x larger batch), 25-step warmup to peak lr=3e-5, cosine decay to 3e-6.
  3. Rung 3 diagonal K-FAC curvature-weighted L2: lambda_k * sqrt(g_i * a_j) * W_ij (r=0.04, EMA on plain rows),
     with radial Adam projection on the six normalized block types (all except gate_proj).
  4. Fixed chat-template wrapping (50% of rows): short user prefixes (5-40 tokens) on half of wrapped docs (>=64 tok),
     with no EOS loss inside wrapped chat turns (plain rows already supervise EOS).

    HF_HUB_OFFLINE=1 .venv/bin/python scripts/olmo/run_moonshot.py --smoke
    modal run --detach --name recover-base-flagship40m modal/app.py --h200 --timeout-seconds 18000 \\
        --cmd "python -u scripts/olmo/run_moonshot.py --data outputs/olmo/data-dedup40m --max-targets 40000000 --peak-lr 3e-5 --min-lr 2e-6 --l2-ratio 0.08 --chat-every 4"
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
from demo import PROMPTS as PLAIN_PROMPTS, complete as complete_plain
from olmo import run_curve as rc
from olmo.chat_template_check import PROMPTS as CHAT_PROMPTS, generate_all as complete_chat
from olmo.prepare_dolma import BASE
from olmo.run_full import (
    GROUPS, PROJECTED, QUESTIONS, SPIKE_KINDS, STAGES,
    adamw_kahan, group, matrix_distances, spike_matrices, template_parts, tokenizer, weight_stats,
)
from olmo.stage1_eval import WEIGHTS, score_stage1
from run_pilot import load

ROWS_PER_STEP = 32
WARMUP = 25
PEAK_LR = 3e-5
MIN_LR = 3e-6
L2_RATIO = 0.04
KFAC_DECAY = 0.9
MAX_TARGETS = 16_000_000
CKPTS = (4_000_000, 8_000_000, 12_000_000, 16_000_000)
DATA_DIR = Path('outputs/olmo/data-fresh40m')
EVAL_FILE = Path('outputs/olmo/stage1-eval-1000.json')
OUT_NAME = 'run-moonshot-b32-lr3e-5-cos-kfac0.04-shortchat-16M'


def lr_cosine(step, peak, min_lr, warmup, total_steps):
    if step <= warmup:
        return peak * (step / warmup)
    t = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return min_lr + 0.5 * (peak - min_lr) * (1.0 + math.cos(math.pi * t))


def build_good_start_mask(tok):
    """Boolean array over token IDs that begin a normal word/space (no newlines), preventing '\\n\\n' assistant-start artifacts."""
    n = max(tok.vocab_size, len(tok))
    good = np.zeros(n, dtype=bool)
    for tid in range(n):
        s = tok.decode([tid])
        if s and '\n' not in s and '\r' not in s and (s[0] == ' ' or s[0].isalnum()):
            good[tid] = True
    return good


def wrap_row_moonshot(ids, keep, parts, eos, rng, good_start=None):
    """Wrap each packed doc in Instruct's chat template: 50% short user prefix (5-40 tok) on docs >=64 tok, clean start, no EOS loss."""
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


class DiagonalKFAC:
    """Running EMA of per-channel input (a) and output-gradient (g) second moments on plain pre-training rows.

    Overwrites row_a/row_g per row so gradient-checkpointing recomputation cannot double-count.
    """

    def __init__(self, model, decay=KFAC_DECAY):
        self.decay = decay
        self.active = False
        self.batch_n = 1.0
        self.count = 0
        self.names = []
        self.ema_a, self.ema_g = {}, {}
        self.row_a, self.row_g = {}, {}
        self.handles = []
        for mod_name, mod in model.named_modules():
            if not isinstance(mod, torch.nn.Linear):
                continue
            kind = mod_name.split('.')[-1]
            if kind not in SPIKE_KINDS:
                continue
            wname = f'{mod_name}.weight'
            self.names.append(wname)
            self.ema_a[wname] = torch.zeros(mod.in_features, device=mod.weight.device, dtype=torch.float32)
            self.ema_g[wname] = torch.zeros(mod.out_features, device=mod.weight.device, dtype=torch.float32)

            def fwd(_m, inp, out, wn=wname):
                if not self.active:
                    return
                self.row_a[wn] = inp[0].detach().float().square().mean(dim=(0, 1))
                if out.requires_grad:
                    out.register_hook(lambda grad, wn=wn: self._save_g(wn, grad))

            self.handles.append(mod.register_forward_hook(fwd))
        assert len(self.names) > 0

    def _save_g(self, wname, grad):
        if self.active:
            # Unscale by batch_n so g_i = E_t[(d l_t / d y_{t,i})^2] is invariant to batch size.
            self.row_g[wname] = (grad.detach().float() * self.batch_n).square().mean(dim=(0, 1))

    @torch.no_grad()
    def commit_row(self):
        assert len(self.row_a) == len(self.names) and len(self.row_g) == len(self.names), (
            len(self.row_a), len(self.row_g), len(self.names)
        )
        d = self.decay
        for wn in self.names:
            self.ema_a[wn].mul_(d).add_(self.row_a[wn], alpha=1.0 - d)
            self.ema_g[wn].mul_(d).add_(self.row_g[wn], alpha=1.0 - d)
        self.row_a.clear()
        self.row_g.clear()
        self.count += 1

    @torch.no_grad()
    def rms_factors(self, wname):
        assert self.count > 0
        bc = 1.0 - self.decay ** self.count
        sa = (self.ema_a[wname] / bc).clamp_min(1e-12).sqrt()
        sg = (self.ema_g[wname] / bc).clamp_min(1e-12).sqrt()
        return sa, sg

    @torch.no_grad()
    def dynamic_range(self):
        out = {}
        for kind in SPIKE_KINDS:
            ratios_a, ratios_g = [], []
            for wn in self.names:
                if wn.split('.')[-2] != kind:
                    continue
                sa, sg = self.rms_factors(wn)
                ratios_a.append((sa.max() / sa.median().clamp_min(1e-12)).item())
                ratios_g.append((sg.max() / sg.median().clamp_min(1e-12)).item())
            out[kind] = (float(np.median(ratios_a)), float(np.median(ratios_g)))
        return out

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()


@torch.no_grad()
def coupled_kfac_l2(matrices, kfac, ratio, coeff, measure):
    """Add lambda_k * sqrt(g_i * a_j) * W_ij to p.grad before clipping and Adam."""
    readings = {}
    for kind in SPIKE_KINDS:
        items = [(n, p) for n, p in matrices if n.split('.')[-2] == kind]
        if measure or kind not in coeff:
            gn = math.sqrt(sum(p.grad.float().square().sum().item() for _, p in items))
            pn = math.sqrt(sum(
                ((sg[:, None] * sa[None, :]) * p.float()).square().sum().item()
                for n, p in items for sa, sg in [kfac.rms_factors(n)]
            ))
            if kind not in coeff:
                assert math.isfinite(pn) and pn > 0 and math.isfinite(gn) and gn > 0, (kind, pn, gn)
                coeff[kind] = ratio * gn / pn
            readings[kind] = (coeff[kind] * pn / gn, coeff[kind])
        c = coeff[kind]
        for n, p in items:
            sa, sg = kfac.rms_factors(n)
            p.grad.add_((sg[:, None] * sa[None, :]) * p.float(), alpha=c)
    return readings


@torch.inference_mode()
def eval_chat(model, base, chat_contexts, base_logprobs, base_probs, tok, fmt_prompts, out_dir, label, eos_id, im_end_id, smoke):
    model_lp = torch.stack([model(x, use_cache=False).logits[0, -1].float().log_softmax(-1) for x in chat_contexts])
    model_p = model_lp.exp()
    vals = (base_probs * (base_logprobs - model_lp)).sum(-1).tolist()
    p_eos = float(model_p[:, eos_id].mean().item())
    p_im_end = float(model_p[:, im_end_id].mean().item()) if im_end_id is not None else 0.0
    top_ids = model_lp.argmax(-1).tolist()
    if tok is not None:
        top1_counts = collections.Counter(tok.decode([i]) for i in top_ids).most_common(5)
    else:
        top1_counts = collections.Counter(str(i) for i in top_ids).most_common(5)
    qs = QUESTIONS[:2] if smoke else QUESTIONS
    with (out_dir / 'chat-kl.tsv').open('w') as f:
        csv.writer(f, delimiter='\t', lineterminator='\n').writerows([('model', 'question', 'kl_base_model'), *zip([label] * len(qs), qs, vals, strict=True)])
    demos = {}
    if not smoke:
        demos['chat'] = complete_chat(model, tok, fmt_prompts)
        demos['plain'] = complete_plain(model, tok)
        (out_dir / 'chat-demo.json').write_text(json.dumps({
            'prompts': CHAT_PROMPTS, 'outputs': {label: demos['chat']},
            'p_eos': p_eos, 'p_im_end': p_im_end, 'top1': top1_counts,
        }, indent=2, ensure_ascii=False))
        (out_dir / 'plain-demo.json').write_text(json.dumps({'prompts': PLAIN_PROMPTS, 'outputs': {label: demos['plain']}}, indent=2, ensure_ascii=False))
    return float(np.mean(vals)), p_eos, p_im_end, top1_counts, demos


def per_source_kl(path: Path):
    sums = collections.defaultdict(lambda: [0, 0.0, 0.0])
    for r in csv.DictReader(path.open(), delimiter='\t'):
        a = sums[r['source']]; a[0] += int(r['targets']); a[1] += float(r['nll_sum']); a[2] += float(r['kl_sum'])
    return {k: (sums[k][1] / sums[k][0], sums[k][2] / sums[k][0]) for k in WEIGHTS if k in sums}


def setup_smoke_moonshot():
    """Tiny random OLMo 3 on CPU with packed two-doc rows so short-prefix wrap, EOS mask, and checkpointed K-FAC are all exercised."""
    rc.setup_smoke()
    d = rc.CFG['data']
    rng = np.random.default_rng(7)
    # 64 rows x 128 tokens; ids 0..59 content, 60..62 synthetic chat template, 63 EOS.
    x = rng.integers(0, 60, (64, 128), dtype=np.int32)
    x[:, 70] = 63  # doc 1 len 70 (>=64 -> tests short prefix); doc 2 len 57 truncated at row edge
    m = np.ones_like(x, dtype=bool)
    m[:, 0] = False
    m[:, 1:] = x[:, :-1] != 63
    np.save(d / 'train.npy', x)
    np.save(d / 'targets.npy', m)
    n = int(m.sum())
    rc.CFG.update(targets=n, ckpts=(n // 2, n - 64), mon_every=1)
    return 4, 2, (n // 2, n - 64)  # rows_per_step, warmup, ckpts


def main(smoke=False, data_dir=DATA_DIR, max_targets=MAX_TARGETS, peak_lr=PEAK_LR, min_lr=MIN_LR, l2_ratio=L2_RATIO, chat_every=4, schedule_targets=0, out_name=None):
    assert l2_ratio >= 0 and chat_every >= 2
    sched_t = schedule_targets or max_targets
    data_tag = Path(data_dir).name.replace('data-', '')
    chat_pct = int(round(100 / chat_every))
    default_name = f'run-moonshot-{data_tag}-b32-lr{peak_lr:g}-cos-kfac{l2_ratio:g}-chat{chat_pct}pct-{max_targets//10**6}M'
    if smoke:
        rows_per_step, warmup, ckpts = setup_smoke_moonshot()
        data = rc.CFG['data']
        name = out_name or default_name
        out = Path('outputs/olmo/smoke') / name
        dev = 'cpu'
        mon_every = 1
    else:
        rows_per_step, warmup = ROWS_PER_STEP, WARMUP
        ckpts = (4_000_000, 8_000_000, 12_000_000, 16_000_000, 24_000_000, 32_000_000, 40_000_000) if max_targets == 40_000_000 else tuple(range(4_000_000, max_targets + 1, 4_000_000))
        assert ckpts[-1] == max_targets
        data = Path(data_dir)
        name = out_name or default_name
        out = Path('outputs/olmo') / name
        dev = 'cuda'
        mon_every = 30 if max_targets >= 40_000_000 else 15
        manifest = json.loads((data / 'manifest.json').read_text())
        for filename, expected in manifest['sha256'].items():
            assert sha256((data / filename).read_bytes()).hexdigest() == expected, filename
        rc.CFG.update(data=data, targets=manifest['targets'], ckpts=ckpts, mon_every=mon_every,
                      load_base=lambda: load(BASE, STAGES['stage1']))

    out.mkdir(parents=True, exist_ok=True)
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
    reg_desc = (f'Rung 3 diagonal K-FAC sqrt(g*a) L2 (r={l2_ratio:g}) + 6-type radial projection'
                if l2_ratio > 0 else 'none (plain AdamW, no K-FAC, no projection)')
    log(f'# OLMo 3 7B Moon Shot ({max_targets//10**6}M on {data.name}): 32-row cosine {peak_lr:g}->{min_lr:g}, {reg_desc}, {chat_pct}% clean-cut chat wrap\n\n'
        f'argv: `{shlex.join(sys.argv)}`\n\n'
        + rc.config_table({
            'recipe': f'full FT, bf16 Kahan-Adam, no Hoyer, {reg_desc}',
            'batch': f'{rows_per_step} x 2048-token source rows/step (~{int(rows_per_step * targets_per_row):,} targets/step), {chat_pct}% wrapped (every {chat_every} rows)',
            'schedule': f'{warmup}-step warmup to {peak_lr:g}, cosine decay to {min_lr:g} over ~{total_steps} steps',
            'chat wrap': '50% short user prefix (5-40 tok) on docs >=64 tok, clean non-newline assistant start, no EOS loss in chat turns',
            'data': f'`{data}` (shuffled seed 717, one pass)',
            'eval': 'stage1-eval-1000 (6 sources, 128k targets), WikiText test + early/mid/late hidden states, 24 No Robots chat KL + p(eos)/top1, 5 chat + 11 plain demos',
            'checkpoints': ', '.join(f'{c/1e6:g}M' for c in ckpts),
        }) + '\n\n'
        'SHOULD [no duplicate memorization]: train NLL stays >=2.00 through 40M (never collapses to 1.75 like data-fresh40m).\n\n'
        'SHOULD [new best plain-text recovery]: mix_kl < 0.415 (>53.2% gap closed, beating 16M 0.4260 / 52.0% and fixed40m 0.4477 / 49.6%) across all 6 stage-1 sources.\n\n'
        'SHOULD [deeper representation + direction progress]: wiki_hidden_gap > 20.5% and positive direction_progress across block types; curv_l2/NLL stays near calibration with gate_norm in [0.965, 0.988].\n\n'
        'SHOULD [clean chat behavior]: chat_p_eos < 0.05, top1 not dominated by newlines, chat KL >= 65%, dropping assistant identity without empty replies or looping.\n')

    model = rc.CFG['load_chat']().to(dev, torch.bfloat16)
    named = [(n, p) for n, p in model.named_parameters()]
    for _, p in named:
        p.requires_grad_(True)
    w0 = {n: p.detach().to('cpu', copy=True) for n, p in named}
    state = {n: (torch.zeros_like(p), torch.zeros_like(p), torch.zeros_like(p)) for n, p in named}
    matrices = spike_matrices(named)

    # Enable gradient checkpointing in smoke too so hook idempotency is verified on the exact GPU code path.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    kfac = DiagonalKFAC(model, decay=KFAC_DECAY) if l2_ratio > 0 else None

    # Prepare baselines once before training.
    probe = rc.probe_set(dev)
    base = rc.CFG['load_base']().to(dev).eval()
    for p in base.parameters():
        p.requires_grad_(False)
    wb = {n: p.detach().to('cpu', copy=True) for n, p in base.named_parameters()}
    mb = rc.monitor(base, probe, reference=True)
    m0 = rc.monitor(model, probe)
    kl0_probe, kl0_probe_t = m0['kl'], m0['kl_t']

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

    log(f'\nBaseline (Instruct -> stage-1 Base): mixed NLL {base_mix_nll:.4f}, mixed KL {base_mix_kl:.4f}, '
        f'WikiText test KL {wiki_kl_instruct:.4f} (T*={t_chat}: {wiki_kl_instruct_cal:.4f}), '
        f'chat first-token KL {chat_kl_instruct:.4f} (p_eos Instruct {inst_p_eos:.4f}, Base {base_p_eos:.4f}), '
        f'Fisher {m0["fisher"]:.4g} (Base {mb["fisher"]:.4g}), '
        f'Dolma monitor NLL {m0["nll"]:.4f} (Base {mb["nll"]:.4f}).\n')
    log('| targets (M) | probe KL gap↑ | Dolma NLL↓ | train NLL↓ | lr | grad mean | clipped | Fisher | trunk ΔW/W0 | trunk dist↓ | lm_head dist↓ | curv/NLL gate | targets/s | peak GiB |\n'
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')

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
    counted = wrapped_targets = tot_short = tot_wrapped_docs = tot_clean = plain_rows_seen = 0
    start = time.monotonic()

    for step, row in enumerate(range(0, len(x), rows_per_step), 1):
        rows = order[row:min(row + rows_per_step, len(x))]
        batch = []
        is_plain = []
        for j, (ids, keep) in enumerate(zip(x[rows], mask[rows], strict=True)):
            if j % chat_every == chat_every - 1:
                w_ids, w_keep, (sc, wd, cs) = wrap_row_moonshot(ids, keep, parts, eos, split_rng, good_start)
                if smoke:
                    assert np.array_equal(w_ids[w_keep], ids[keep & (ids != eos)]), 'wrapped targets must match non-EOS content tokens'
                    assert not np.isin(w_ids[w_keep], [60, 61, eos]).any(), 'template headers and EOS must never be supervised in wrapped rows'
                    assert wd == 2, wd
                batch.append((w_ids, w_keep))
                is_plain.append(False)
                wrapped_targets += int(w_keep[1:].sum())
                tot_short += sc; tot_wrapped_docs += wd; tot_clean += cs
            else:
                batch.append((ids, keep))
                is_plain.append(True)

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
        gate_ratio = float('nan')
        if kfac is not None and step > warmup:
            readings = coupled_kfac_l2(matrices, kfac, l2_ratio, coeff, mon or step == warmup + 1)
            if step == warmup + 1:
                dr = kfac.dynamic_range()
                log(f'\nDiagonal K-FAC calibrated at step {step} ({plain_rows_seen} plain rows, EMA count {kfac.count}): '
                    f'lambda={{{", ".join(f"{k}:{v:.3e}" for k, v in coeff.items())}}}; '
                    f'median max/med RMS (a,g)={{{", ".join(f"{k}:({v[0]:.1f},{v[1]:.1f})" for k, v in dr.items())}}}.\n')
                if smoke:
                    for k, (r_val, _) in readings.items():
                        assert abs(r_val - l2_ratio) < 1e-4, (k, r_val)
            if readings:
                gate_ratio = readings['gate_proj'][0]
                with (out / 'l2-gradient.tsv').open('a') as f:
                    w = csv.writer(f, delimiter='\t', lineterminator='\n')
                    for k, (r_val, lam) in readings.items():
                        w.writerow([step, counted + n, k, lam, r_val])

        gn = torch.nn.utils.clip_grad_norm_([p for _, p in named], 1.0, error_if_nonfinite=True).item()
        stats.add(step_nll, n, gn)
        lr = lr_cosine(step, peak_lr, min_lr, warmup, total_steps)
        adamw_kahan(named, state, lr, step, wd=0.0, project=(l2_ratio > 0))
        counted += n

        if mon:
            tnll, gmean, _gmax, clip = stats.row()
            c_before = kfac.count if kfac is not None else 0
            m = rc.monitor(model, probe)
            assert (kfac.count if kfac is not None else 0) == c_before, 'monitor must not update K-FAC EMA'
            ws = weight_stats(named, w0, wb)
            mem = torch.cuda.max_memory_allocated() / 2**30 if dev == 'cuda' else 0.0
            log(f'| {counted/1e6:.2f} | {1-m["kl"]/kl0_probe:.1%} | {m["nll"]:.4f} | {tnll:.4f} | {lr:.2e} | {gmean:.3f} | '
                f'{clip:.0%} | {m["fisher"]:.3e} | {ws["trunk"][0]:.4f} | {ws["trunk"][3]:.4f} | {ws["lm_head"][3]:.4f} | '
                f'{gate_ratio:.4f} | {counted/(time.monotonic()-start):.0f} | {mem:.1f} |')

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
            with (out / 'matrix-distances.tsv').open('a') as f:
                csv.writer(f, delimiter='\t', lineterminator='\n').writerows(
                    [step, counted, k, *v] for k, v in distances.items()
                )
            dir_prog = float(np.mean([1.0 - v[2] for v in distances.values()]))
            gate_norm = distances['gate_proj'][0]
            if smoke and l2_ratio > 0:
                for k in PROJECTED:
                    assert abs(distances[k][0] - 1.0) < 1e-3, (k, distances[k][0])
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
                ck_out, f'Moonshot ({counted:,})', eos, im_end_id, smoke,
            )
            chat_kl_gap = 1.0 - chat_kl / chat_kl_instruct
            mix_kl_gap = 1.0 - float(mix_kl) / float(base_mix_kl)
            src_kl = per_source_kl(ck_out / 'mixed.tsv')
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
                wiki_kl_gap=wiki_kl_gap, wiki_kl_cal_gap=wiki_kl_cal_gap, wiki_t=t_rec,
                wiki_hidden_gap=wiki_hidden_gap,
                hidden_early=depth_gaps['early'], hidden_mid=depth_gaps['mid'], hidden_late=depth_gaps['late'],
                chat_kl_gap=chat_kl_gap, chat_p_eos=p_eos, chat_p_im_end=p_im_end,
                direction_progress=dir_prog, gate_norm_W0=gate_norm,
                dolma_nll=m['nll'], fisher=m['fisher'],
            )
            curve_rows.append(row_rec)
            first_row = not (out / 'curve.tsv').exists()
            with (out / 'curve.tsv').open('a') as f:
                w = csv.DictWriter(f, fieldnames=list(row_rec), delimiter='\t', lineterminator='\n')
                if first_row:
                    w.writeheader()
                w.writerow(row_rec)
            log(f'\nCheckpoint {budget:,} ({counted:,} targets, step {step}): mix KL {mix_kl:.4f} ({mix_kl_gap:.1%}), '
                f'mix NLL {mix_nll:.4f}, Wiki KL {wiki_kl_gap:.1%} (T*={t_rec}: {wiki_kl_cal_gap:.1%}), '
                f'hidden {wiki_hidden_gap:.1%} (E {depth_gaps["early"]:.1%} / M {depth_gaps["mid"]:.1%} / L {depth_gaps["late"]:.1%}), '
                f'chat KL {chat_kl_gap:.1%} (p_eos={p_eos:.3f}, p_im_end={p_im_end:.3f}, top1={top1_counts}), '
                f'dir_prog {dir_prog:+.2%}, gate_norm {gate_norm:.4f}.')
            log('Per-source KL: ' + ', '.join(f'{k}={v[1]:.4f}' for k, v in src_kl.items())
                + ' | Per-type dir: ' + ', '.join(f'{k.replace("_proj","")}={v[2]:.4f}' for k, v in distances.items()))
            if demos:
                log(f'Chat demos ({counted:,}): name={demos["chat"][0]!r} | france={demos["chat"][1]!r} | lock={demos["chat"][3]!r}')
            print(f'CHECKPOINT SAVED {budget:,} (mix_kl={mix_kl:.4f}, mix_kl_gap={mix_kl_gap:.1%}, hidden={wiki_hidden_gap:.1%}, chat={chat_kl_gap:.1%}, p_eos={p_eos:.3f})', flush=True)
            if not pending:
                break

    if kfac is not None:
        kfac.remove()
        assert kfac.count == plain_rows_seen, (kfac.count, plain_rows_seen)
    assert not pending, f'Unreached checkpoints: {pending}'
    elapsed = time.monotonic() - start
    log(f'\nWrapped targets: {wrapped_targets:,}/{counted:,} ({wrapped_targets/counted:.1%}); '
        f'short user prefixes: {tot_short:,}/{tot_wrapped_docs:,}, clean non-newline starts: {tot_clean:,}/{tot_wrapped_docs:,} (no EOS loss in chat turns).')
    log(f'Trained {counted:,} targets in {elapsed:.0f} s. Best mix KL: {best_mix_kl:.4f} at {(out / "best-targets.txt").read_text()} targets.\n')
    log('## Final checkpoint summary\n\n'
        '| Targets (M) | Mixed KL gap↑ | Mixed KL↓ | Mixed NLL↓ | Wiki KL gap↑ | Hidden (E/M/L)↑ | Chat KL gap↑ | p(eos) | Dir prog↑ | Gate norm |\n'
        '|---:|---:|---:|---:|---:|:--|---:|---:|---:|---:|\n'
        + '\n'.join(
            f'| {r["targets"]/1e6:.2f} | {r["mix_kl_gap"]:.1%} | {r["mix_kl"]:.4f} | {r["mix_nll"]:.4f} | '
            f'{r["wiki_kl_gap"]:.1%} | {r["wiki_hidden_gap"]:.1%} ({r["hidden_early"]:.0%}/{r["hidden_mid"]:.0%}/{r["hidden_late"]:.0%}) | '
            f'{r["chat_kl_gap"]:.1%} | {r["chat_p_eos"]:.3f} | '
            f'{r["direction_progress"]:+.2%} | {r["gate_norm_W0"]:.4f} |'
            for r in curve_rows
        ) + f'\n\nLog: `{out / "run.md"}`\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--smoke', action='store_true')
    cli.add_argument('--data', type=Path, default=DATA_DIR)
    cli.add_argument('--max-targets', type=int, default=MAX_TARGETS)
    cli.add_argument('--peak-lr', type=float, default=PEAK_LR)
    cli.add_argument('--min-lr', type=float, default=MIN_LR)
    cli.add_argument('--l2-ratio', type=float, default=L2_RATIO)
    cli.add_argument('--chat-every', type=int, default=4)
    cli.add_argument('--schedule-targets', type=int, default=0, help='cosine horizon in targets (0 = max_targets)')
    cli.add_argument('--out-name', type=str, default=None)
    a = cli.parse_args()
    main(a.smoke, a.data, a.max_targets, a.peak_lr, a.min_lr, a.l2_ratio, a.chat_every, a.schedule_targets, a.out_name)
