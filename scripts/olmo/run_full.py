"""OLMo 3 7B Instruct -> Base: full fine-tuning on Dolma 3 (every weight, incl. lm_head, embeddings and norm gains).

Question: is rank-32 LoRA what caps recovery near 56% KL gap closed? Base and Instruct differ by ~26% in every block
matrix and 47% in lm_head (outputs/olmo/geometry.tsv), and rank 32 holds only 4-10% of the block difference.
Compared with run-plain-shuf (LoRA, same data order, seed and batch) at the same targets.

Same data, row order, batch and scoring as run_curve.py. Differences: all weights train; AdamW betas (0.9, 0.95)
as in OLMo pre-training; LR warmup then cosine decay to 0 at the end of the run; bf16 weights and moments with
a Kahan compensation buffer (fp32 AdamW would need ~112 GB; this needs ~75 GB + activations). Checkpoints go to outputs/olmo/ckpt/ (14.6 GB each, not retrieved).

    uv run python scripts/olmo/run_full.py --lr 1e-5 --max-targets 4000000   # GPU, >= 94 GB card
    uv run python scripts/olmo/run_full.py --smoke                           # CPU, tiny random model
"""
import argparse
import collections
from contextlib import nullcontext
import csv
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).parent.parent))
from demo import demo
from olmo import run_curve as rc
from olmo.prepare_dolma import BASE, INSTRUCT, INSTRUCT_REV
from olmo.chat_template_check import CKPTS, PROMPTS, RUN as PLAIN_LORA, generate_all
from peft import PeftModel
from transformers import AutoTokenizer
from olmo.score_stages import STAGES
from olmo.relative_sam import perturbed, sharpness
from olmo.threshold_control import threshold_control
from olmo.stage1_eval import WEIGHTS, score_stage1
from run_pilot import load

WARMUP, BETAS, CHUNK = 50, (0.9, 0.95), 1 << 25  # CHUNK: elements per optimizer slice, bounds fp32 temporaries to ~0.13 GB each
GROUPS = ('trunk', 'lm_head', 'norm', 'embed')
NO_DECAY = ('embed', 'norm')  # OLMo skips embeddings; norm gains set the scale the post-norms otherwise cancel, so decaying them changes the function (stage-1 runs before 2026-12-09 decayed them)
QUESTION_STAGE1 = ('Question: how much of the gap from Instruct to the pre-trained base (end of stage 1) does full fine-tuning on Dolma 3 close, '
                   'and does decoupled L2 (--shrink) help? "Base" below means the stage-1 checkpoint, except in the demo, whose Base column is the released base.')


def group(name):
    return 'lm_head' if 'lm_head' in name else 'embed' if 'embed_tokens' in name else 'norm' if 'norm' in name else 'trunk'


@torch.no_grad()
def adamw_kahan(named, state, lr, step, wd=0., eps=1e-8, measure=False, project=False):
    """AdamW on bf16 weights with a bf16 Kahan compensation buffer per weight: the rounding error of each write is kept
    and added back next step, so updates far below bf16 resolution (~0.4% of a weight) accumulate instead of vanishing.
    Moments are bf16, rounded to nearest. Returns ||ΔW||^2 of the stored bf16 weights per group when `measure`."""
    moved = collections.defaultdict(float); b1, b2 = BETAS
    for name, p in named:
        m, v, c = state[name]; pf, gf, mf, vf, cf = p.view(-1), p.grad.view(-1), m.view(-1), v.view(-1), c.view(-1)
        tangent = project and p.ndim == 2 and name.split('.')[-2] in PROJECTED
        chunk = pf.numel() if tangent else CHUNK  # one dot product over the whole projected matrix
        for i in range(0, pf.numel(), chunk):
            sl = slice(i, i + chunk); g = gf[sl].float(); w = pf[sl].to(torch.float32, copy=True); exact = w + cf[sl].float()
            m32 = mf[sl].float().mul_(b1).add_(g, alpha=1-b1); v32 = vf[sl].float().mul_(b2).addcmul_(g, g, value=1-b2)
            u = (m32 / (1-b1**step)) / (v32 / (1-b2**step)).sqrt_().add_(eps)
            if tangent: u -= (torch.dot(u, w) / torch.dot(w, w)) * w
            exact -= lr * (u + (0. if group(name) in NO_DECAY else wd) * exact)
            pf[sl] = exact; cf[sl] = exact - pf[sl].float(); mf[sl] = m32; vf[sl] = v32
            if measure: moved[group(name)] += (pf[sl].float() - w).square().sum().item()
        p.grad = None
    return moved


@torch.no_grad()
def weight_stats(named, w0, wb):
    """Per group: ||W - W0|| / ||W0||, ||W|| / ||W0||, and the weight-space distance to Base relative to Instruct's,
    ||W - Wb|| / ||W0 - Wb|| (< 1 = closer to Base; a magnitude, not an angle). W0 and Wb are held in CPU RAM."""
    d2, n2, w2, b2, b02 = (collections.defaultdict(float) for _ in range(5))
    for name, p in named:
        k = group(name); ref = w0[name].to(p.device).float(); base = wb[name].to(p.device).float(); w = p.float()
        d2[k] += (w - ref).square().sum().item(); n2[k] += ref.square().sum().item(); w2[k] += w.square().sum().item()
        b2[k] += (w - base).square().sum().item(); b02[k] += (ref - base).square().sum().item()
    return {k: (math.sqrt(d2[k]/n2[k]), math.sqrt(w2[k]/n2[k]), n2[k], math.sqrt(b2[k]/b02[k]) if b02[k] else float('nan')) for k in n2}  # nan: group identical in Base and Instruct (smoke norms)


SPIKE_KINDS = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')


PROJECTED = set(SPIKE_KINDS) - {'gate_proj'}


def hoyer_rows(p):
    s = torch.linalg.vector_norm(p, dim=1, dtype=torch.float32); a = s.sum(); b = s.square().sum()
    h = a.square()/(s.numel()*b)
    inv_s = torch.where(s == 0, 0., s.reciprocal())  # zero subgradient of the Euclidean norm at a zero row
    return h, 2*h*(inv_s/a-1/b), s


@torch.no_grad()
def hoyer_table(named):
    vals = collections.defaultdict(list)
    for n,p in spike_matrices(named): vals[n.split('.')[-2]].append(hoyer_rows(p)[0].item())
    return {k:float(np.median(v)) for k,v in vals.items()}


def spike_matrices(named):
    return [(n, p) for n, p in named if p.ndim == 2 and n.split('.')[-2] in SPIKE_KINDS]


@torch.no_grad()
def coupled_l2(matrices, ratio, coeff, measure, active=(), hcoeff=None):
    """Add the gradient of sum_k lambda_k/2 ||W_k||² before clipping and Adam."""
    readings = {}
    for kind in SPIKE_KINDS:
        weights = [p for n, p in matrices if n.split('.')[-2] == kind]
        terms = [hoyer_rows(p) for p in weights] if kind in active else []
        if measure or kind not in coeff:
            norm = lambda xs: torch.stack([torch.linalg.vector_norm(x, dtype=torch.float32) for x in xs]).norm().item()
            wn, gn = norm(weights), norm([p.grad for p in weights]); hn = norm([d*s for _,d,s in terms]) if terms else 0.
            if kind not in coeff:
                coeff[kind] = ratio * gn / wn
                if terms:
                    zero = torch.stack([(s == 0).sum() for _,_,s in terms]).sum().item()
                    print(f'Hoyer calibration {kind}: {zero} zero-norm rows; ||grad H||={hn:.5g}', flush=True)
                    assert math.isfinite(hn) and hn > 0, (kind, hn, zero)
                    hcoeff[kind] = 0.1 * gn / hn
            l2r = coeff[kind]*wn/gn; hr = hcoeff[kind]*hn/gn if terms else 0.
            readings[kind] = (l2r, hr, math.hypot(l2r,hr))  # radial and tangent penalty gradients are orthogonal
        for p in weights: p.grad.add_(p, alpha=coeff[kind])
        for p, (_,d,_) in zip(weights, terms): p.grad.add_((hcoeff[kind]*d[:,None])*p)
    return readings


@torch.no_grad()
def matrix_distances(matrices, w0, wb):
    """Pool squared distances over layers; for direction normalize each matrix before pooling."""
    sums = collections.defaultdict(list)
    for name, p in matrices:
        w, a, b = p.float(), w0[name].to(p.device, torch.float32), wb[name].to(p.device, torch.float32)
        nw, na, nb = [v.norm() for v in (w, a, b)]
        sums[name.split('.')[-2]].append(torch.stack([nw, na, (w-b).norm(), (a-b).norm(),
            (w/nw-b/nb).norm(), (a/na-b/nb).norm()]))
    return {k: (v[::2]/v[1::2]).tolist() for k, rows in sums.items() for v in [torch.stack(rows).norm(dim=0)]}


def spike(W, v):
    """Scale-free spikiness of one matrix, differentiable in W: log sigma_1^2 - log ||W||_F^2 (log inverse stable rank).
    v is the current estimate of the top right-singular vector (detached), refined by one power iteration per call."""
    Wf = W.float(); u = Wf @ v
    with torch.no_grad(): v_new = Wf.T @ u; v_new /= v_new.norm()
    return u.square().sum().log() - Wf.square().sum().log(), v_new


@torch.no_grad()
def row_kurtosis(W):
    """Scale-free: kurtosis over rows of the per-row RMS (He et al. 2024's outlier statistic, on weights)."""
    r = W.float().square().mean(1)
    return (r.square().mean() / r.mean().square()).item()


@torch.no_grad()
def spike_table(named, vs):
    """Median over layers, per matrix type, of exp(spike) = sigma_1^2/||W||_F^2 and of row kurtosis."""
    out = collections.defaultdict(list)
    for n, p in spike_matrices(named): out[n.split('.')[-2]].append((math.exp(spike(p, vs[n])[0].item()), row_kurtosis(p)))
    return {k: tuple(float(np.median([r[i] for r in v])) for i in range(2)) for k, v in out.items()}


def lr_at(step, peak, steps, schedule):
    if step <= WARMUP or schedule == 'constant': return peak * min(1., step / WARMUP)
    return peak * 0.5 * (1 + math.cos(math.pi * min(1., (step - WARMUP) / (steps - WARMUP))))


# First 24 No Robots test rows in file order with category Open QA, <=130 characters and final '?'.
# HuggingFaceH4/no_robots@e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b; no answers used.
QUESTIONS = (
    'Who is Dale Chihuly and what type of art does he produce?', 'What is the fastest flying bird?',
    'How was Peanut Butter invented?', 'Who was John Jacob Astor?', 'How long was the Revolutionary War?',
    'What is the national bird of Belize?', 'What was the top-selling manga in 2020?', 'Who was the English monarch in 1890?',
    'Who was John T. Scope?', 'What is the Cinque Terre?', 'How many islands is Japan comprised of?', 'When was Samsung founded?',
    'When was the Hoover Dam built?', 'When did the series Vanderpump Rules premiere?', 'What is the largest wine-producing area on the planet?',
    'What is The Ombalantu baobab tree?', 'What are the educational requirements to become a lawyer in NY?',
    'What does boredom mean and what use does it have?', 'What is the Haiku, and where did it originate?',
    'What breed of dog is best for avoiding allergy problems?', 'Which land animal can hold its breath underwater the longest?',
    'What is the International Atomic Time (TAI), and how does it differ from Coordinated Universal Time?',
    'How is gold utilized in different sectors?', 'When were women first admitted to West Point?',
)


def tokenizer():
    return AutoTokenizer.from_pretrained(INSTRUCT, revision=INSTRUCT_REV, local_files_only=True)


def template_parts(tok):
    rendered = tok.apply_chat_template([{'role':'user','content':'USERCONTENT'}, {'role':'assistant','content':'ASSISTANTCONTENT'}], tokenize=False)
    pre, rest = rendered.split('USERCONTENT'); mid, end = rest.split('ASSISTANTCONTENT')
    return tuple(tok.encode(s, add_special_tokens=False) for s in (pre, mid, end))


def wrap_row(ids, keep, parts, eos, rng):
    # Dolma rows are packed: never turn the end of one document into the answer to another.
    seq, mask = [], []
    def segment(tokens, labels):
        seq.extend(tokens); mask.extend(labels)
    start = 0
    for stop in [*np.flatnonzero(ids == eos), len(ids)]:
        if stop-start >= 2:
            cut = rng.integers(start+1, stop)
            for header, a, b in zip(parts, (start, cut, stop), (cut, stop, stop), strict=True):
                segment(header, [False]*len(header)); segment(ids[a:b], keep[a:b])
        start = stop+1
    return np.asarray(seq, dtype=ids.dtype), np.asarray(mask, dtype=bool)


@torch.inference_mode()
def chat_check(out, log, get, timing, smoke):
    tok = tokenizer()
    fmt = lambda q: tok.apply_chat_template([{'role':'user', 'content':q}], tokenize=False, add_generation_prompt=True)
    qs = QUESTIONS[:2] if smoke else QUESTIONS
    base = get('base')
    contexts = [tok(fmt(q), add_special_tokens=False, return_tensors='pt').input_ids.to(base.device) for q in qs]
    if smoke: contexts = [x % base.config.vocab_size for x in contexts]
    def logprobs(model):
        return torch.stack([model(x, use_cache=False).logits[0,-1].float().log_softmax(-1) for x in contexts])
    ref = logprobs(base); prob = ref.exp(); rows = []; demos = {}
    def measure(label, model):
        vals = (prob * (ref-logprobs(model))).sum(-1).tolist()
        rows.extend(zip([label]*len(qs), qs, vals, strict=True))
        if not smoke:
            demos[label] = generate_all(model, tok, [fmt(q) for q in PROMPTS])
    measure('Stage-1 base', base); chat = get('chat'); measure('Instruct', chat)
    for step, count, *_ in timing: measure(f'Mixed full ({int(count):,})', get(f's{int(step)}'))
    if not smoke:
        for label, step in CKPTS[:2]:
            adapter = PeftModel.from_pretrained(chat, str(PLAIN_LORA/step)).eval()
            measure('Plain '+label, adapter); chat = adapter.unload()
    with (out/'chat-kl.tsv').open('w') as f:
        csv.writer(f, delimiter='\t', lineterminator='\n').writerows([('model','question','kl_base_model'), *rows])
    (out/'chat-demo.json').write_text(json.dumps({'prompts':PROMPTS, 'outputs':demos}, indent=2))
    means = {label:np.mean([v for m, _, v in rows if m==label]) for label, _, _ in rows}
    assert abs(means['Stage-1 base']) < 1e-6 and means['Instruct'] > 0
    log('\n## Real questions: first answer token\n\n| Model | KL gap closed | KL (nats) |\n|:--|--:|--:|\n' + '\n'.join(
        f'| {m} | {1-v/means["Instruct"]:.1%} | {v:.4f} |' for m,v in means.items()))


def main(lr, shrink, max_targets, smoke, schedule, data, target, spike_scale, mixed=False, l2_ratio=0., bundle=False, project_only=False, sam=False, fixed_40m=False):
    if fixed_40m: assert max_targets == 40_000_000 and l2_ratio == 0.04
    long_run = max_targets == 40_000_000
    if long_run: assert bundle and mixed and data and not (shrink or sam or spike_scale or project_only)
    if sam: assert mixed and not (shrink or spike_scale or l2_ratio or project_only or bundle)
    assert not (project_only and bundle)
    if project_only: assert l2_ratio == 0.2
    if bundle: assert l2_ratio in ((0.04, 0.4) if long_run else (0.2,))
    if l2_ratio: assert l2_ratio > 0 and mixed and not shrink and not spike_scale
    if smoke: rc.setup_smoke(); globals()['WARMUP'] = 2
    else:
        if data: rc.CFG['data'] = Path(data)
        if long_run:
            from hashlib import sha256
            manifest=json.loads((Path(data)/'manifest.json').read_text()); rc.CFG['targets']=manifest['targets']
            for filename,expected in manifest['sha256'].items(): assert sha256((Path(data)/filename).read_bytes()).hexdigest()==expected, filename
        rc.CFG['load_base'] = lambda: load(BASE, STAGES[target])  # the reference every gap is measured to
    cfg = rc.CFG; cfg['ckpts'] = tuple(c for c in cfg['ckpts'] if c <= max_targets) if not smoke else cfg['ckpts']
    name = f'run-full-lr{lr:g}' + ('-const' if schedule == 'constant' else '') + (f'-shrink{shrink:g}' if shrink else '') + (f'-{Path(data).name.split("-")[-1]}' if data else '') + ('' if target == 'main' else f'-to-{target}') + (f'-spike{spike_scale:g}' if spike_scale else '') + f'-{max_targets//10**6}M-shuf'
    if mixed:
        assert target == 'stage1' and schedule == 'constant' and not (shrink or spike_scale) and (not data or long_run)
        cfg['ckpts'] = (4094, 16376) if smoke else tuple(range(4_000_000,max_targets+1,4_000_000)) if long_run else (1_000_000, 4_000_000)
        assert smoke or max_targets == cfg['ckpts'][-1]
        name += '-mixed-chat'
        if sam: name += '-relative-sam'
        if l2_ratio:
            name += f'-l2ratio{l2_ratio:g}' + ('-project-hoyer' if bundle else '-project-only' if project_only else '')
            if smoke: cfg['ckpts'] = (24564 if long_run else 16376, 32752)
    if fixed_40m: name += '-fixed40m'
    out = Path('outputs/olmo/smoke' if smoke else 'outputs/olmo') / name; out.mkdir(parents=True, exist_ok=True)
    ckdir = Path(os.environ.get('CKPT_ROOT', out.parent / 'ckpt')) / name; torch.manual_seed(717)  # Modal: local disk, not the Volume
    def log(s):
        with (out/'run.md').open('a') as f: print(s, file=f)
        print(s, flush=True)
    # Weight decay set by the shrink it would cause alone: prod(1 - lr_t wd) = 1 - shrink. Base is ~3.9% smaller than Instruct.
    x = np.load(cfg['data']/'targets.npy', mmap_mode='r'); steps = math.ceil(cfg['ckpts'][-1] / (cfg['targets']/len(x)) / rc.ROWS_PER_STEP)
    sum_lr = sum(lr_at(t, lr, max(steps, WARMUP+1), schedule) for t in range(1, steps+1)); wd = math.log(1/(1-shrink)) / sum_lr
    question = (QUESTION_STAGE1 if target == 'stage1' else __doc__.split(chr(10)+chr(10))[1])
    if mixed:
        question = ('Does template exposure move the first answer-token distribution toward stage 1 on real questions? '
                    'SHOULD: mixed > saved plain LoRA on 24 held-out No Robots questions, and less assistant-like text on the five greedy demos '
                    '(fable: 70%). SHOULD: WikiText KL gap closed 52–55% and relative trunk distance near 1.00; '
                    'compare to the matched plain full-weight run. A gain only on split documents would not count.')
    if l2_ratio:
        question += (f' Coupled L2: after warmup fix one lambda per block matrix type to give ||lambda W||/||grad NLL||={l2_ratio:g}. '
                     'Exclude head, embeddings and norm gains. SHOULD: held-out Dolma NLL stays at or below mixed-only. '
                     'Compare direction distance and KL, not shrinkage alone; fable predicts 25% probability of >1 point improvement on either.')
    if bundle:
        question += (' Project the Adam step perpendicular to W on six normalized types; SHOULD: norm/W0 near 1. '
                     'Row Hoyer gradient ratio 0.1 only where median Instruct H exceeds stage 1 (uses Base for selection). '
                     'If held-out Dolma NLL exceeds the matched plain monitor by 0.02, halve both coefficients once. '
                     'Fable predicts 65% assistant gone, 15% WikiText KL >plain+2 points, 15% direction distance <0.99, 40% NLL >plain+0.02.')
    if sam: question += (' Relative-radius SAM: one rotating ascent row, full four-row descent, no other penalties. '
                          'Calibrate rho once on a training fragment for 0.05–0.1 nats rise. On 32 fixed distinct held-out Dolma web chunks spread over source files, '
                          'SHOULD: Instruct sharper than stage 1, adapted moves toward stage 1. Compare realised and first-order loss rises. '
                          'Fable: 70% lower sharpness and Fisher than plain, 20% WikiText >plain+2 points, 35% assistant gone at 4M.')
    if long_run:
        question = ('Does longer training with projected coupled L2 move weight directions and outputs toward stage 1? '
                    f'Full FT; alternate source rows plain/wrapped, r={l2_ratio:g} coupled L2, six projected types; Hoyer r=0.1 only where Instruct exceeds stage 1 (uses reference weights). '
                    'No SAM, decay or mid-run ratio change. New sample: 128 size-weighted shards drawn without replacement with seed 718, excluding all 64 original shards; '
                    'same tokenizer, document hash split and row width. Shuffle once, never replay. Eval windows unchanged. The original r=0.2 run used different training rows. '
                    'SHOULD at each 4M: held-out Dolma NLL <2.75 and WikiText test KL gap closed >45%; otherwise save scores and stop. '
                    + ('Fable: 65% mean direction progress 0.5–0.8% at 4M, 65% NLL within 0.02 of plain at 4M, 35% stop before 40M, 45% mean direction progress >5% if 40M reached.' if l2_ratio == 0.4 else
                       'Matched comparison vs r=0.4 on exactly the same rows/order. Prediction: less gate shrinkage and lower Dolma NLL by 12M than r=0.4. '
                       'After the 4M baseline, stop if both 16-chunk and 32-distinct-chunk Dolma losses are >=0.01 nats above their own best checkpoint for two consecutive checkpoints. No mid-run change of L2.'))
    if fixed_40m:
        question = ('Fixed 40M trajectory, matched to the prior r=0.04 run. Check every 4M; old web-loss and WikiText stops are diagnostics only. '
                    'If there is a later recovery regime, stage-1 mixture KL or chat KL should improve again after the 8M–16M decline. '
                    'Compare each checkpoint against the earlier best, not just the trough; persist best mixture-KL and last weights.')
    if project_only: question += ' Project the same six Adam updates as the bundle, with Hoyer disabled; compare matched checkpoints.'
    log(f'\n# OLMo 3 7B Instruct -> {target} base, full fine-tuning on {cfg["data"].name}\n\n{question}\n\n'
        f'argv: `{shlex.join(sys.argv)}`\n\n' + rc.config_table({
            'trained': 'every weight: blocks, lm_head, embeddings, norm gains', 'precision': 'bf16 weights, grads and Adam moments; Kahan-compensated weight updates (bf16 buffer)',
            'optimizer': f'AdamW peak lr {lr:g}, betas {BETAS}, grad clip 1.0',
            'weight decay': f'{wd:.4g} decoupled, on block matrices and lm_head (not embeddings or norm gains); alone it would shrink them by {shrink:.1%} over the run (sum of lr {sum_lr:.4g})',
            'spike penalty': (f'lambda x sum over block matrices of log(sigma_1^2 / ||W||_F^2), in the loss; lambda fixed at step 1 so its gradient is {spike_scale:g} x the NLL gradient' if spike_scale else 'none'),
            'schedule': f'{WARMUP}-step linear warmup, then ' + ('constant' if schedule == 'constant' else f'cosine to 0 at {cfg["ckpts"][-1]/1e6:g}M targets'),
            'reference ("Base" in every gap)': f'allenai/Olmo-3-1025-7B, {target} ({STAGES[target][:8]})', 'training data': f'`{cfg["data"]}/train.npy`', 'batch': f'{rc.ROWS_PER_STEP} x 2048-token rows per step', 'row order': 'shuffled (seed 717), as run-plain-shuf',
            'checkpoints (targets)': ', '.join(f'{c/1e6:g}M' for c in cfg['ckpts']), 'checkpoint dir': f'`{ckdir}` (not retrieved)', 'seed': 717}) + '\n\n'
        + rc.MONITOR_DOC
        + 'Weights: ΔW/W0 = ||W - W0|| / ||W0|| per group (W0 = Instruct); dist to Base = ||W - W_base|| / ||W0 - W_base|| (1 = Instruct, 0 = Base); step move = ||one step\'s ΔW|| / ||W||, on the monitor step.\n\n'
        + ('TODO validate (55%): KL gap closed and calibrated KL gap closed exceed run-plain-shuf at the same targets (56.0% KL at 1M, 55.0% at 4M).\n\n' if target == 'main' else
           'TODO validate (60%): L2 runs close more of the gap to stage 1 than the shrink-0 run at the same targets.\n\n')
        + 
        'SHOULD [training objective]: held-out Dolma NLL falls below Instruct\'s and stays down. ELSE the LR is too high for full fine-tuning.\n\n'
        + ('SHOULD [decoupled decay]: with shrink > 0, norm/W0 of trunk and lm_head falls below the shrink-0 run. ELSE the decay is not applied.\n\n' if shrink else '')
        + 'SHOULD [Kahan-compensated bf16]: step move (of the stored bf16 weights) falls with lr but stays > 0 up to the last row. ELSE updates are lost to rounding.')
    if long_run:
        assert not (out/'curve.tsv').exists(), 'refusing to mix two long-run curves'
        train(out, ckdir, log, lr, wd, schedule, spike_scale, mixed, l2_ratio, bundle, project_only, sam, long_run=True, fixed_40m=fixed_40m)
        return
    if not (out/'timing.tsv').exists(): train(out, ckdir, log, lr, wd, schedule, spike_scale, mixed, l2_ratio, bundle, project_only, sam)
    score(out, ckdir, log, mixed, smoke)
    shutil.rmtree(ckdir)  # 14.6 GB each; scores, monitor and demo are the record


def train(out, ckdir, log, peak, wd, schedule, spike_scale, mixed=False, l2_ratio=0., bundle=False, project_only=False, sam=False, long_run=False, fixed_40m=False):
    cfg = rc.CFG; dev = cfg['device']; data = cfg['data']
    x, mask = (np.load(data/p, mmap_mode='r') for p in ('train.npy', 'targets.npy')); assert mask.sum() == cfg['targets']
    model = cfg['load_chat']().to(dev, torch.bfloat16); named = [(n, p) for n, p in model.named_parameters()]
    for _, p in named: p.requires_grad_(True)
    w0 = {n: p.detach().to('cpu', copy=True) for n, p in named}
    state = {n: (torch.zeros_like(p), torch.zeros_like(p), torch.zeros_like(p)) for n, p in named}  # m, v, Kahan compensation
    log(f'Trainable parameters: {sum(p.numel() for _, p in named):,}; by group: '
        + ', '.join(f'{k} {sum(p.numel() for n, p in named if group(n) == k):,}' for k in GROUPS) + '.')
    if fixed_40m:
        if dev=='cpu': mixed_docs=[dict(d,source=s) for d,s in zip(json.loads((data/'held.json').read_text()),WEIGHTS)]
        else:
            mixed_docs=json.loads((data.parent/'stage1-eval-1000.json').read_text()); assert len(mixed_docs)==1000
        best_mix_kl=float('inf'); baseline_mix_kl=None
    probe = rc.probe_set(dev)
    base = cfg['load_base']().to(dev).eval()
    for p in base.parameters(): p.requires_grad_(False)
    mb = rc.monitor(base, probe, reference=True); wb = {n: p.detach().to('cpu', torch.bfloat16, copy=True) for n, p in base.named_parameters()}
    @torch.no_grad()
    def top_v(W):  # top right-singular vector by 30 power iterations
        v = torch.randn(W.shape[1], device=W.device); v /= v.norm()
        for _ in range(30): v = W.float().T @ (W.float() @ v); v /= v.norm()
        return v
    active, hcoeff, halved = set(), {}, False
    if bundle or project_only:
        hc, hb = hoyer_table(named), hoyer_table(base.named_parameters()); active = {k for k in hc if bundle and hc[k] > hb[k]}
        log('\n## Group sparsity: median normalized row Hoyer by matrix type\n\n| type | Instruct | stage 1 | use penalty |\n|:--|--:|--:|:--|\n' + '\n'.join(
            f'| {k} | {hc[k]:.6f} | {hb[k]:.6f} | {k in active} |' for k in hc))
        cmp = np.loadtxt(out.parent/'run-full-lr1e-05-const-to-stage1-4M-shuf'/'monitor.tsv') if dev!='cpu' else np.array([[0,0,0,0,0,0,10.]])
    if sam or long_run:
        first = np.random.default_rng(717).permutation(len(x))[0]; eos = tokenizer().eos_token_id
        cal = x[first,:(9 if dev=='cpu' else 257)]; ends = np.flatnonzero(cal==eos); cal = cal[:ends[0]+1] if len(ends) and ends[0]>0 else cal
        held = json.loads((data/'held.json').read_text()); by_file = collections.defaultdict(list)
        for d in held: by_file[d['id'].split(':')[0]].append(d)
        chosen, seen = [], set()
        for i in range(max(map(len,by_file.values()))):
            for ds in by_file.values():
                if i<len(ds) and tuple(ds[i]['ids']) not in seen:
                    chosen.append(ds[i]); seen.add(tuple(ds[i]['ids']))
        chosen = chosen[:4 if dev=='cpu' else 32]; sam_docs = [torch.tensor(d['ids'],device=dev)[None] for d in chosen]
        (out/'sharpness-docs.json').write_text(json.dumps([d['id'] for d in chosen],indent=2))
        log(f'Sharpness: {len(chosen)} distinct chunks, round-robin over files, {len(set(d["id"].split(":")[0] for d in chosen))} files represented. Monitor unchanged.')
        comparisons = {}
        def record(label, r):
            log(f'\nRelative sharpness {label}: rho {r[0]:.6g}, clean NLL {r[1]:.5f}, rise {r[2]:.5f}, grad dot stored perturbation {r[3]:.5f}, ideal {r[4]:.5f}.')
            comparisons[label] = r
            with (out/'sharpness.tsv').open('a') as f: print(label, *r, sep='\t', file=f)
        if long_run: rho = 0.001/512  # exact radius from the completed relative-SAM comparison
        else:
            calibrated = sharpness(model,spike_matrices(named),[torch.tensor(cal.copy(),device=dev)[None].long()]); rho = calibrated[0]; record('calibration-train',calibrated)
        record('Instruct',sharpness(model,spike_matrices(named),sam_docs,rho))
        bm = spike_matrices(base.named_parameters()); base.to(torch.bfloat16)
        for _,p in bm: p.requires_grad_(True)
        record('stage1',sharpness(base,bm,sam_docs,rho)); del bm,p
    bnamed = list(base.named_parameters()); sb = spike_table(bnamed, {n: top_v(p) for n, p in spike_matrices(bnamed)}); del base, bnamed
    if dev == 'cuda': torch.cuda.empty_cache()
    if sam and dev!='cpu':
        released = load(BASE, STAGES['main']).to(dev).eval().requires_grad_(False); rm = spike_matrices(released.named_parameters())
        for _,p in rm: p.requires_grad_(True)
        record('released-base',sharpness(released,rm,sam_docs,rho)); del released,rm,p
        plain = PeftModel.from_pretrained(cfg['load_chat']().to(dev),str(PLAIN_LORA/CKPTS[1][1])).merge_and_unload().eval()
        plain.requires_grad_(False); pm = spike_matrices(plain.named_parameters())
        for _,p in pm: p.requires_grad_(True)
        record('plain-LoRA-4M-merged',sharpness(plain,pm,sam_docs,rho)); del plain,pm,p
        log('\n## Same-radius sharpness on held-out web text\n\n| model | loss rise | first-order (stored perturbation) |\n|:--|--:|--:|\n'+'\n'.join(
            f'| {key} | {comparisons[key][2]:.5f} | {comparisons[key][3]:.5f} |' for key in ('Instruct','stage1','released-base','plain-LoRA-4M-merged')))
    m0 = rc.monitor(model, probe); kl0, kl0_t = m0['kl'], m0['kl_t']
    vs = {n: top_v(p.detach()) for n, p in spike_matrices(named)}; s0 = spike_table(named, vs)
    log('\nSpikiness at step 0 (median over layers; both scale-free): sigma_1^2/||W||_F^2 and row kurtosis.\n\n'
        '| matrix | Instruct sigma_1^2/F^2 | Base sigma_1^2/F^2 | Instruct row kurtosis | Base row kurtosis |\n|:--|--:|--:|--:|--:|\n'
        + '\n'.join(f'| {k} | {s0[k][0]:.4f} | {sb[k][0]:.4f} | {s0[k][1]:.3f} | {sb[k][1]:.3f} |' for k in SPIKE_KINDS)
        + '\n\nSHOULD [premise of the spike penalty]: Instruct > Base in sigma_1^2/||W||_F^2 for most matrix types. ELSE pushing it down has no reason to move toward Base.')
    log(f'\nMonitor at 0: Instruct KL to Base {kl0:.4f} at T=1, {kl0_t:.4f} at its T*={m0["t"]}; Fisher trace Instruct {m0["fisher"]:.4g}, '
        f'Base {mb["fisher"]:.4g}; held-out Dolma NLL Instruct {m0["nll"]:.4f}, Base {mb["nll"]:.4f}.')
    if dev == 'cuda': model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train(); trunk, head = model.model, model.lm_head
    def token_loss(h, y): return F.cross_entropy(head(h).float(), y, ignore_index=-100, reduction='sum')
    steps = math.ceil(cfg['ckpts'][-1] / (cfg['targets']/len(x)) / rc.ROWS_PER_STEP)  # cosine ends here
    order = np.random.default_rng(717).permutation(len(x))
    counted, start, pending, win, wrows = 0, time.monotonic(), list(cfg['ckpts']), rc.Window(), []
    log(f'\n\n## train -> about {steps} steps\n\n'
        '| targets (M) | KL gap closed↑ | calibrated KL gap closed↑ | T* | Dolma NLL↓ | train NLL↓ | lr | grad norm mean | grad norm max | clipped | '
        'Fisher trace | step move trunk | ΔW/W0 trunk | dist to Base trunk↓ | dist to Base lm_head↓ | sigma_1^2/F^2 down_proj | penalty/NLL gradient | targets/s | peak GiB |\n'
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    notes, pen_ratio = [], float('nan')
    mixed_targets = 0
    best_losses = np.full(2, np.inf); n_worse = 0
    matrices = spike_matrices(named); coeff = {}
    if mixed:
        tok = tokenizer(); parts = template_parts(tok); split_rng = np.random.default_rng(718)
        if dev == 'cpu': parts = [[i % model.config.vocab_size for i in s] for s in parts]
    for step, row in enumerate(range(0, len(x), rc.ROWS_PER_STEP), 1):
        rows = order[row:min(row+rc.ROWS_PER_STEP, len(x))]; batch = list(zip(x[rows], mask[rows], strict=True))
        if mixed:
            for j in range(1, len(batch), 2):
                batch[j] = wrap_row(*batch[j], parts, tok.eos_token_id, split_rng)
                mixed_targets += int(batch[j][1].sum())
        n = sum(int(keep[1:].sum()) for _, keep in batch); step_nll = 0.
        def row_loss(item):
            ids,keep = item; a = torch.tensor(ids.copy(), dtype=torch.long, device=dev); y = a.masked_fill(~torch.tensor(keep.copy(), device=dev), -100)[1:]
            h = trunk(input_ids=a[None], use_cache=False).last_hidden_state[0,:-1]
            return sum(checkpoint(token_loss, h[i:i+256], y[i:i+256], use_reentrant=False) for i in range(0, len(y), 256))
        diag = step==1 or step % cfg['mon_every']==0 or counted+n>=pending[0]
        if sam:
            idx = (step-1)%len(batch); size = int(batch[idx][1][1:].sum()); original = row_loss(batch[idx])/size
            original.backward(); clean = original.item(); del original
        with perturbed(model,matrices,rho,diag) if sam else nullcontext() as dots:
            if sam: model.zero_grad(set_to_none=True)
            for j,item in enumerate(batch):
                loss = row_loss(item); (loss/n).backward(); step_nll += loss.item()
                if sam and diag and j==idx: rise = loss.item()/size-clean
        if sam and diag: record(f'ascent-row-step-{step}',(rho,clean,rise,*dots))
        if spike_scale:  # penalty gradient added straight into .grad, one matrix at a time
            nll_n = torch.nn.utils.get_total_norm([p.grad for _, p in named]).item(); pen_sq = 0.
            if step == 1: grads = {}
            for name, p in spike_matrices(named):
                val, vs[name] = spike(p, vs[name]); g, = torch.autograd.grad(val, p)
                pen_sq += g.float().square().sum().item()
                if step == 1: grads[name] = g
                else: p.grad.add_(lam * g)
            if step == 1:
                lam = spike_scale * nll_n / math.sqrt(pen_sq)
                for name, p in spike_matrices(named): p.grad.add_(lam * grads.pop(name))
                notes = [f'<!-- spike penalty fixed at step 1: lambda = {lam:.4g} ({spike_scale:g} x matched; ||grad NLL|| {nll_n:.4g}, ||grad penalty/lambda|| {math.sqrt(pen_sq):.4g}) -->']
            pen_ratio = lam * math.sqrt(pen_sq) / nll_n
        at_check = counted+n >= pending[0]
        if l2_ratio and step > WARMUP:
            readings = coupled_l2(matrices, l2_ratio, coeff, at_check or step % cfg['mon_every'] == 0, active, hcoeff)
            if step == WARMUP+1: log(f'\nCoupled L2 coefficients fixed before clipping, step {step}: {coeff}; Hoyer: {hcoeff}. l2-gradient.tsv columns: step, targets, type, L2 coefficient, L2/NLL, Hoyer/NLL, combined/NLL.\n')
            if readings:
                with (out/'l2-gradient.tsv').open('a') as f:
                    for kind, r in readings.items(): print(step, counted+n, kind, coeff[kind], *r, sep='\t', file=f)
        norm = torch.nn.utils.clip_grad_norm_([p for _, p in named], 1.0, error_if_nonfinite=True); win.add(step_nll, n, norm.item())
        lr = lr_at(step, peak, max(steps, WARMUP+1), schedule); mon = step % cfg['mon_every'] == 0 or step == steps or (mixed and counted+n >= pending[0])
        moved = adamw_kahan(named, state, lr, step, wd, measure=mon, project=bundle or project_only); counted += n
        if mon:
            m = rc.monitor(model, probe); ws = weight_stats(named, w0, wb); tn, gm, gx, clip = win.row(); st = spike_table(named, vs)
            if not long_run and (bundle or project_only) and coeff and not halved and m['nll'] > np.interp(counted, cmp[:,1], cmp[:,6])+0.02:
                for cs in (coeff, hcoeff):
                    for k in cs: cs[k] *= 0.5
                halved = True; log(f'\nNLL exceeds plain by >0.02 at {counted}; halving both penalty coefficients once.\n')
            mem = torch.cuda.max_memory_allocated()/2**30 if dev == 'cuda' else 0
            mv = {k: math.sqrt(moved[k] / (ws[k][1]**2 * ws[k][2])) for k in ws}  # ||ΔW_step|| / ||W||
            log(f'| {counted/1e6:.2f} | {1-m["kl"]/kl0:.1%} | {1-m["kl_t"]/kl0_t:.1%} | {m["t"]} | {m["nll"]:.4f} | {tn:.4f} | {lr:.2g} | {gm:.3f} | {gx:.3f} | {clip:.0%} | '
                f'{m["fisher"]:.4g} | {mv["trunk"]:.2e} | {ws["trunk"][0]:.4f} | {ws["trunk"][3]:.4f} | {ws["lm_head"][3]:.4f} | {st["down_proj"][0]:.4f} | {pen_ratio:.3f} | {counted/(time.monotonic()-start):.0f} | {mem:.1f} |')
            wrows.append((counted, lr, *[v for k in GROUPS for v in (mv[k], ws[k][0], ws[k][1], ws[k][3])]))
            with (out/'monitor.tsv').open('a') as f: print(step, counted, m['kl'], m['fisher'], float('nan'), float('nan'), m['nll'], m['kl_t'], m['t'], tn, gm, gx, clip, lr, sep='\t', file=f)
        if pending and counted >= pending[0]:
            if dev == 'cuda': torch.cuda.synchronize()
            sec = time.monotonic()-start; budget = pending.pop(0)
            if not long_run: model.save_pretrained(ckdir/f'step-{step}')
            if sam or long_run: record(f'checkpoint-{counted}',sharpness(model,matrices,sam_docs,rho))
            if l2_ratio or sam:
                distances = matrix_distances(matrices, w0, wb)
                with (out/'matrix-distances.tsv').open('a') as f:
                    for kind, vals in distances.items(): print(step, counted, kind, *vals, sep='\t', file=f)
                log(f'\nMatrix type at {counted:,} targets: norm/W0, relative Frobenius distance, relative direction distance\n\n' + rc.config_table(distances))
                if pending or long_run:
                    early = out/f'chat-at-{counted}'; early.mkdir(exist_ok=True)
                    refs = {'base':cfg['load_base']().to(dev).eval(), 'chat':cfg['load_chat']().to(dev).eval(), f's{step}':model.eval()}
                    chat_check(early, log, refs.__getitem__, [(step, counted)], dev=='cpu')
                    if dev != 'cpu' or long_run:
                        wiki = json.loads((cfg['data']/'wikitext.json').read_text())['test']
                        measures = [rc.measure(refs[key], refs['base'], wiki, dev) for key in ('chat',f's{step}')]
                        (kc,ac,_),(km,am,_) = measures
                        log(f'\nCheckpoint {counted:,}: WikiText test KL gap closed {1-km[0,0]/kc[0,0]:.2%}; hidden-state gap closed {1-am.sum()/ac.sum():.2%}.')
                        if dev != 'cpu':
                            answers = json.loads((early/'chat-demo.json').read_text())['outputs'][f'Mixed full ({counted:,})']
                            log('Checkpoint demo (name): '+repr(answers[0]))
                        if not long_run: log('FIRST CHECKPOINT SCORED')
                    if fixed_40m:
                        if baseline_mix_kl is None:
                            _,baseline_mix_kl=score_stage1(mixed_docs,refs['base'],refs['chat'],out/'mixed-instruct.tsv')
                        mix_nll,mix_kl=score_stage1(mixed_docs,refs['base'],model,early/'mixed.tsv')
                        if mix_kl < best_mix_kl:
                            best_mix_kl=mix_kl; model.save_pretrained(out/'best-mix-model'); (out/'best-targets.txt').write_text(str(counted))
                        if not pending: model.save_pretrained(out/'final-model')
                    del refs; model.train()
                    if long_run:
                        rows = list(csv.DictReader((early/'chat-kl.tsv').open(),delimiter='\t')); avg = lambda key: np.mean([float(r['kl_base_model']) for r in rows if r['model']==key])
                        kw = 1-km[0,0]/kc[0,0]; nll = m['nll']; direction = 1-np.mean([v[2] for v in distances.values()]); gate = distances['gate_proj'][0]
                        passed = nll<2.75 and kw>0.45
                        losses = np.array([nll, comparisons[f'checkpoint-{counted}'][1]])
                        n_worse = n_worse+1 if np.all(losses >= best_losses+0.01) else 0
                        best_losses = np.minimum(best_losses, losses)
                        trend_stop = l2_ratio == 0.04 and n_worse >= 2
                        status = 'stop-rule' if not passed else 'stop-loss-trend' if trend_stop else 'continue' if pending else 'finished'
                        historical_status = status
                        if fixed_40m: status = 'continue' if pending else 'finished'
                        row = dict(budget=budget, targets=counted, step=step, direction_progress=direction, gate_norm_W0=gate, wiki_kl_gap=kw, wiki_hidden_gap=1-am.sum()/ac.sum(), chat_kl_gap=1-avg(f'Mixed full ({counted:,})')/avg('Instruct'), dolma_nll=nll, sharpness=comparisons[f'checkpoint-{counted}'][2], status=status)
                        if l2_ratio == 0.04: row.update(dolma_nll_32=losses[1], consecutive_worse=n_worse)
                        if fixed_40m: row.update(mix_nll=mix_nll,mix_kl=mix_kl,mix_kl_gap=1-mix_kl/baseline_mix_kl,old_rule=historical_status)
                        first_row = not (out/'curve.tsv').exists()
                        with (out/'curve.tsv').open('a') as f:
                            writer=csv.DictWriter(f,fieldnames=row.keys(),delimiter='\t',lineterminator='\n');
                            if first_row: writer.writeheader()
                            writer.writerow(row)
                        log(f'Checkpoint {budget:,}: {row}')
                        if status != 'continue': threshold_control(matrices,w0,wb,distances,out,log)
                        if dev!='cpu':
                            import modal
                            modal.Volume.from_name('recover-base').commit()
                        log(f'CHECKPOINT SAVED {budget:,} ({status})')
                        if not fixed_40m and (not passed or trend_stop): return
            with (out/'timing.tsv').open('a') as f: print(step, counted, f'{sec:.1f}', 1.0, sep='\t', file=f)
        if not pending: break
    assert counted >= cfg['ckpts'][-1]
    if mixed: log(f'\nWrapped document targets: {mixed_targets:,} / {counted:,} ({mixed_targets/counted:.2%}).')
    log('\n' + '\n'.join(notes))
    log(f'\nTrained {counted:,} targets in {time.monotonic()-start:.0f} s.\n\n### weights by group\n\n'
        '| targets (M) | lr | ' + ' | '.join(f'{k} step move | {k} ΔW/W0 | {k} norm/W0 | {k} dist to Base↓' for k in GROUPS) + ' |\n|---:|---:|' + '---:|' * 4 * len(GROUPS) + '\n'
        + '\n'.join(f'| {r[0]/1e6:.2f} | {r[1]:.2g} | ' + ' | '.join(f'{v:.3e}' if i % 4 == 0 else f'{v:.4f}' for i, v in enumerate(r[2:])) + ' |' for r in wrows)
        + '\n\nInstruct -> Base, for scale: ΔW/W0 ≈ 0.26 in block matrices, 0.47 lm_head, 0.03 embeddings and norm gains (outputs/olmo/geometry.tsv).')
    with (out/'weights.tsv').open('w') as f:
        csv.writer(f, delimiter='\t', lineterminator='\n').writerows([('targets', 'lr', *[f'{k}_{q}' for k in GROUPS for q in ('step_move', 'dW_W0', 'norm_W0', 'dist_base')]), *wrows])
    del model, state, w0, wb
    if dev == 'cuda': torch.cuda.empty_cache()


@torch.inference_mode()
def score(out, ckdir, log, mixed=False, smoke=False):
    cfg = rc.CFG; dev = cfg['device']
    base = cfg['load_base']().to(dev).eval(); chat = cfg['load_chat']().to(dev).eval()
    timing = [tuple(map(float, r)) for r in csv.reader((out/'timing.tsv').open(), delimiter='\t')]
    sets = {'dolma': json.loads((cfg['data']/'held.json').read_text()), **{f'wikitext_{k}': v for k, v in json.loads((cfg['data']/'wikitext.json').read_text()).items()}}
    cur = {}
    def get(name):
        if name in ('base', 'chat'): return {'base': base, 'chat': chat}[name]
        if name not in cur:
            cur.clear(); m = type(chat).from_pretrained(ckdir/f'step-{name[1:]}', dtype=torch.bfloat16, attn_implementation='sdpa').to(dev).eval()
            if dev == 'cuda': torch.cuda.empty_cache()
            cur[name] = m
        return cur[name]
    run = lambda name, split, temps=(1.,): rc.measure(get(name), base, sets[split], dev, temps)
    last = f's{int(timing[-1][0])}'
    demo_last = lambda: demo(get(last), f'Recovered ({out.name}, {timing[-1][1]/1e6:.0f}M targets)', log, rc.PAIR)
    rc.score_table([('base', 0), ('chat', 0), *[(f's{int(s)}', int(c)) for s, c, *_ in timing]], run, log, out, demo_last if cfg['demo'] and not mixed else None)
    if mixed: chat_check(out, log, get, timing, smoke)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(); cli.add_argument('--lr', type=float, default=1e-5); cli.add_argument('--shrink', type=float, default=0., help='weight decay sized to shrink weights by this fraction over the run if unopposed')
    cli.add_argument('--max-targets', type=int, default=4_000_000); cli.add_argument('--smoke', action='store_true')
    cli.add_argument('--schedule', choices=['cosine', 'constant'], default='cosine')
    cli.add_argument('--data', default=None, help='data dir, e.g. outputs/olmo/data-dolmino; default Dolma 3 (outputs/olmo/data)')
    cli.add_argument('--target', choices=list(STAGES), default='main', help='reference base: stage1 = end of Dolma 3 pre-training, main = released base')
    cli.add_argument('--spike-scale', type=float, default=0., help='spike penalty gradient / NLL gradient at step 1; 0 = off')
    cli.add_argument('--mixed-chat', action='store_true', help='wrap alternate Dolma rows in the Instruct template, loss on document content only')
    cli.add_argument('--l2-ratio', type=float, default=0., help='coupled L2 on block matrices; penalty/NLL gradient RMS per matrix type just after warmup')
    cli.add_argument('--project-hoyer', action='store_true', help='project six matrix updates and add premise-gated normalized row sparsity')
    cli.add_argument('--project-only', action='store_true', help='same six projections as --project-hoyer, but no group sparsity')
    cli.add_argument('--sam', action='store_true', help='relative-radius SAM on seven block matrices; quarter-batch ascent')
    cli.add_argument('--fixed-40m',action='store_true',help='observe old stop rules without stopping; score mixed-source KL and retain best and final weights')
    a = cli.parse_args(); main(a.lr, a.shrink, a.max_targets, a.smoke, a.schedule, a.data, a.target, a.spike_scale, a.mixed_chat, a.l2_ratio, a.project_hoyer, a.project_only, a.sam, a.fixed_40m)
