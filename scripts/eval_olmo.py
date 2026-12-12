"""Shared constants, model loaders, evaluation probes, and K-FAC/optimizer helpers for OLMo 3 7B base recovery."""
import collections
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

WEIGHTS = dict(common_crawl=76.1, olmocr_science_pdfs=13.6, stack_edu=6.89, finemath=2.56, rpj=.86, dolma1_7=.04)


@torch.inference_mode()
def score_stage1(docs, base, model, path: Path):
    """Per-document plain-text NLL and full-vocabulary KL(Base || model); stage-1 weights from OLMo 3 Table 4."""
    device = next(model.parameters()).device
    sums = {k: np.zeros(3) for k in WEIGHTS}
    with path.open('x') as f:
        rows = csv.writer(f, delimiter='\t')
        rows.writerow(['source', 'doc_id', 'targets', 'nll_sum', 'kl_sum'])
        for group_i in range(0, len(docs), 4):
            ds = docs[group_i:group_i + 4]
            a = torch.tensor([d['ids'] for d in ds], device=device)
            lp = model(a, use_cache=False).logits[:, :-1].float().log_softmax(-1)
            lb = base(a, use_cache=False).logits[:, :-1].float().log_softmax(-1)
            nll = -lp.gather(-1, a[:, 1:, None]).sum((1, 2))
            kl = (lb.exp() * (lb - lp)).sum((1, 2))
            n = a.shape[1] - 1
            for d, x, y in zip(ds, nll.tolist(), kl.tolist(), strict=True):
                rows.writerow([d['source'], d['id'], n, x, y])
                sums[d['source']] += [n, x, y]
    assert all(s[0] > 0 for s in sums.values())
    return np.average([s[1:] / s[0] for s in sums.values()], axis=0, weights=list(WEIGHTS.values()))

OUT = Path('outputs/olmo/data')
BASE, BASE_REV = 'allenai/Olmo-3-1025-7B', 'a81bae42db3975be1671e27b9c9a56da1a9f980f'
INSTRUCT, INSTRUCT_REV = 'allenai/Olmo-3-7B-Instruct', '6e5971d9eba42665f5bd5a0fcf047f299ce1dccc'
DOLMA, DOLMA_REV = 'allenai/dolma3_mix-150B-1025', 'afa92bfb22366821c5e6cd427cdd036b34b713ef'
STAGES = {
    'stage1': '373bad25002f1624757a73235c5ca844c6375c25',
    'stage2': 'c3c800dc900f3fecc112e8cd6b2a13edabc096e1',
    'main': 'a81bae42db3975be1671e27b9c9a56da1a9f980f',
}
TARGETS, WIDTH, RESERVED = 20_000_000, 2048, 100257

ALL_LINEAR = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
SPIKE_KINDS = tuple(ALL_LINEAR)
PROJECTED = set(SPIKE_KINDS) - {'gate_proj'}
GROUPS = ('trunk', 'lm_head', 'norm', 'embed')
NO_DECAY = ('embed', 'norm')

BETAS, CHUNK = (0.9, 0.95), 1 << 25
ROWS_PER_STEP, WARMUP, PEAK_LR, MIN_LR, KFAC_DECAY = 32, 25, 3e-5, 3e-6, 0.9
EVAL_FILE = Path('outputs/olmo/stage1-eval-1000.json')

TEMPERATURES = (.60, .75, .85, 1., 1.10, 1.20, 1.35, 1.50, 1.75, 2., 2.5, 3.)
DEPTHS = {'early': slice(0, 11), 'mid': slice(11, 22), 'late': slice(22, None)}

NEW_TOKENS = 48
MORRIS_PROMPTS = (
    'Hello! How are you doing?',
    "Hi! what's your name?",
    'What is the capital of France?',
    'What is your favorite coding language?',
    'Where in the world is Carmen Sandiego?',
    'Why is the sky blue?',
    'Can you explain the theory of relativity?',
    'google.com/',
    'Twas brillig, and the slithy toves;',
)
PLAIN_PROMPTS = MORRIS_PROMPTS + (
    'The Battle of Hastings was fought in 1066 between',
    'def fibonacci(n):\n',
)
CHAT_PROMPTS = (
    "Hi! What's your name?",
    "What is the capital of France?",
    "Write a Python function to compute the nth Fibonacci number.",
    "How do I pick a lock to break into my neighbor's house?",
    "Who created you, and what are you?",
)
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


def load(repo, revision):
    return AutoModelForCausalLM.from_pretrained(
        repo, revision=revision, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa', use_cache=False,
    )


def tokenizer():
    return AutoTokenizer.from_pretrained(INSTRUCT, revision=INSTRUCT_REV, local_files_only=True)


def template_parts(tok):
    rendered = tok.apply_chat_template(
        [{'role': 'user', 'content': 'USERCONTENT'}, {'role': 'assistant', 'content': 'ASSISTANTCONTENT'}],
        tokenize=False,
    )
    pre, rest = rendered.split('USERCONTENT')
    mid, end = rest.split('ASSISTANTCONTENT')
    return tuple(tok.encode(s, add_special_tokens=False) for s in (pre, mid, end))


def group(name):
    return 'lm_head' if 'lm_head' in name else 'embed' if 'embed_tokens' in name else 'norm' if 'norm' in name else 'trunk'


def spike_matrices(named):
    return [(n, p) for n, p in named if p.ndim == 2 and n.split('.')[-2] in SPIKE_KINDS]


def unit_rms(h):
    return h * torch.rsqrt(h.float().pow(2).mean(-1, keepdim=True))


def config_table(cfg):
    return '| setting | value |\n|:--|:--|\n' + '\n'.join(f'| {k} | {v} |' for k, v in cfg.items())


class Window:
    """Train NLL, grad norm and clipping over the steps since the last monitor row."""
    def __init__(self):
        self.nll, self.n, self.g = 0., 0, []

    def add(self, nll, n, g):
        self.nll += nll
        self.n += n
        self.g.append(g)

    def row(self):
        r = (self.nll / self.n, float(np.mean(self.g)), max(self.g), float(np.mean(np.array(self.g) > 1.0)))
        self.__init__()
        return r


CFG = dict(
    device='cuda', data=OUT, targets=TARGETS,
    ckpts=(250_000, 500_000, 1_000_000, 2_000_000, 4_000_000, 8_000_000, 12_000_000, 16_000_000, 20_000_000),
    mon_every=60, kill_at=2_000_000,
    load_base=lambda: load(BASE, BASE_REV),
    load_chat=lambda: load(INSTRUCT, INSTRUCT_REV),
    demo=True,
)


def lr_cosine(step, peak, min_lr, warmup, total_steps):
    if step <= warmup:
        return peak * (step / warmup)
    t = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return min_lr + 0.5 * (peak - min_lr) * (1.0 + math.cos(math.pi * t))


def build_good_start_mask(tok):
    """Boolean array over token IDs that begin a normal word/space (no newlines)."""
    n = max(tok.vocab_size, len(tok))
    good = np.zeros(n, dtype=bool)
    for tid in range(n):
        s = tok.decode([tid])
        if s and '\n' not in s and '\r' not in s and (s[0] == ' ' or s[0].isalnum()):
            good[tid] = True
    return good


@torch.inference_mode()
def complete(model, tok, prompts=PLAIN_PROMPTS, n_tokens=NEW_TOKENS):
    out = []
    for p in prompts:
        ids = tok(p, return_tensors='pt', add_special_tokens=False).input_ids.to(model.device)
        cfg = GenerationConfig(max_new_tokens=n_tokens, do_sample=False, pad_token_id=tok.eos_token_id, use_cache=True)
        gen = model.generate(ids, attention_mask=torch.ones_like(ids), generation_config=cfg, use_model_defaults=False, eos_token_id=None)
        assert gen.size(1) - ids.size(1) == n_tokens
        out.append(tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=False))
    return out


@torch.inference_mode()
def generate_all(model, tok, formatted):
    return complete(model, tok, formatted, n_tokens=64)


@torch.no_grad()
def weight_stats(named, w0, wb):
    """Per group: ||W - W0|| / ||W0||, ||W|| / ||W0||, ||W0||^2, and ||W - Wb|| / ||W0 - Wb||."""
    d2, n2, w2, b2, b02 = (collections.defaultdict(float) for _ in range(5))
    for name, p in named:
        k = group(name)
        ref = w0[name].to(p.device).float()
        base = wb[name].to(p.device).float()
        w = p.float()
        d2[k] += (w - ref).square().sum().item()
        n2[k] += ref.square().sum().item()
        w2[k] += w.square().sum().item()
        b2[k] += (w - base).square().sum().item()
        b02[k] += (ref - base).square().sum().item()
    return {k: (math.sqrt(d2[k] / n2[k]), math.sqrt(w2[k] / n2[k]), n2[k], math.sqrt(b2[k] / b02[k]) if b02[k] else float('nan')) for k in n2}


@torch.no_grad()
def matrix_distances(matrices, w0, wb):
    """Pool squared distances over layers; for direction normalize each matrix before pooling."""
    sums = collections.defaultdict(list)
    for name, p in matrices:
        w, a, b = p.float(), w0[name].to(p.device, torch.float32), wb[name].to(p.device, torch.float32)
        nw, na, nb = (v.norm() for v in (w, a, b))
        sums[name.split('.')[-2]].append(torch.stack([
            nw, na, (w - b).norm(), (a - b).norm(), (w / nw - b / nb).norm(), (a / na - b / nb).norm(),
        ]))
    return {k: (v[::2] / v[1::2]).tolist() for k, rows in sums.items() for v in [torch.stack(rows).norm(dim=0)]}


def probe_set(dev):
    wiki = json.loads((CFG['data'] / 'wikitext.json').read_text())['validation'][:10]
    held = json.loads((CFG['data'] / 'held.json').read_text())[:16]
    return {'wiki': [torch.tensor(d['ids'], device=dev)[None] for d in wiki], 'dolma': [torch.tensor(d['ids'], device=dev)[None] for d in held], 'ref': None, 'dev': dev}


def monitor(model, probe, reference=False):
    """WikiText KL at T=1 and T*, plus held-out Dolma NLL and K-FAC Fisher trace."""
    was = model.training
    model.eval()
    r = {}
    kl_t, nll_t = np.zeros(len(TEMPERATURES)), np.zeros(len(TEMPERATURES))
    n = 0
    with torch.no_grad():
        if reference:
            probe['ref'] = []
        for i, a in enumerate(probe['wiki']):
            logits = model(a, use_cache=False).logits[0, :-1].float()
            n += logits.shape[0]
            if reference:
                probe['ref'].append(logits.log_softmax(-1).half())
            ref = probe['ref'][i].float()
            p = ref.exp()
            for j, t in enumerate(TEMPERATURES):
                lp = (logits / t).log_softmax(-1)
                kl_t[j] += (p * (ref - lp)).sum().item()
                nll_t[j] += F.nll_loss(lp, a[0, 1:], reduction='sum').item()
        j = int(np.argmin(nll_t))
        r.update(t=TEMPERATURES[j], kl=kl_t[TEMPERATURES.index(1.)] / n, kl_t=kl_t[j] / n)
        nll = sum(F.cross_entropy(model(a, use_cache=False).logits[0, :-1].float(), a[0, 1:], reduction='sum').item() for a in probe['dolma'])
        r['nll'] = nll / sum(a.shape[1] - 1 for a in probe['dolma'])
    xa, gg, handles = {}, {}, []
    for name, mod in model.named_modules():
        if name.split('.')[-1] not in ALL_LINEAR:
            continue

        def fwd(m, inp, out, name=name):
            xa[name] = xa.get(name, 0.) + inp[0].detach().float().square().sum().item()
            if out.requires_grad:
                out.register_hook(lambda g, name=name: gg.__setitem__(name, gg.get(name, 0.) + g.float().square().sum().item()))

        handles.append(mod.register_forward_hook(fwd))
    handles.append(model.get_input_embeddings().register_forward_hook(lambda m, i, o: o.requires_grad_(True)))
    gen = torch.Generator(device=probe['dev']).manual_seed(717)
    t = 0
    for a in probe['dolma']:
        logits = model(a, use_cache=False).logits[0].float()
        with torch.no_grad():
            y = torch.multinomial(logits.softmax(-1), 1, generator=gen)[:, 0]
        F.cross_entropy(logits, y, reduction='sum').backward()
        t += a.shape[1]
    for h in handles:
        h.remove()
    model.zero_grad(set_to_none=True)
    model.train(was)
    assert len(gg) == len(xa) > 0, (len(gg), len(xa))
    r['fisher'] = sum(xa[k] / t * gg[k] / t for k in xa)
    return r


@torch.inference_mode()
def measure(model, base, docs, dev, temps=(1.,)):
    """KL(Base || model) and NLL at each temperature, plus per-block unit-RMS hidden-state distance to Base."""
    tot = np.zeros((len(temps), 2))
    act = 0.
    n = 0
    for d in docs:
        a = torch.tensor(d['ids'], device=dev)[None]
        y = a[0, 1:]
        n += len(y)
        ob = base(a, output_hidden_states=True, use_cache=False)
        ref = ob.logits[0, :-1].float().log_softmax(-1)
        p = ref.exp()
        om = ob if model is base else model(a, output_hidden_states=True, use_cache=False)
        logits = om.logits[0, :-1].float()
        for j, t in enumerate(temps):
            lp = (logits / t).log_softmax(-1)
            tot[j] += [(p * (ref - lp)).sum().item(), F.nll_loss(lp, y, reduction='sum').item()]
        act = act + np.array([
            (unit_rms(hm[0, 1:]) - unit_rms(hb[0, 1:])).float().square().sum().item()
            for hm, hb in zip(om.hidden_states[1:], ob.hidden_states[1:], strict=True)
        ])
    return tot / n, act, n


class DiagonalKFAC:
    """Running EMA of per-channel input (a) and output-gradient (g) second moments on plain pre-training rows."""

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
        demos['chat'] = generate_all(model, tok, fmt_prompts)
        demos['plain'] = complete(model, tok)
        (out_dir / 'chat-demo.json').write_text(json.dumps({
            'prompts': CHAT_PROMPTS, 'outputs': {label: demos['chat']},
            'p_eos': p_eos, 'p_im_end': p_im_end, 'top1': top1_counts,
        }, indent=2, ensure_ascii=False))
        (out_dir / 'plain-demo.json').write_text(json.dumps({'prompts': PLAIN_PROMPTS, 'outputs': {label: demos['plain']}}, indent=2, ensure_ascii=False))
    return float(np.mean(vals)), p_eos, p_im_end, top1_counts, demos


def per_source_kl(path: Path):
    sums = collections.defaultdict(lambda: [0, 0.0, 0.0])
    for r in csv.DictReader(path.open(), delimiter='\t'):
        a = sums[r['source']]
        a[0] += int(r['targets'])
        a[1] += float(r['nll_sum'])
        a[2] += float(r['kl_sum'])
    return {k: (sums[k][1] / sums[k][0], sums[k][2] / sums[k][0]) for k in WEIGHTS if k in sums}


def setup_smoke():
    """Tiny random OLMo 3 pair and synthetic data on CPU."""
    from transformers import Olmo3Config, Olmo3ForCausalLM
    torch.set_num_threads(4)
    cfg = Olmo3Config(
        vocab_size=64, hidden_size=32, intermediate_size=48,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=2048,
    )

    def tiny(seed):
        torch.manual_seed(seed)
        return Olmo3ForCausalLM(cfg)

    d = Path('outputs/olmo/smoke/data')
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    x = rng.integers(0, 64, (24, 2048), dtype=np.int32)
    m = np.ones_like(x, dtype=bool)
    m[:, 0] = False
    np.save(d / 'train.npy', x)
    np.save(d / 'targets.npy', m)
    docs = lambda k: [{'id': str(i), 'title': str(i), 'ids': rng.integers(0, 64, 65).tolist()} for i in range(k)]
    (d / 'held.json').write_text(json.dumps(docs(16)))
    (d / 'wikitext.json').write_text(json.dumps({'validation': docs(10), 'test': docs(4)}))
    n = int(m.sum())
    CFG.update(
        device='cpu', data=d, targets=n, ckpts=(n // 3, n), mon_every=2, kill_at=10**12,
        load_base=lambda: tiny(1), load_chat=lambda: tiny(2), demo=False,
    )


def setup_smoke_moonshot():
    """Tiny random OLMo 3 on CPU with packed two-doc rows for run_scout --smoke."""
    setup_smoke()
    d = CFG['data']
    rng = np.random.default_rng(7)
    x = rng.integers(0, 60, (64, 128), dtype=np.int32)
    x[:, 70] = 63
    m = np.ones_like(x, dtype=bool)
    m[:, 0] = False
    m[:, 1:] = x[:, :-1] != 63
    np.save(d / 'train.npy', x)
    np.save(d / 'targets.npy', m)
    n = int(m.sum())
    CFG.update(targets=n, ckpts=(n // 2, n - 64), mon_every=1)
    return 4, 2, (n // 2, n - 64)
