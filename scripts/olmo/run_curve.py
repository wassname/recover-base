"""OLMo 3 7B Instruct -> Base: LoRA on Dolma 3, scored at checkpoints. One run, one curve.

Question: trained on the base model's own pre-training data, how far back toward Base does Instruct move,
in next-token distribution (KL gap closed) and in hidden states (hidden-state gap closed)?
Gap closed = 1 - D(adapted, Base) / D(Instruct, Base); 0 = unchanged Instruct, 1 = identical to Base.
"""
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

OUT = Path('outputs/olmo/run')
CKPT_TARGETS = (250_000, 500_000, 1_000_000, 2_000_000, 4_000_000, 8_000_000, 12_000_000, 16_000_000, 20_000_000)
RANK, LR, WARMUP = 32, 1e-4, 50
MON_EVERY, KILL_AT, KILL_BELOW = 60, 2_000_000, 0.30  # monitor every ~0.5M targets; stop if KL gap closed < 30% after 2M
PAIR = {'base': (BASE, BASE_REV), 'chat': (INSTRUCT, INSTRUCT_REV), 'cache': Path('outputs/olmo/demo-cache.json')}


def main():
    OUT.mkdir(parents=True, exist_ok=True); torch.manual_seed(717)
    def log(s):
        with (OUT/'run.md').open('a') as f: print(s, file=f)
        print(s, flush=True)
    log(f'\n# OLMo 3 7B Instruct -> Base, LoRA on Dolma 3\n\nSHOULD: KL gap closed rises and levels off; compare with Qwen3-4B on FineWeb (about 65% at 10M). '
        f'Rank {RANK} on {ALL_LINEAR}, all blocks; lr {LR:g}, {WARMUP}-step linear warmup then constant; checkpoints at {CKPT_TARGETS}.\n\n'
        f'Live monitor every {MON_EVERY} steps: KL gap closed on 10 WikiText validation windows, and the K-FAC Fisher trace of the merged model on 16 held-out Dolma chunks '
        f'(SHOULD move from Instruct\'s value toward Base\'s if recovery smooths the pre-training NLL). Stop rule, fixed before the run: KL gap closed < {KILL_BELOW:.0%} at the first check after {KILL_AT/1e6:.0f}M targets.')
    if not (OUT/'timing.tsv').exists(): train(log)
    score(log)


def train(log):
    x, mask = (np.load(DATA/p, mmap_mode='r') for p in ('train.npy', 'targets.npy')); assert mask.sum() == TARGETS
    model = get_peft_model(load(INSTRUCT, INSTRUCT_REV).cuda(), LoraConfig(r=RANK, lora_alpha=2*RANK, lora_dropout=0, target_modules=ALL_LINEAR, task_type='CAUSAL_LM'))
    params = [p for p in model.parameters() if p.requires_grad]
    log(f'Trainable parameters: {sum(p.numel() for p in params):,}.')
    probe = probe_set(); trb = monitor(base_model := load(BASE, BASE_REV).cuda().eval(), probe, reference=True)[1]; del base_model; torch.cuda.empty_cache()
    with model.disable_adapter(): kl0, tr0 = monitor(model, probe)
    log(f'Monitor at 0: Instruct KL {kl0:.4f}, Fisher trace Instruct {tr0:.4g}, Base {trb:.4g}.'); killed_checked = False
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1., (i+1)/WARMUP))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); model.train()
    trunk, head = model.get_base_model().model, model.get_base_model().lm_head
    def token_loss(h, y): return F.cross_entropy(head(h).float(), y, ignore_index=-100, reduction='sum')
    counted, start, pending = 0, time.monotonic(), list(CKPT_TARGETS); steps = math.ceil(len(x)/4)
    for step, row in enumerate(range(0, len(x), 4), 1):
        rows = slice(row, min(row+4, len(x))); n = int(mask[rows].sum()); opt.zero_grad(set_to_none=True)
        for ids, keep in zip(x[rows], mask[rows], strict=True):
            a = torch.tensor(ids.copy(), dtype=torch.long, device='cuda'); y = a.masked_fill(~torch.tensor(keep.copy(), device='cuda'), -100)[1:]
            h = trunk(input_ids=a[None], use_cache=False).last_hidden_state[0,:-1]
            (sum(checkpoint(token_loss, h[i:i+256], y[i:i+256], use_reentrant=False) for i in range(0, len(y), 256))/n).backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True); opt.step(); sched.step(); counted += n
        if step % MON_EVERY == 0 or step == steps:
            kl, tr = monitor(model, probe); gap = 1 - kl/kl0
            log(f'Monitor at {counted/1e6:.2f}M targets: KL gap closed {gap:.1%} (KL {kl:.4f}); Fisher trace {tr:.4g} (Instruct {tr0:.4g}, Base {trb:.4g}).')
            with (OUT/'monitor.tsv').open('a') as f: print(step, counted, kl, tr, sep='\t', file=f)
            if counted >= KILL_AT and not killed_checked:
                killed_checked = True
                if gap < KILL_BELOW: log(f'STOP: KL gap closed {gap:.1%} < {KILL_BELOW:.0%} after {KILL_AT/1e6:.0f}M targets.'); raise SystemExit(3)
        if pending and counted >= pending[0]:
            torch.cuda.synchronize(); sec = time.monotonic()-start; pending.pop(0)
            model.save_pretrained(OUT/f'step-{step}')
            with (OUT/'timing.tsv').open('a') as f: print(step, counted, f'{sec:.1f}', sep='\t', file=f)
        if step in (1, 50) or step % 200 == 0 or step == steps:
            log(f'Step {step}/{steps}: {counted:,} targets, {counted/(time.monotonic()-start):.0f} targets/s, grad norm {norm.item():.3f}, {torch.cuda.max_memory_allocated()/2**30:.1f} GiB peak.')
    assert not pending and counted == TARGETS
    del model, opt; torch.cuda.empty_cache()


def probe_set():
    wiki = json.loads((DATA/'wikitext.json').read_text())['validation'][:10]
    held = json.loads((DATA/'held.json').read_text())[:16]
    return {'wiki': [torch.tensor(d['ids'], device='cuda')[None] for d in wiki], 'dolma': [torch.tensor(d['ids'], device='cuda')[None] for d in held], 'ref': None}


def monitor(model, probe, reference=False):
    """KL to Base on the WikiText probe, and the K-FAC Fisher trace sum_W tr(A) tr(G) of the pre-training NLL on Dolma chunks."""
    was = model.training; model.eval(); kl = n = 0.
    with torch.no_grad():
        lps = [model(a, use_cache=False).logits[0,:-1].float().log_softmax(-1) for a in probe['wiki']]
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
    gen = torch.Generator(device='cuda').manual_seed(717); t = 0
    for a in probe['dolma']:
        logits = model(a, use_cache=False).logits[0].float()
        with torch.no_grad(): y = torch.multinomial(logits.softmax(-1), 1, generator=gen)[:,0]
        F.cross_entropy(logits, y, reduction='sum').backward(); t += a.shape[1]
    for h in handles: h.remove()
    model.zero_grad(set_to_none=True); model.train(was)
    return (kl/n if n else 0.), sum(xa[k]/t * gg[k]/t for k in xa)


@torch.inference_mode()
def score(log):
    base = load(BASE, BASE_REV).cuda().eval(); chat = load(INSTRUCT, INSTRUCT_REV).cuda().eval()
    timing = [tuple(map(float, r)) for r in csv.reader((OUT/'timing.tsv').open(), delimiter='\t')]
    sets = {'dolma': json.loads((DATA/'held.json').read_text()), **{f'wikitext_{k}': v for k, v in json.loads((DATA/'wikitext.json').read_text()).items()}}
    model = None
    for s, _, _ in timing:
        if model is None: model = PeftModel.from_pretrained(chat, str(OUT/f'step-{int(s)}'), adapter_name=f's{int(s)}')
        else: model.load_adapter(str(OUT/f'step-{int(s)}'), adapter_name=f's{int(s)}')
    model.eval(); rows = []
    def run(name, split, temps=(1.,)):
        tot = np.zeros((len(temps), 2)); act = 0.; n = 0
        if name.startswith('s'): model.set_adapter(name)
        with model.disable_adapter() if name == 'chat' else torch.inference_mode():
            for d in sets[split]:
                a = torch.tensor(d['ids'], device='cuda')[None]; y = a[0,1:]; n += len(y)
                ob = base(a, output_hidden_states=True, use_cache=False); ref = ob.logits[0,:-1].float().log_softmax(-1); p = ref.exp()
                om = ob if name == 'base' else chat(a, output_hidden_states=True, use_cache=False)
                logits = om.logits[0,:-1].float()
                for j, t in enumerate(temps):
                    lp = (logits/t).log_softmax(-1); tot[j] += [(p*(ref-lp)).sum().item(), F.nll_loss(lp, y, reduction='sum').item()]
                act += sum((unit_rms(hm[0,1:]) - unit_rms(hb[0,1:])).float().square().sum().item() for hm, hb in zip(om.hidden_states[1:], ob.hidden_states[1:], strict=True))
        return tot/n, act, n
    t_grid = run('chat', 'wikitext_validation', TEMPERATURES)[0]; t_best = TEMPERATURES[int(np.argmin(t_grid[:,1]))]  # Base-free: lowest NLL
    log(f'\nTemperature control: Instruct is best at T={t_best} on WikiText validation by NLL.')
    for split in ['dolma', 'wikitext_test']:
        for name, tokens in [('base', 0), ('chat', 0), *[(f's{int(s)}', int(c)) for s, c, _ in timing]]:
            (kl, nll), act, n = (lambda r: (r[0][0], r[1], r[2]))(run(name, split)); rows.append((split, name, tokens, 1., kl, nll, act, n))
            log(f'{split} {name} ({tokens/1e6:.2f}M): KL {kl:.4f} NLL {nll:.4f} activation {act:.4g}')
        kt, _, _ = run('chat', split, (t_best,)); rows.append((split, 'chat_temperature', 0, t_best, kt[0][0], kt[0][1], float('nan'), 0))
        log(f'{split} Instruct at T={t_best}: KL {kt[0][0]:.4f} NLL {kt[0][1]:.4f}')
    with (OUT/'scores.tsv').open('w') as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n'); w.writerow(['set','model','train_targets','temperature','kl','nll','activation_sum','targets']); w.writerows(rows)
    last = f's{int(timing[-1][0])}'; model.set_adapter(last); demo(model, f'Recovered (OLMo, {timing[-1][1]/1e6:.0f}M Dolma 3 targets)', log, PAIR)
    log(f'\n`{OUT}/run.md`')


if __name__ == '__main__':
    main()
