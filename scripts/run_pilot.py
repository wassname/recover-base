"""Train one document-completion adapter; evaluate post, recovered, and the held-aside base."""
import argparse
from contextlib import nullcontext
from pathlib import Path
import json
import math
import shutil
import time

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM
from prepare_pilot import BASE, CHAT, DATA, TARGETS
from demo import demo


CURVE_DIR = Path('outputs/qwen3-4b-wikitext-curve')
CURVE_STEPS = (16, 32, 64, 128, 256, 384, 512, 768, 1000, 1224)
EXTEND_STEPS = (1530, 1836, 2448, 3060, 3672, 4284)  # ~12.5, 15, 20, 25, 30, 35M targets; the final step is added


ALL_LINEAR = ['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']
VARIANT_DIR = Path('outputs/variants')
VARIANT_STEPS = (306, 612, 918, 1224)  # ~2.5, 5, 7.5, 10M targets


def main(smoke, curve=False, extend=False, variant=None, rank=16, lr=2e-6, cosine=False):
    torch.manual_seed(717)
    out = Path('outputs/cpu-check' if smoke else 'outputs/qwen3-4b-10m')
    if curve:
        assert not smoke
        out = CURVE_DIR / 'replay'
    if extend:  # continue the replay's 10M state, same constant lr, on the 40M data order
        assert not smoke and not curve
        out = CURVE_DIR / 'extend'
        if not (out/'progress.pt').exists():
            out.mkdir(parents=True); shutil.copy(CURVE_DIR/'replay'/'progress.pt', out/'progress.pt')
    if variant:  # larger adapter on every linear layer of every block; fresh 10M fit
        assert not (smoke or curve or extend)
        out = VARIANT_DIR / variant
    out.mkdir(parents=True, exist_ok=not curve)
    def log(s):
        with (out/'run.md').open('a') as f: print(s, file=f)
        print(s, flush=True)

    if smoke:
        torch.set_num_threads(1)
        cfg = Qwen3Config(vocab_size=32, hidden_size=32, intermediate_size=48, num_hidden_layers=3,
                          num_attention_heads=2, num_key_value_heads=1, head_dim=16, use_cache=False)
        torch.manual_seed(5); post = Qwen3ForCausalLM(cfg)
        x = np.random.default_rng(5).integers(0,32,(5,16),dtype=np.int32)
        mask = np.ones_like(x, dtype=bool); mask[:,0] = False
        held = {k:[{'id':str(i), 'ids':row.tolist()} for i,row in enumerate(x[:2])] for k in ('validation','web','code')}
        device, blocks, lr = 'cpu', [0,1,2], .002
    else:
        device, blocks = 'cuda', (list(range(36)) if variant else [11,23,35])
        if not variant: assert rank == 16 and lr == 2e-6
        post = load('Qwen/Qwen3-4B', CHAT).to(device)
        files = ('train-40m.npy','targets-40m.npy') if extend else ('train.npy','targets.npy')
        x, mask = (np.load(DATA/p, mmap_mode='r') for p in files)
        held = json.loads((DATA/'held.json').read_text())
        assert mask.sum() == (40_000_000 if extend else TARGETS) and not mask[:,0].any()
        assert [sum(len(d['ids'])-1 for d in held[k]) for k in ('web','code')] == [50000,50000]
    modules = ALL_LINEAR if variant else ['gate_proj','up_proj','down_proj']
    lora = LoraConfig(r=rank, lora_alpha=2*rank, lora_dropout=0, bias='none',
                      target_modules=modules, layers_to_transform=blocks,
                      layers_pattern='layers', task_type='CAUSAL_LM')
    model = get_peft_model(post, lora)
    trunk = model.get_base_model().model
    head = model.get_base_model().lm_head
    params = {n:p for n,p in model.named_parameters() if p.requires_grad}
    assert len(params) == 2*len(blocks)*len(modules) and all('.lora_' in n for n in params)
    opt = torch.optim.AdamW(params.values(), lr=lr, weight_decay=0.)
    if not smoke: model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    ckpt = out/'progress.pt'
    first, counted = 0, 0
    if ckpt.exists() and not smoke:
        state = torch.load(ckpt, map_location='cpu', weights_only=True)
        with torch.no_grad():
            for n,p in params.items(): p.copy_(state['params'][n])
        opt.load_state_dict(state['optimizer']); first, counted = state['row'], state['targets']
    log(f'\n# Does FineWeb training move post-trained Qwen toward its base?\n\nCompare unchanged post vs adapter on identical web and code prefixes. SHOULD: lower web NLL and lower KL from base; transfer to code is open. Matching NLL alone does not imply matching distributions.\n\nDevice: {device}; rank {rank}, alpha {2*rank}, modules {modules}, blocks {blocks}, AdamW lr {lr:g}, accumulate 4 blocks; start row {first}; trainable params {sum(p.numel() for p in params.values()):,}.')
    model.train(); measured = 0; start = time.monotonic(); steps = math.ceil(len(x)/4)
    if cosine:  # Axolotl/Unsloth LoRA default: 10% linear warmup, then cosine to 0
        assert variant and first == 0
        warm = steps // 10
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: (i+1)/warm if i < warm else .5*(1+math.cos(math.pi*(i-warm)/(steps-warm))))
    def token_loss(h, y):
        return F.cross_entropy(head(h).float(), y, ignore_index=-100, reduction='sum')
    for row in range(first, len(x), 4):
        stop = min(row+4,len(x)); n = int(mask[row:stop].sum())
        opt.zero_grad(set_to_none=True)
        for ids, keep in zip(x[row:stop], mask[row:stop], strict=True):
            a = torch.tensor(ids.copy(),dtype=torch.long,device=device)
            y = a.masked_fill(~torch.tensor(keep.copy(),device=device),-100)[1:]
            h = trunk(input_ids=a[None], use_cache=False).last_hidden_state[0,:-1]
            loss = sum(checkpoint(token_loss, h[i:i+256], y[i:i+256], use_reentrant=False)
                       for i in range(0,len(y),256))/n
            loss.backward()
        assert all(p.grad is not None for p in params.values())
        norm = torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
        opt.step(); counted += n; measured += n; step = math.ceil(stop/4)
        if cosine: sched.step()
        if (curve and step in CURVE_STEPS) or (extend and (step in EXTEND_STEPS or stop == len(x))) or (variant and step in VARIANT_STEPS):
            torch.cuda.synchronize()
            elapsed = time.monotonic() - start
            model.save_pretrained(out/f'step-{step}', save_embedding_layers=False)
            with (out/'timing.tsv').open('a') as f:
                print(step, counted, f'{elapsed:.4f}', sep='\t', file=f)
        if step == 1 or step % 50 == 0 or stop == len(x):
            speed = measured / (time.monotonic()-start)
            mem = torch.cuda.max_memory_allocated()/2**30 if not smoke else 0
            log(f'\nStep {step}/{steps}: {counted:,} targets, {speed:.0f} targets/s, grad norm {norm.item():.3f}, {mem:.2f} GiB peak.')
            if not smoke:
                torch.save({'params':{k:p.detach().cpu() for k,p in params.items()}, 'optimizer':opt.state_dict(),
                            'row':stop,'targets':counted}, out/'progress.tmp'); (out/'progress.tmp').replace(ckpt)
    if not smoke:
        model.gradient_checkpointing_disable(); demo(model, f'Recovered ({out.name}, {counted/1e6:.1f}M targets)', log)
    if variant:
        assert step == VARIANT_STEPS[-1] and counted == TARGETS
        return
    if extend:
        assert counted == TARGETS + int(mask[4894:].sum()) and first >= 4894
        return
    assert counted == int(mask.sum())
    if curve:
        assert step == CURVE_STEPS[-1] and counted == TARGETS
        return
    model.save_pretrained(out/'adapter',save_embedding_layers=False)
    del opt
    model.eval(); model.gradient_checkpointing_disable()
    if smoke:
        torch.manual_seed(22); base = Qwen3ForCausalLM(cfg).eval()
    else:
        base = load('Qwen/Qwen3-4B-Base', BASE).to(device).eval()
    rows = []
    with torch.inference_mode():
        for split, docs in held.items():
            for doc in docs:
                ids = torch.tensor(doc['ids'],device=device)[None]; y = ids[0,1:]
                href = base.model(input_ids=ids,use_cache=False).last_hidden_state[0,:-1]
                for name, ctx in [('base', nullcontext()),('post', model.disable_adapter()),('recovered', nullcontext())]:
                    with ctx:
                        h = href if name=='base' else trunk(input_ids=ids,use_cache=False).last_hidden_state[0,:-1]
                        phead = base.lm_head if name=='base' else head
                        sums = torch.zeros(2,device=device,dtype=torch.float64)
                        for i in range(0,len(y),64):
                            ref = base.lm_head(href[i:i+64]).float().log_softmax(-1)
                            lp = phead(h[i:i+64]).float().log_softmax(-1)
                            sums[0] += F.nll_loss(lp,y[i:i+64],reduction='sum')
                            sums[1] += (ref.exp()*(ref-lp)).sum()
                        nll, kl = sums.tolist(); assert math.isfinite(nll+kl) and kl >= -1e-4
                        if name=='base': assert abs(kl)<1e-7
                        rows.append(dict(split=split,doc=doc['id'],model=name,n=len(y),nll_sum=nll,kl_sum=kl))
    (out/'scores.json').write_text(json.dumps(rows))
    log('\n## Held-out results\n\n| Domain | Model | NLL (nats/target) | KL(base ‖ model) | Targets |\n|---|---|---:|---:|---:|')
    for split in held:
        for name in ('base','post','recovered'):
            records = [r for r in rows if r['split']==split and r['model']==name]; n = sum(r['n'] for r in records)
            log(f"| {split} | {name} | {sum(r['nll_sum'] for r in records)/n:.5f} | {sum(r['kl_sum'] for r in records)/n:.5f} | {n} |")
    log('\nPaired document bootstrap: recovered minus post (95% interval), in nats/target.')
    for split in ('web','code'):
        p,r = ([v for v in rows if v['split']==split and v['model']==m] for m in ('post','recovered'))
        assert [v['doc'] for v in p] == [v['doc'] for v in r]
        idx = np.random.default_rng(717).integers(0,len(p),(2000,len(p))); den=np.array([v['n'] for v in p])[idx].sum(1)
        for key in ['nll_sum','kl_sum']:
            d=np.array([b[key]-a[key] for a,b in zip(p,r,strict=True)])
            lo,hi=np.quantile(d[idx].sum(1)/den,[.025,.975]); log(f'\n{split} {key}: [{lo:+.5f}, {hi:+.5f}]')
    log(f'\nCompleted: {counted:,} train targets. Records: `{out}/scores.json`.\n\n`{out}/run.md`')


def load(repo, revision):
    return AutoModelForCausalLM.from_pretrained(repo,revision=revision,local_files_only=True,
                    dtype=torch.bfloat16,attn_implementation='sdpa',use_cache=False)


if __name__=='__main__':
    cli = argparse.ArgumentParser(); cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--curve', action='store_true', help='Replay the 10M fit and retain timed adapters for WikiText scoring')
    cli.add_argument('--extend', action='store_true', help='Continue the replay from 10M to 40M targets with timed adapters')
    cli.add_argument('--variant', help='Name of a larger all-linear adapter run under outputs/variants/')
    cli.add_argument('--rank', type=int, default=16); cli.add_argument('--lr', type=float, default=2e-6)
    cli.add_argument('--cosine', action='store_true', help='10%% warmup then cosine decay (variants only)')
    args = cli.parse_args(); main(args.smoke, args.curve, args.extend, args.variant, args.rank, args.lr, args.cosine)
