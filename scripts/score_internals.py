"""Do the adapters move Chat's activations and weights toward Base, or only its output calibration?

Activations: per layer, gap closed = 1 - D(adapted) / D(chat), where D sums the squared distance
between each model's RMS-normalized hidden state and Base's, over WikiText test positions 1..256.
Weights: in the adapted matrices, compare the LoRA update with the true difference Base - Chat.
A temperature change scores 0 on both by construction. Also checks Base's own best temperature.
"""
import csv
import json

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from prepare_pilot import BASE, CHAT
from prepare_wikitext import WIKI_FILE
from run_pilot import CURVE_DIR, load
from score_wikitext import ORIGINAL, TEMPERATURES, adapter_dir, checkpoints
from demo import demo

LAYERS, PROJS, SCALE = (11, 23, 35), ('gate_proj', 'up_proj', 'down_proj'), 32/16


def unit_rms(h):
    return h * torch.rsqrt(h.float().pow(2).mean(-1, keepdim=True))


@torch.inference_mode()
def main():
    docs = json.loads(WIKI_FILE.read_text())
    base = load('Qwen/Qwen3-4B-Base', BASE).cuda().eval()
    chat = load('Qwen/Qwen3-4B', CHAT).cuda().eval()
    adapters = {'original': ORIGINAL, **{f's{s}': adapter_dir(s) for s,_,_ in checkpoints()}}
    rows = []

    # Weights: true Base - Chat difference D in each adapted matrix, and its best rank-16 approximation.
    diffs = {}
    for l in LAYERS:
        for p in PROJS:
            wb, wc = (m.model.layers[l].mlp.get_submodule(p).weight.float() for m in (base, chat))
            d = wb - wc; sv = torch.linalg.svdvals(d)
            diffs[l,p] = d
            rows.append(('reference', 'weight', f'{l}.{p}', 'diff_sq', d.square().sum().item()))
            rows.append(('reference', 'weight', f'{l}.{p}', 'rank16_sq', sv[:16].square().sum().item()))
            rows.append(('reference', 'weight', f'{l}.{p}', 'chat_sq', wc.square().sum().item()))
    for name, path in adapters.items():
        w = load_file(str(path/'adapter_model.safetensors'), device='cuda')
        for (l,p), d in diffs.items():
            key = f'base_model.model.model.layers.{l}.mlp.{p}'
            dw = SCALE * w[f'{key}.lora_B.weight'].float() @ w[f'{key}.lora_A.weight'].float()
            rows.append((name, 'weight', f'{l}.{p}', 'dot', (dw*d).sum().item()))
            rows.append((name, 'weight', f'{l}.{p}', 'update_sq', dw.square().sum().item()))
            rows.append((name, 'weight', f'{l}.{p}', 'residual_sq', (d-dw).square().sum().item()))

    # Activations: Base hidden states cached once; every model compared at the same positions.
    ref = {}
    for d in docs['test']:
        x = torch.tensor(d['ids'], device='cuda')[None]
        ref[d['title']] = [unit_rms(h[0,1:]) for h in base.model(x, output_hidden_states=True, use_cache=False).hidden_states]
    from peft import PeftModel
    model = PeftModel.from_pretrained(chat, str(ORIGINAL), adapter_name='original').eval()
    for name, path in adapters.items():
        if name != 'original': model.load_adapter(str(path), adapter_name=name, is_trainable=False)
    model.eval()
    for name in ['chat', *adapters]:
        if name != 'chat': model.set_adapter(name)
        sums = None
        with model.disable_adapter() if name == 'chat' else torch.inference_mode():
            for d in docs['test']:
                x = torch.tensor(d['ids'], device='cuda')[None]
                hs = chat.model(x, output_hidden_states=True, use_cache=False).hidden_states
                dist = torch.stack([(unit_rms(h[0,1:]) - r).float().square().sum() for h, r in zip(hs, ref[d['title']], strict=True)])
                sums = dist if sums is None else sums + dist
        rows += [(name, 'activation', str(i), 'dist_sq', v) for i, v in enumerate(sums.tolist())]
        print(name, 'activation dist (sum over layers)', round(sums.sum().item(), 1), flush=True)

    # Base's own best temperature on WikiText: is 1 already best for Base?
    for split in ['validation', 'test']:
        tot = torch.zeros(len(TEMPERATURES), dtype=torch.float64, device='cuda'); n = 0
        for d in docs[split]:
            x = torch.tensor(d['ids'], device='cuda')[None]; y = x[0,1:]
            logits = base(x, use_cache=False).logits[0,:-1].float(); n += len(y)
            for j, t in enumerate(TEMPERATURES):
                tot[j] += F.cross_entropy(logits/t, y, reduction='sum')
        rows += [('base', f'temperature_{split}', str(t), 'nll_mean', v/n) for t, v in zip(TEMPERATURES, tot.tolist())]
        print(split, 'Base NLL by temperature', [(t, round(v/n, 4)) for t, v in zip(TEMPERATURES, tot.tolist())], flush=True)

    with (CURVE_DIR/'internals.tsv').open('w') as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n'); w.writerow(['model','kind','where','quantity','value']); w.writerows(rows)
    print(CURVE_DIR/'internals.tsv')
    last = list(adapters)[-1]; model.set_adapter(last); demo(model, f'Recovered ({last})')


if __name__ == '__main__':
    main()
