"""Score one larger-adapter run's checkpoints on WikiText: KL and NLL against Base, hidden-state gap, weight alignment."""
import argparse
import csv
import json

import torch
from peft import PeftModel
from safetensors.torch import load_file

from prepare_pilot import BASE, CHAT
from prepare_wikitext import WIKI_FILE
from run_pilot import VARIANT_DIR, VARIANT_STEPS, load
from score_internals import unit_rms
from demo import demo


@torch.inference_mode()
def main(name):
    out = VARIANT_DIR/name; docs = json.loads(WIKI_FILE.read_text())['test']
    base = load('Qwen/Qwen3-4B-Base', BASE).cuda().eval(); chat = load('Qwen/Qwen3-4B', CHAT).cuda().eval()
    cfg = json.loads((out/f'step-{VARIANT_STEPS[-1]}'/'adapter_config.json').read_text()); scale = cfg['lora_alpha']/cfg['r']

    # Weights: pooled over every adapted matrix, cosine with the true Base - Chat difference.
    rows = []
    for step in VARIANT_STEPS:
        w = load_file(str(out/f'step-{step}'/'adapter_model.safetensors'), device='cuda'); dot = upd = diff = res = 0.
        for key in [k[:-len('.lora_A.weight')] for k in w if k.endswith('.lora_A.weight')]:
            path = key.removeprefix('base_model.model.')
            d = (base.get_submodule(path).weight.float() - chat.get_submodule(path).weight.float())
            dw = scale * w[f'{key}.lora_B.weight'].float() @ w[f'{key}.lora_A.weight'].float()
            dot += (dw*d).sum().item(); upd += dw.square().sum().item(); diff += d.square().sum().item(); res += (d-dw).square().sum().item()
        rows.append((name, step, 'weight', 'cos', dot/(upd*diff)**.5)); rows.append((name, step, 'weight', 'gap_closed', 1-res/diff))

    refs = {}
    for d in docs:
        x = torch.tensor(d['ids'], device='cuda')[None]
        refs[d['title']] = [unit_rms(h[0,1:]) for h in base.model(x, output_hidden_states=True, use_cache=False).hidden_states[12:]]
    model = PeftModel.from_pretrained(chat, str(out/f'step-{VARIANT_STEPS[0]}'), adapter_name=f's{VARIANT_STEPS[0]}')
    for step in VARIANT_STEPS[1:]:
        model.load_adapter(str(out/f'step-{step}'), adapter_name=f's{step}', is_trainable=False)
    model.eval()
    for step in (0, *VARIANT_STEPS):
        kl = nll = act = 0.; n = 0
        if step: model.set_adapter(f's{step}')
        with model.disable_adapter() if not step else torch.inference_mode():
            for d in docs:
                x = torch.tensor(d['ids'], device='cuda')[None]; y = x[0,1:]; href = refs[d['title']]
                lref = base(x, use_cache=False).logits[0,:-1].float().log_softmax(-1)
                o = chat(x, output_hidden_states=True, use_cache=False); lp = o.logits[0,:-1].float().log_softmax(-1)
                kl += (lref.exp()*(lref-lp)).sum().item(); nll += -lp.gather(1, y[:,None]).sum().item(); n += len(y)
                act += sum((unit_rms(h[0,1:])-r).float().square().sum().item() for h, r in zip(o.hidden_states[12:], href, strict=True))
        rows += [(name, step, 'wikitext', 'kl', kl/n), (name, step, 'wikitext', 'nll', nll/n), (name, step, 'activation', 'dist_sq', act)]
        print(name, step, f'KL {kl/n:.4f} NLL {nll/n:.4f} act {act:.4g}', flush=True)
    with (out/'scores.tsv').open('w') as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n'); w.writerow(['run','step','kind','quantity','value']); w.writerows(rows)
    print(out/'scores.tsv')
    model.set_adapter(f's{VARIANT_STEPS[-1]}'); demo(model, f'Recovered ({name}, 10M targets)')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(); cli.add_argument('name'); main(cli.parse_args().name)
