"""Which OLMo 3 base stage do the recovered models move toward? No training.

Base checkpoints (branches of allenai/Olmo-3-1025-7B): stage 1 end = Dolma 3 pre-training only; stage 2 end = after
Dolmino mid-training; main = after stage 3 (long context), the parent of Instruct. Every model is scored against
stage 1 and against main: KL(reference || model) on WikiText test and held-out Dolma 3, the hidden-state distance,
and perplexity. Gap closed is relative to Instruct's distance to the same reference.

    uv run python scripts/olmo/score_stages.py --run outputs/olmo/run-plain-shuf   # GPU, ~60 GB
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import torch
from peft import PeftModel

sys.path.insert(0, str(Path(__file__).parent.parent))
from olmo import run_curve as rc
from olmo.prepare_dolma import BASE, INSTRUCT, INSTRUCT_REV
from run_pilot import load

STAGES = {'stage1': '373bad25002f1624757a73235c5ca844c6375c25', 'stage2': 'c3c800dc900f3fecc112e8cd6b2a13edabc096e1',
          'main': 'a81bae42db3975be1671e27b9c9a56da1a9f980f'}
CKPTS = (123, 490, 2445)  # plain-shuf steps at 1M, 4M, 20M targets


@torch.inference_mode()
def main(run):
    dev = 'cuda'; data = rc.CFG['data']
    sets = {'wikitext_test': json.loads((data/'wikitext.json').read_text())['test'], 'dolma': json.loads((data/'held.json').read_text())}
    ref = {k: load(BASE, rev).to(dev).eval() for k, rev in STAGES.items()}
    chat = load(INSTRUCT, INSTRUCT_REV).to(dev).eval()
    lora = PeftModel.from_pretrained(chat, str(run/f'step-{CKPTS[0]}'), adapter_name=f's{CKPTS[0]}')
    for s in CKPTS[1:]: lora.load_adapter(str(run/f'step-{s}'), adapter_name=f's{s}')
    lora.eval(); targets = {int(r[0]): int(r[1]) for r in csv.reader((run/'timing.tsv').open(), delimiter='\t')}
    models = [('stage1', 0), ('stage2', 0), ('main', 0), ('chat', 0), *[(f's{s}', targets[s]) for s in CKPTS]]
    def get(name):
        if name in ref: return ref[name], torch.inference_mode()
        if name == 'chat': return chat, lora.disable_adapter()
        lora.set_adapter(name); return chat, torch.inference_mode()
    rows, out = [], []
    for split, docs in sets.items():
        res = {}
        for name, _ in models:
            for r in ('stage1', 'main'):
                m, ctx = get(name)
                with ctx: (kl, nll), act, n = (x := rc.measure(m if name != r else ref[r], ref[r], docs, dev))[0][0], x[1].sum(), x[2]
                res[name, r] = (kl, nll, act); rows.append((split, name, r, kl, nll, act, n))
        body = []
        for name, tokens in models:
            g = lambda r, i: f'{1 - res[name, r][i] / res["chat", r][i]:.1%}' if res['chat', r][i] else 'n/a'
            body.append(f'| {name} | {tokens/1e6:.2f} | {res[name, "stage1"][0]:.4f} | {g("stage1", 0)} | {g("stage1", 2)} | '
                        f'{res[name, "main"][0]:.4f} | {g("main", 0)} | {g("main", 2)} | {math.exp(res[name, "main"][1]):.2f} |')
        out.append(f'### {split}\n\n| model | targets (M) | KL to stage 1↓ | KL gap closed to stage 1↑ | hidden gap closed to stage 1↑ | '
                   f'KL to main↓ | KL gap closed to main↑ | hidden gap closed to main↑ | perplexity↓ |\n|:--|--:|--:|--:|--:|--:|--:|--:|--:|\n' + '\n'.join(body))
    dest = Path('outputs/olmo/stages'); dest.mkdir(parents=True, exist_ok=True)
    with (dest/'scores.tsv').open('w') as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n'); w.writerow(['set', 'model', 'reference', 'kl', 'nll', 'activation_sum', 'targets']); w.writerows(rows)
    md = ('# Distance of each model to OLMo 3 base stages\n\nstage1 = end of Dolma 3 pre-training; stage2 = after Dolmino mid-training; '
          f'main = released base, parent of Instruct. LoRA checkpoints from `{run}`. Gap closed is relative to Instruct (chat).\n\n' + '\n\n'.join(out) + f'\n\n`{dest}/run.md`')
    (dest/'run.md').write_text(md); print(md)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(); cli.add_argument('--run', type=Path, default=Path('outputs/olmo/run-plain-shuf'))
    main(cli.parse_args().run)
