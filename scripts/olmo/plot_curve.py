"""Chart and table for the OLMo recovery runs: KL gap closed and hidden-state gap closed vs training tokens, per method.

    uv run --extra plot python scripts/olmo/plot_curve.py                 # outputs/olmo -> docs/results/olmo-*
    uv run --extra plot python scripts/olmo/plot_curve.py --root outputs/olmo/smoke --out /tmp
"""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

METHODS = [('run-plain', 'plain LoRA', '#00645f'), ('run-l2loss-x0.1', '+ L2 on W + ΔW (0.1x)', '#b5651d'),
           ('run-l2loss', '+ L2 on W + ΔW (1x, stopped)', '#a33'), ('run-l2', '+ decoupled decay, OLMo rate', '#5a6fa8')]
CUTS = (2e6, 10e6, 20e6)


def load(run, split):
    rows = list(csv.DictReader((run/'scores.tsv').open(), delimiter='\t'))
    timing = {int(float(r[1])): float(r[2]) for r in csv.reader((run/'timing.tsv').open(), delimiter='\t')}
    r = {(x['model'], float(x['temperature'])): x for x in rows if x['set'] == split}
    chat = r['chat', 1.0]; kl0, a0 = float(chat['kl']), float(chat['activation_sum'])
    pts = sorted((int(x['train_targets']), 1 - float(x['kl'])/kl0, 1 - float(x['activation_sum'])/a0, math.exp(float(x['nll'])))
                 for (m, t), x in r.items() if m.startswith('s'))
    temp = next(x for (m, t), x in r.items() if m == 'chat_temperature')
    base = r['base', 1.0]
    return dict(pts=[(0, 0., 0., math.exp(float(chat['nll'])))] + pts, timing=timing, temp_gap=1 - float(temp['kl'])/kl0,
                temp=float(temp['temperature']), ppl_base=math.exp(float(base['nll'])), ppl_temp=math.exp(float(temp['nll'])))


def at(pts, tokens, col):
    """Value at the checkpoint nearest `tokens` (within 10%), else None."""
    best = min(pts, key=lambda p: abs(p[0] - tokens))
    return best[col] if abs(best[0] - tokens) <= 0.1 * tokens else None


def first_cross(pts, level):
    for (x0, y0, *_), (x1, y1, *_) in zip(pts, pts[1:]):
        if y1 >= level > y0: return x0 + (level - y0) / (y1 - y0) * (x1 - x0)
    return None


def main(root, out, split):
    runs = {}
    for d, label, color in METHODS:
        if (root/d/'scores.tsv').exists():
            lease = root/'lease'/d.removeprefix('run-')/'lease.json'
            rate = json.loads(lease.read_text())['hourly_rate'] if lease.exists() else float('nan')
            runs[d] = dict(label=label, color=color, rate=rate, **load(root/d, split))
    assert 'run-plain' in runs, f'no plain run under {root}'
    ref = runs['run-plain']
    # Table: KL gap and hidden-state gap at each cut; tokens and cost to reach 50% KL gap closed.
    fmt = lambda v: '' if v is None else f'{v:.1%}'
    lines = [f'| method | KL gap closed↑ {" | ".join(f"{c/1e6:g}M" for c in CUTS[1:])} | hidden-state gap closed↑ | tokens to 50% | $ to 50% |',
             '|:--|' + '--:|' * (len(CUTS) + 2 + 2)]
    lines[0] = '| method | ' + ' | '.join(f'KL {c/1e6:g}M↑' for c in CUTS) + ' | ' + ' | '.join(f'hidden {c/1e6:g}M↑' for c in CUTS) + ' | tokens to 50% | $ to 50% |'
    lines[1] = '|:--|' + '--:|' * (2 * len(CUTS) + 2)
    lines.append(f"| *Instruct, temperature {ref['temp']:g} (no training)* | {fmt(ref['temp_gap'])} | | | 0 | | | 0 | $0 |")
    for d, r in runs.items():
        x = first_cross(r['pts'], 0.5); secs = None
        if x is not None:
            ks = sorted(r['timing']); secs = np.interp(x, [0] + ks, [0] + [r['timing'][k] for k in ks])
        lines.append(f"| {r['label']} | " + ' | '.join(fmt(at(r['pts'], c, 1)) for c in CUTS) + ' | ' + ' | '.join(fmt(at(r['pts'], c, 2)) for c in CUTS)
                     + f" | {'not reached' if x is None else f'{x/1e6:.1f}M'} | {'' if secs is None else f'${secs/3600*r['rate']:.2f}'} |")
    table = '\n'.join(lines)
    (out/f'olmo-table-{split}.md').write_text(table + '\n')
    print(table)

    fig, (ax, hx) = plt.subplots(2, 1, figsize=(8.8, 8.2), sharex=True, height_ratios=[1.5, 1], layout='constrained')
    gray = '#59646b'
    for d, r in runs.items():
        x = np.array([p[0] for p in r['pts']])/1e6
        for a, col in ((ax, 1), (hx, 2)):
            y = np.array([p[col] for p in r['pts']])
            a.plot(x, y, 'o-', ms=4, lw=2, color=r['color'], label=r['label'])
            a.annotate(f'{y[-1]:.0%}', (x[-1], y[-1]), xytext=(6, 0), textcoords='offset points', color=r['color'], fontsize=10, va='center')
    ax.axhline(ref['temp_gap'], color=gray, ls=(0, (4, 3)), lw=1.2)
    ax.annotate(f"Instruct at temperature {ref['temp']:g}, no training: {ref['temp_gap']:.0%}", (0.3, ref['temp_gap']), xytext=(0, 4), textcoords='offset points', color=gray, fontsize=9.5)
    for a, lab in ((ax, 'KL gap to Base closed'), (hx, 'Hidden-state gap\nto Base closed')):
        a.axhline(0, color='#728087', lw=.8); a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0)); a.set_ylabel(lab)
        a.grid(axis='y', color='#d4dce0', lw=.7); a.set_axisbelow(True); a.spines[['right', 'top']].set_visible(False)
    ax.legend(loc='lower right', frameon=True, framealpha=.95, fontsize=9.5)
    hx.set_xlabel('Dolma 3 training tokens (millions)')
    ks = sorted(ref['timing']); xs = np.array([0] + ks)/1e6; hs = np.array([0] + [ref['timing'][k] for k in ks])/3600
    top = ax.twiny(); top.set_xlim(ax.get_xlim()); ht = np.arange(0, hs[-1] + 1e-9, .5)
    top.set_xticks(np.interp(ht, hs, xs), [f'{v:g}' for v in ht]); top.set_xlabel('Training hours on one A100 80GB (plain LoRA run, measured)')
    top.spines[['right', 'left', 'bottom']].set_visible(False); top.tick_params(axis='x', colors=gray)
    fig.suptitle('OLMo 3 7B Instruct → Base: training on Dolma 3 (WikiText test)' if split == 'wikitext_test' else f'OLMo 3 7B Instruct → Base ({split})',
                 ha='left', x=.03, fontsize=15, fontweight='bold')
    fig.savefig(out/f'olmo-curve-{split}.png', dpi=170); plt.close(fig)
    print(out/f'olmo-curve-{split}.png')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(); cli.add_argument('--root', type=Path, default=Path('outputs/olmo')); cli.add_argument('--out', type=Path, default=Path('docs/results'))
    cli.add_argument('--split', default='wikitext_test', choices=['wikitext_test', 'dolma'])
    a = cli.parse_args(); main(a.root, a.out, a.split)
