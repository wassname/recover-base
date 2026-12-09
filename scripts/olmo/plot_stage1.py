"""Scaling plot: recovering OLMo 3's pre-trained base (end of stage 1) from Instruct by full fine-tuning on Dolma 3.

One curve: KL gap closed to stage 1 vs training tokens for plain full fine-tuning (constant LR, so every checkpoint is a
point on one curve). The table has the weight-penalty runs, Instruct with only its temperature changed, and the released
base (`main`, after mid-training and long context) scored against stage 1.

    uv run --extra plot python scripts/olmo/plot_stage1.py
"""
import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

RUNS = [('run-full-lr1e-05-const-to-stage1-4M-shuf', 'full fine-tuning', '#00645f'),
        ('run-full-lr1e-05-const-shrink0.000464-to-stage1-4M-shuf', '+ L2, OLMo coefficient 0.1 (0.05% shrink)', '#8a8a2e'),
        ('run-full-lr1e-05-const-shrink0.04-to-stage1-4M-shuf', '+ L2, 4% shrink', '#b5651d'),
        ('run-full-lr1e-05-const-shrink0.1-to-stage1-4M-shuf', '+ L2, 10% shrink', '#7a3b8f'),
        ('run-full-lr1e-05-const-to-stage1-spike0.1-4M-shuf', '+ spike penalty, log σ₁²/‖W‖²', '#c0392b')]
STAGES_TSV = Path('outputs/olmo/stages/scores.tsv')  # released base and Instruct scored against stage 1 (score_stages.py)


def load(run, split):
    r = {(x['model'], float(x['temperature'])): x for x in csv.DictReader((run/'scores.tsv').open(), delimiter='\t') if x['set'] == split}
    chat = r['chat', 1.0]; kl0, a0 = float(chat['kl']), float(chat['activation_sum'])
    pts = sorted((int(x['train_targets']), 1 - float(x['kl'])/kl0, 1 - float(x['activation_sum'])/a0, math.exp(float(x['nll'])))
                 for (m, t), x in r.items() if m.startswith('s') and '@' not in m)
    temp = next(x for (m, _), x in r.items() if m == 'chat_temperature')
    return [(0, 0., 0., math.exp(float(chat['nll'])))] + pts, 1 - float(temp['kl'])/kl0, float(temp['temperature'])


def main(root, out, split):
    runs = [(label, color, *load(root/d, split)) for d, label, color in RUNS if (root/d/'scores.tsv').exists()]
    assert runs, f'no stage-1 runs under {root}'
    st = {(x['model'], x['reference']): x for x in csv.DictReader(STAGES_TSV.open(), delimiter='\t') if x['set'] == split}
    rel_kl = 1 - float(st['main', 'stage1']['kl']) / float(st['chat', 'stage1']['kl'])
    rel_h = 1 - float(st['main', 'stage1']['activation_sum']) / float(st['chat', 'stage1']['activation_sum'])
    M = 1e6; xy = [(p[0]/M, p[1]) for p in runs[0][2]]; end, last = xy[-1]; teal = '#00645f'
    fig, ax = plt.subplots(figsize=(7, 3.6), constrained_layout=True)
    ax.plot(*zip(*xy), 'o-', color=teal, lw=2.4, ms=5, clip_on=False)
    ax.axhline(1, color='0.3', ls='--', lw=1)
    ax.text(end, 1.03, 'the true pre-trained base', fontsize=11, color='0.3', ha='right', va='bottom')
    ax.text(end, last - .06, 'stops about half-way', fontsize=11, color=teal, ha='right', va='top')
    ax.text(.1, .035, 'the chat model, before training', fontsize=11, color='0.3', va='bottom')
    ax.set_xlim(0, end); ax.set_ylim(0, 1.12); ax.set_yticks([0, .5, 1]); ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xticks([0, 1, 2, 3, 4]); ax.set_xticklabels(['0', '1M', '2M', '3M', '4M'])
    ax.set_xlabel('tokens of pre-training text the chat model was trained on', fontsize=11)
    ax.set_ylabel('gap to the base closed', fontsize=11)
    ax.spines[['top', 'right']].set_visible(False); ax.spines['left'].set_bounds(0, 1); ax.tick_params(labelsize=11)
    png = out/f'olmo-stage1-curve-{split}.png'; fig.savefig(png, dpi=170)
    ticks = [p[0] for p in runs[0][2][1:]]
    lines = ['| method | ' + ' | '.join(f'KL {t/1e6:.2g}M↑' for t in ticks) + ' | hidden 4M↑ | perplexity 4M↓ |', '|:--|' + '--:|' * (len(ticks) + 2)]
    best = {i: max(pts[i+1][1] for _, _, pts, *_ in runs) for i in range(len(ticks))}
    for label, _, pts, *_ in runs:
        lines.append(f'| {label} | ' + ' | '.join((f'**{p[1]:.1%}**' if p[1] == best[i] else f'{p[1]:.1%}') for i, p in enumerate(pts[1:]))
                     + f' | {pts[-1][2]:.1%} | {pts[-1][3]:.2f} |')
    blank = ' |' * (len(ticks) + 1)
    lines.append(f'| *Instruct at T={runs[0][4]:g}, no training* | *{runs[0][3]:.1%}* |' + blank)
    lines.append(f'| *released base vs stage 1* | *{rel_kl:.1%}* |' + ' |' * (len(ticks) - 1) + f' *{rel_h:.1%}* | |')
    lines.append('\nKL columns: share of Instruct\'s KL to stage 1 removed, at each training checkpoint (targets). WikiText test windows, T=1.')
    md = out/f'olmo-stage1-table-{split}.md'; md.write_text('\n'.join(lines) + '\n'); print('\n'.join(lines)); print(png); print(md)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(); cli.add_argument('--root', type=Path, default=Path('outputs/olmo')); cli.add_argument('--out', type=Path, default=Path('docs/results'))
    cli.add_argument('--split', default='wikitext_test'); a = cli.parse_args(); main(a.root, a.out, a.split)
