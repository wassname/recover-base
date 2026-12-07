"""Plot WikiText recovery against training (output KL, perplexity, activations) and test a sigmoid forecast."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

OUT = Path('outputs/qwen3-4b-wikitext-curve')
RESULTS = Path('docs/results')
RATE_3090 = 10_000_000 / 6210.3616  # measured replay rate, targets/s; flat within 3% across the run


def sigmoid_fit(x, y):
    """Logistic in tokens through the origin, ceiling <= 1 solved in closed form; grid over midpoint and scale."""
    x0, s = (a.ravel() for a in np.meshgrid(np.linspace(.5, 60, 600), np.geomspace(.2, 40, 400)))
    def basis(a):
        z = 1/(1+np.exp(x0/s)); return (1/(1+np.exp(-(np.asarray(a)[None]-x0[:,None])/s[:,None]))-z[:,None])/(1-z[:,None])
    b = basis(x); c = np.clip((b@y)/(b**2).sum(1), 0, 1); i = ((c[:,None]*b-y)**2).sum(1).argmin()
    return c[i], lambda a: c[i]*basis(a)[i]


def main():
    rows = list(csv.DictReader((OUT/'scores.tsv').open(), delimiter='\t'))
    timing = [(0, 0)]
    for part in ['replay', 'extend']:
        timing += [(int(s), int(t)) for s,t,_ in csv.reader((OUT/part/'timing.tsv').open(), delimiter='\t')]
    def sums(name, col, temp=1., split='test'):
        d = sorted((r for r in rows if r['split']==split and r['model']==name and float(r['temperature'])==temp), key=lambda r: r['title'])
        assert len(d) == 60; return np.array([float(r[col]) for r in d])
    n = 60*256; assert not sums('base','kl_sum').any()
    ref = sums('chat','kl_sum'); idx = np.random.default_rng(717).integers(0, 60, (4000, 60))
    temps = {float(r['temperature']) for r in rows if r['split']=='validation'}
    temp = min(temps, key=lambda t: sums('chat','nll_sum',t,'validation').sum())
    assert temp == min(temps, key=lambda t: sums('chat','kl_sum',t,'validation').sum())
    temp_gain = 1 - sums('chat','kl_sum',temp).sum()/ref.sum()

    act = defaultdict(float)  # pooled over hidden states after the first adapted block (index >= 12)
    for r in csv.DictReader((OUT/'internals.tsv').open(), delimiter='\t'):
        if r['kind'] == 'activation' and int(r['where']) >= 12: act[r['model']] += float(r['value'])

    curve = []
    with (RESULTS/'wikitext-cost-curve.tsv').open('w') as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n')
        w.writerow(['step','train_targets','rtx3090_hours','kl_gap_closed','lo95','hi95','kl','nll','perplexity','activation_gap_closed'])
        for step, tokens in timing:
            name = f's{step}' if step else 'chat'; kl = sums(name,'kl_sum'); nll = sums(name,'nll_sum').sum()/n
            y = 1-kl.sum()/ref.sum(); lo, hi = np.quantile(1-kl[idx].sum(1)/ref[idx].sum(1), [.025,.975])
            a = 1-act[name]/act['chat']; h = tokens/RATE_3090/3600
            curve.append((tokens/1e6, y, lo, hi, np.exp(nll), a))
            w.writerow([step, tokens, f'{h:.4f}', y, lo, hi, kl.sum()/n, nll, np.exp(nll), a])
    x, y, lo, hi, ppl, a = np.array(curve).T
    print(f'Endpoint {x[-1]:.1f}M: KL gap closed {y[-1]:.2%}; temperature {temp:g} alone {temp_gain:.2%}; activations {a[-1]:.2%} (peak {a.max():.2%} at {x[a.argmax()]:.1f}M)')

    m = x <= 10.01; ceiling, f10 = sigmoid_fit(x[m], y[m])
    print(f'Sigmoid fitted to <=10M: ceiling {ceiling:.1%}; errors on later checkpoints (pp):', np.round(100*(f10(x[~m])-y[~m]), 1))
    for target in [.25, .50, .75]:
        hits = np.flatnonzero(y >= target)
        if len(hits):
            j = hits[0]; est = np.interp(target, y[j-1:j+1], x[j-1:j+1])
            print(f'{target:.0%}: measured between {x[j-1]:.1f}M and {x[j]:.1f}M; ~{est:.1f}M targets, ~{est*1e6/RATE_3090/3600:.1f} RTX 3090 h')
        else:
            print(f'{target:.0%}: not reached by {x[-1]:.0f}M; no cost estimate.')

    teal, gray, ink = '#00645f', '#59646b', '#728087'
    fig, (ax, pax, aax) = plt.subplots(3, 1, figsize=(8.8, 9.6), sharex=True, height_ratios=[1.6, 1, 1], layout='constrained')
    def style(axis):
        axis.grid(axis='y', color='#d4dce0', linewidth=.7); axis.set_axisbelow(True); axis.spines[['right','top']].set_visible(False)
    ax.fill_between(x, lo, hi, color=teal, alpha=.14, linewidth=0); ax.plot(x, y, 'o-', ms=4.5, lw=2.2, color=teal)
    ax.axhline(temp_gain, color=gray, linestyle=(0,(4,3)), linewidth=1.3); ax.axhline(0, color=ink, linewidth=.8)
    ax.annotate(f'Temperature-only Chat ({temp:g}): {temp_gain:.0%}', (21, temp_gain), xytext=(0,4), textcoords='offset points', color=gray, fontsize=9.5, va='bottom')
    ax.annotate(f'{y[-1]:.0%}', (x[-1], y[-1]), xytext=(8,0), textcoords='offset points', color=teal, fontsize=12, fontweight='bold', va='center')
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0)); ax.set_ylim(-.03, .75); ax.set_ylabel('KL gap to Base closed'); style(ax)
    top = ax.twiny(); top.set_xlim(-1, 44); ht = np.arange(0, 7.1, 1)
    top.set_xticks(ht*3600*RATE_3090/1e6, [f'{v:g}' for v in ht]); top.set_xlabel(f'Training hours on one RTX 3090 (at its measured {RATE_3090:,.0f} tokens/s)')
    top.spines[['right','left','bottom']].set_visible(False); top.tick_params(axis='x', colors=gray)

    pb = np.exp(sums('base','nll_sum').sum()/n); pt = np.exp(sums('chat','nll_sum',temp).sum()/n)
    pax.plot(x, ppl, 'o-', ms=4, lw=2, color=teal); pax.annotate(f'{ppl[-1]:.1f}', (x[-1], ppl[-1]), xytext=(8,0), textcoords='offset points', color=teal, fontsize=11, fontweight='bold', va='center')
    for v, lab, ls in [(pb, f'Base {pb:.1f}', '-'), (pt, f'Chat, temperature {temp:g}: {pt:.1f}', (0,(4,3)))]:
        pax.axhline(v, color=gray, linestyle=ls, linewidth=1.1); pax.annotate(lab, (21, v), xytext=(0,4), textcoords='offset points', color=gray, fontsize=9.5, va='bottom')
    pax.annotate(f'Chat {ppl[0]:.1f}', (x[0], ppl[0]), xytext=(4,6), textcoords='offset points', color=gray, fontsize=9.5, va='bottom')
    pax.set_ylim(pb-1.2, ppl[0]+1.8); pax.set_ylabel('Perplexity \u2193'); style(pax)

    aax.plot(x, a, 'o-', ms=4, lw=2, color=teal); aax.axhline(0, color=ink, linewidth=.8)
    aax.annotate('temperature change: 0 by construction', (21, 0), xytext=(0,4), textcoords='offset points', color=gray, fontsize=9.5, va='bottom')
    aax.annotate(f'{a[-1]:.0%}', (x[-1], a[-1]), xytext=(8,0), textcoords='offset points', color=teal, fontsize=11, fontweight='bold', va='center')
    aax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0)); aax.set_ylim(-.03, .3)
    aax.set_ylabel('Hidden-state gap\nto Base closed'); aax.set_xlabel('FineWeb training targets (millions)'); style(aax)
    aax.set_xlim(-1, 44)
    fig.suptitle('How much training moves Qwen3-4B back toward Base?', ha='left', x=.035, fontsize=16, fontweight='bold')
    fig.savefig(RESULTS/'wikitext-cost-curve.png', dpi=175); plt.close(fig)
    print(RESULTS/'wikitext-cost-curve.tsv', RESULTS/'wikitext-cost-curve.png')


if __name__ == '__main__':
    main()
