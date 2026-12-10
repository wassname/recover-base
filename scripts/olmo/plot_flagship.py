"""Compare the old collapsing 40M run against the deduplicated 32-row diagonal K-FAC flagship and its matched zero-K-FAC control."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).resolve().parents[2] / 'docs/results'
SCORES = RESULTS / 'olmo-scores'


def load(name):
    return np.genfromtxt(SCORES / name, delimiter='\t', names=True, dtype=None, encoding='utf-8')


def main():
    old40 = load('fixed40m-r004-curve.tsv')
    m16 = load('moonshot16m-curve.tsv')
    flag40 = load('flagship40m-dedup-kfac008-curve.tsv')
    nokfac16 = load('dedup16m-nokfac-curve.tsv')

    fig, axes = plt.subplots(3, 1, figsize=(9.0, 8.2), sharex=True, layout='constrained')
    fig.suptitle('OLMo 3 7B base recovery: clean data + 32-row cosine breaks the 4M collapse', fontsize=13.5, fontweight='bold')

    series = [
        (flag40, 'Flagship 40M (dedup Table-4 + 32-row + diag K-FAC r=0.08)', dict(color='#0b6e84', lw=2.4, marker='o', ms=5.5, zorder=4)),
        (nokfac16, 'Matched no-K-FAC 16M (dedup Table-4 + 32-row, r=0)', dict(color='#d97706', lw=2.0, ls='--', marker='s', mfc='none', ms=6.5, mew=1.6, zorder=5)),
        (m16, '16M pre-dedup (13.3% dup + 32-row + diag K-FAC r=0.04)', dict(color='#64748b', lw=1.7, ls='-.', marker='^', ms=5.0, zorder=3)),
        (old40, 'Prior 40M (13.3% dup + 4-row + Hoyer + L2 r=0.04)', dict(color='#b91c1c', lw=1.6, ls=':', marker='x', ms=5.5, zorder=2)),
    ]

    panels = [
        ('mix_kl_gap', 'Mixed-source next-token KL gap closed (%, 1,000 docs across 6 stage-1 sources)', None, (0, 62)),
        ('wiki_kl_gap', 'WikiText test next-token KL gap closed (%)', (63.0, 'Released base (main): 63.0%'), (0, 68)),
        ('wiki_hidden_gap', 'WikiText test hidden-state gap closed (%)', (33.0, 'Released base (main): 33.0%'), (0, 37)),
    ]

    for idx, (ax, (col, title, ref, ylim)) in enumerate(zip(axes, panels, strict=True)):
        for data, label, style in series:
            x = np.r_[0.0, data['targets'] / 1e6]
            y = np.r_[0.0, data[col] * 100.0]
            ax.plot(x, y, label=label if idx == 0 else None, **style)
        # Direct end-point callouts on Flagship 40M and Prior 40M.
        y_f = flag40[col][-1] * 100.0
        y_o = old40[col][-1] * 100.0
        ax.annotate(f'{y_f:.1f}%', xy=(40.0, y_f), xytext=(40.7, y_f), va='center', fontsize=9.5, fontweight='bold', color='#0b6e84')
        ax.annotate(f'{y_o:.1f}%', xy=(40.0, y_o), xytext=(40.7, y_o), va='center', fontsize=9.0, color='#b91c1c')
        if ref is not None:
            rv, rlabel = ref
            ax.axhline(rv, color='#475569', lw=1.0, ls='--', alpha=0.6)
            ax.text(0.4, rv + 1.0, rlabel, fontsize=8.5, color='#475569', va='bottom')
        ax.set_title(title, loc='left', fontsize=10.5)
        ax.set_ylim(*ylim)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=0.22)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=2, frameon=False, fontsize=8.8)
    axes[-1].set(xlim=(-0.5, 43.8), xticks=range(0, 41, 4), xlabel='Training targets (millions); 0 = Instruct, 100% = stage-1 Base')
    out = RESULTS / 'olmo-flagship40m-comparison.png'
    fig.savefig(out, dpi=150)
    print(f'Saved {out}')


if __name__ == '__main__':
    main()
