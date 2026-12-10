"""Render the fixed 40M weak-L2 checkpoint trajectory from the archived scores."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

results = Path(__file__).resolve().parents[2]/'docs/results'
a = np.genfromtxt(results/'olmo-scores/fixed40m-r004-curve.tsv', delimiter='\t', names=True)
x = np.r_[0, a['targets']/1e6]
fig, axes = plt.subplots(3, 1, figsize=(8, 6.7), sharex=True, layout='constrained')
fig.suptitle('OLMo 3 7B · 40M targets with weak L2', fontsize=16)
for ax, title, field, start in zip(axes,
    ['Mixed-source text · KL to Base (lower is closer)', 'Mixed-source text · NLL (nats/token, lower is better)',
     'Chat · first-token KL gap closed (%, higher is closer)'], ['mix_kl','mix_nll','chat_kl_gap'],
    [0.8875521489, 3.2211625065, 0], strict=True):
    y = np.r_[start, a[field]] * (100 if field=='chat_kl_gap' else 1)
    ax.plot(x,y,'o-',color='#116983',lw=2,ms=5)
    ax.set_title(title,loc='left',fontsize=11); ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.25)
axes[-1].set(xticks=range(0,41,4),xlabel='Training targets (millions); 0 = Instruct')
fig.savefig(results/'olmo-fixed40m-r004.png', dpi=150)
