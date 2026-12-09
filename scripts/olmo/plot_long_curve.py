"""Plot measured recovery after 4M targets. Pass the local long-run output directory as argv[1]."""
import csv
from pathlib import Path
import re
import sys

import matplotlib.pyplot as plt
import numpy as np

run = Path(sys.argv[1]); out = Path('docs/results/olmo-long-recovery.png')
curve = np.genfromtxt(run/'curve.tsv', names=True, delimiter='\t'); x = curve['targets']/1e6
monitor = np.loadtxt(run/'monitor.tsv'); monitor = monitor[monitor[:,1]>=curve['targets'][0]]; xm = monitor[:,1]/1e6
ref = float(re.search(r'Monitor at 0: Instruct KL to Base ([\d.]+)', (run/'run.md').read_text())[1])
per_q = []
for n in curve['targets'].astype(int):
    with (run/f'chat-at-{n}'/'chat-kl.tsv').open() as f: rows = list(csv.DictReader(f, delimiter='\t'))
    def values(name): return {r['question']:float(r['kl_base_model']) for r in rows if r['model']==name}
    base_gap, model_gap = values('Instruct'), values(f'Mixed full ({n:,})'); q = sorted(base_gap)
    assert len(q)==24 and base_gap.keys()==model_gap.keys()
    per_q.append(([base_gap[k] for k in q],[model_gap[k] for k in q]))
raw=np.array(per_q); ix=np.random.default_rng(717).integers(0,24,(10000,24)); boot=100*(1-raw[:,1,ix].sum(-1)/raw[:,0,ix].sum(-1)); lo,hi=np.quantile(boot,[.025,.975],axis=1)
assert np.allclose(1-raw[:,1].sum(-1)/raw[:,0].sum(-1),curve['chat_kl_gap'])
print('Paired 8M–16M gap-closed change (points), 2.5/50/97.5%:',np.quantile(boot[3]-boot[1],[.025,.5,.975]))
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#aab4be','text.color':'#243442','axes.labelcolor':'#243442','xtick.color':'#46545e','ytick.color':'#46545e'})
fig,axes=plt.subplots(2,2,figsize=(10,6.4),sharex=True); fig.subplots_adjust(left=.075,right=.975,top=.84,bottom=.14,wspace=.23,hspace=.54)
fig.suptitle('What changed after 4M training targets?',ha='left',x=.075,y=.98,fontsize=19,weight='semibold');fig.text(.075,.906,'OLMo 3 7B  ·  one training run  ·  markers are scored checkpoints; lines are not fitted trends',fontsize=11)
blue='#006c87'; gray='#91a2ab'; rust='#a04931'
for ax in axes.flat:
    ax.set(xlim=(3.7,16.45),xticks=[4,8,12,16]);ax.tick_params(axis='both',length=0,pad=5);ax.grid(axis='y',color='#e2e7e8',lw=.75);ax.set_axisbelow(True)
def title(ax,s): ax.set_title(s,loc='left',fontsize=13,pad=8,weight='semibold')
a,b,c,d=axes.flat
y=curve['wiki_kl_gap']*100;title(a,'WikiText · KL gap closed (%)');a.plot(xm,100*(1-monitor[:,2]/ref),color=gray,lw=1.5,label='Validation (10 windows)');a.plot(x,y,'o-',color=blue,lw=2,label='Test');a.axhline(45,color=rust,ls='--',lw=1);a.set(ylim=(44,57.5),yticks=[45,50,55]);a.legend(loc='lower left',bbox_to_anchor=(.02,.14),frameon=False,fontsize=9);a.text(4.1,45.3,'stop below 45%',color=rust,fontsize=9)
y=curve['chat_kl_gap']*100;title(b,'Chat · first-token KL gap closed (%)');b.errorbar(x,y,yerr=[y-lo,hi-y],fmt='o-',color=blue,lw=2,elinewidth=1,capsize=4);b.set(ylim=(min(lo)-4,max(hi)+5),yticks=[20,40,60,80]);
title(c,'Dolma · held-out loss (nats/token)');c.plot(xm,monitor[:,6],color=blue,lw=1.4);c.scatter(x,curve['dolma_nll'],color=blue,s=33);c.axhline(2.75,color=rust,ls='--',lw=1);c.text(4.1,2.752,'stop at 2.75',color=rust,fontsize=9);c.set(ylim=(2.666,2.773),yticks=[2.68,2.70,2.72,2.74,2.76]);
title(d,'Weight direction · gap closed (%)');d.plot(x,curve['direction_progress']*100,'o-',lw=2,color=blue);d.axhline(0,color=gray,lw=1,ls='--');d.set(ylim=(-.5,.65),yticks=[-.4,-.2,0,.2,.4,.6]);
for ax in [c,d]:ax.set_xlabel('Training targets (millions)')
fig.text(.075,.037,'Chat bars: 95% paired bootstrap over the same 24 questions; not variation across training seeds.',fontsize=10)
fig.savefig(out,dpi=155,facecolor='white');print(out)
