"""Plot measured WikiText recovery and check whether early checkpoints predict later ones."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

OUT = Path('outputs/qwen3-4b-wikitext-curve')
RESULTS = Path('docs/results')


def forecasts(x, y):
    """Compare a local log trend with a gain that approaches an unknown ceiling."""
    slope, intercept = np.polyfit(np.log(x[-3:]), y[-3:], 1)
    tau, power = np.meshgrid(np.geomspace(.05, 100, 200), np.linspace(.25, 3., 100))
    tau, power = tau.ravel(), power.ravel()
    basis = -np.expm1(-(x / tau[:,None])**power[:,None])
    ceiling = np.clip((basis @ y) / np.sum(basis**2,axis=1),0,1)
    best = np.argmin(np.square(ceiling[:,None]*basis-y).sum(axis=1))
    return (lambda a: slope*np.log(a)+intercept,
            lambda a: -ceiling[best]*np.expm1(-(a/tau[best])**power[best]))


def main():
    with (OUT/'scores.tsv').open() as f: rows=list(csv.DictReader(f,delimiter='\t'))
    with (OUT/'replay/timing.tsv').open() as f:
        timing = [(0,0,0.)]+[(int(s),int(t),float(sec)) for s,t,sec in csv.reader(f,delimiter='\t')]
    def records(name,temp=1.,split='test'):
        return sorted((r for r in rows if r['split']==split and r['model']==name and float(r['temperature'])==temp),key=lambda r:r['title'])
    chat=records('chat'); titles=[r['title'] for r in chat]; n=sum(int(r['targets']) for r in chat)
    assert len(set(titles))==len(chat) and n==15360
    def sums(name,col,temp=1.):
        d=records(name,temp); assert [r['title'] for r in d]==titles
        return np.array([float(r[col]) for r in d])
    base_kl=sums('base','kl_sum'); assert not base_kl.any()
    ref=sums('chat','kl_sum'); idx=np.random.default_rng(717).integers(0,len(ref),(4000,len(ref)))
    temps={float(r['temperature']) for r in rows if r['split']=='validation'}
    temp=min(temps,key=lambda t:sum(float(r['kl_sum']) for r in records('chat',t,'validation')))
    temp_nll=min(temps,key=lambda t:sum(float(r['nll_sum']) for r in records('chat',t,'validation')))
    assert temp_nll==temp, 'Base-free (NLL) and Base-KL temperature choices differ; plot both'
    temp_gain=1-sums('chat','kl_sum',temp).sum()/ref.sum()
    file=RESULTS/'wikitext-cost-curve.tsv'; curve=[]
    with file.open('w') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow(['step','train_targets','train_seconds','gap_closed','gap_lo95','gap_hi95','kl','nll'])
        for step,tokens,seconds in timing:
            name=f's{step}' if step else 'chat'; kl=sums(name,'kl_sum'); y=1-kl.sum()/ref.sum()
            lo,hi=np.quantile(1-kl[idx].sum(axis=1)/ref[idx].sum(axis=1),[.025,.975]); curve.append((tokens/1e6,seconds/3600,y,lo,hi))
            w.writerow([step,tokens,seconds,y,lo,hi,kl.sum()/n,sums(name,'nll_sum').sum()/n])
    x,h,y,lo,hi=np.array(curve).T
    original=1-sums('original','kl_sum').sum()/ref.sum()
    print(f'Replay endpoint {y[-1]:.2%}; saved original {original:.2%}. Temperature-only validation optimum T={temp:g}: {temp_gain:.2%}.')
    assert abs(original-y[-1]) <= .01, 'Replay differs by >1 percentage point: investigate before publication.'
    train=(x>0)&(x<4.3); later=x>=4.3; predictors=forecasts(x[train],y[train]); errors=[np.max(np.abs(fn(x[later])-y[later])) for fn in predictors]
    print('Max withheld-checkpoint errors (local log and saturation), pp:',*[round(100*v,2) for v in errors]); predictors=forecasts(x[1:],y[1:]); grid=np.linspace(x[-1],2*x[-1],2001)
    for target in [.10,.25,.50,.75,.90]:
        hits=np.flatnonzero(y>=target)
        if len(hits):
            j=hits[0]; estimate=np.interp(target,y[j-1:j+1],x[j-1:j+1]); hours=np.interp(estimate,x,h)
            print(f'{target:.0%}: observed crossing bracket {x[j-1]:.2f}–{x[j]:.2f}M; interpolation {estimate:.2f}M, {hours:.2f} GPU-h')
        else:
            crosses=[grid[fn(grid)>=target] for fn in predictors]
            if max(errors)<=.03 and all(len(c) for c in crosses) and max(c[0] for c in crosses)/min(c[0] for c in crosses)<=1.25:
                bounds=sorted(c[0] for c in crosses);print(f'{target:.0%}: projection only, {bounds[0]:.2f}–{bounds[-1]:.2f}M; assumes trend continues')
            else:print(f'{target:.0%}: not measured; cost not established.')
    ppl=np.exp([float(sums(f's{s}' if s else 'chat','nll_sum').sum())/n for s,_,_ in timing])
    ppl_base=np.exp(sums('base','nll_sum').sum()/n); ppl_temp=np.exp(sums('chat','nll_sum',temp).sum()/n)
    fig,(ax,pax)=plt.subplots(2,1,figsize=(8.6,7.4),sharex=True,height_ratios=[1.6,1],layout='constrained'); teal='#00645f'; gray='#59646b'
    ax.fill_between(x,lo,hi,color=teal,alpha=.14,linewidth=0)
    ax.axhline(temp_gain,color=gray,linestyle=(0,(4,3)),linewidth=1.3)
    ax.annotate(f'Chat with only its temperature raised to {temp:g}: {temp_gain:.0%}\n(temperature chosen by plain-text loss; no training, no Base)',(.15,temp_gain),xytext=(0,6),textcoords='offset points',color=gray,fontsize=9.5,va='bottom')
    ax.axhline(0,color='#728087',linewidth=.8); ax.plot(x,y,'o-',ms=4.8,lw=2.2,color=teal)
    ax.annotate(f'{y[-1]:.0%}',(x[-1],y[-1]),xytext=(8,4),textcoords='offset points',color=teal,fontsize=12,fontweight='bold')
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0));ax.set_ylim(min(-.025,lo.min()-.02), min(1.03,max(.5,hi.max()+.06)))
    ax.set_xlim(-.2,x[-1]*1.10);ax.set_xticks(np.arange(0,x[-1]+.1,2));
    pax.plot(x,ppl,'o-',ms=4.2,lw=2,color=teal); pax.annotate(f'{ppl[-1]:.1f}',(x[-1],ppl[-1]),xytext=(8,0),textcoords='offset points',color=teal,fontsize=11,fontweight='bold',va='center')
    for v,lab,style in [(ppl_base,f'Base {ppl_base:.1f}','-'),(ppl_temp,f'Chat, temperature {temp:g}: {ppl_temp:.1f}',(0,(4,3)))]:
        pax.axhline(v,color=gray,linestyle=style,linewidth=1.1); pax.annotate(lab,(.15,v),xytext=(0,4),textcoords='offset points',color=gray,fontsize=9.5,va='bottom')
    pax.annotate(f'Chat {ppl[0]:.1f}',(x[0],ppl[0]),xytext=(0,7),textcoords='offset points',color=gray,fontsize=9.5,va='bottom')
    pax.set_ylim(ppl_base-1.5,ppl[0]+1.5); pax.set_ylabel('WikiText perplexity ↓'); pax.set_xlabel('FineWeb training targets (millions)')
    pax.grid(axis='y',color='#d4dce0',linewidth=.7);pax.set_axisbelow(True);pax.spines[['right','top']].set_visible(False)
    ax.set_ylabel('WikiText KL gap to Base closed')
    ax.grid(axis='y',color='#d4dce0',linewidth=.7);ax.set_axisbelow(True);ax.spines[['right','top']].set_visible(False)
    top=ax.twiny();top.set_xlim(ax.get_xlim()); ht=np.arange(0,h[-1]+.001,.25);top.set_xticks(np.interp(ht,h,x),[f'{v:g}' for v in ht]);top.set_xlabel('Measured training hours on one RTX 3090 (excludes setup and scoring)');top.spines[['right','left','bottom']].set_visible(False);top.tick_params(axis='x',colors=gray)
    fig.suptitle('How much training moves Qwen3-4B back toward Base?',ha='left',x=.035,fontsize=17,fontweight='bold');fig.savefig(RESULTS/'wikitext-cost-curve.png',dpi=175);plt.close(fig)
    print(file,RESULTS/'wikitext-cost-curve.png')


if __name__=='__main__':
    main()
