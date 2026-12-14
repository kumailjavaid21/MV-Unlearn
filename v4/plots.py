import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .protocol import OUTPUT

def plots(health,pilot):
    scale=pd.read_csv(OUTPUT/'scaling_summary.csv');names=scale.dataset.unique()
    fig,axes=plt.subplots(1,len(names),figsize=(6*len(names),4),squeeze=False)
    for ax,name in zip(axes[0],names):
        for (strategy,method),g in scale[scale.dataset.eq(name)&scale.request_type.eq('single')].groupby(['strategy','method']):
            ax.loglog(g.n_train,g.latency_ms,'o-',label=strategy+' '+method)
        ax.set(title=name,xlabel='TRAIN rows',ylabel='Median single-request latency (ms)');ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(OUTPUT/'scaling_v4.png',dpi=180);plt.close(fig)
    fraction=pd.read_csv(OUTPUT/'public_fraction.csv');names=fraction.dataset.unique()
    fig,axes=plt.subplots(1,len(names),figsize=(6*len(names),4),squeeze=False)
    for ax,name in zip(axes[0],names):
        for (strategy,rho),g in fraction[fraction.dataset.eq(name)&fraction.status.eq('complete')].groupby(['strategy','rho']):
            mean=g.groupby('public_fraction').acc.mean();label=strategy+(f' rho={rho:g}' if rho else '')
            ax.plot(mean.index,mean.values,'o-',label=label)
        ax.set(title=name,xlabel='PUBLIC fraction of all rows',ylabel='ACC');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(OUTPUT/'public_fraction.png',dpi=180);plt.close(fig)
    main=health[health.study.eq('main')&health.status.eq('complete')];names=main.dataset.unique()
    nrows=int(np.ceil(len(names)/3));fig,axes=plt.subplots(nrows,3,figsize=(13,3.5*nrows),squeeze=False)
    for ax,name in zip(axes.flat,names):
        g=main[main.dataset.eq(name)];dp=g[g.strategy.eq('DP-REFINE')].groupby('epsilon').acc.mean()
        ax.plot(dp.index,dp.values,'o-',color='tab:blue',label='DP-REFINE')
        for strategy,color,style in [('PUBLIC','tab:orange','--'),('NONPRIVATE','black',':')]:
            ax.axhline(g[g.strategy.eq(strategy)].acc.mean(),ls=style,color=color,label=strategy)
        ax.set(title=name,xlabel='epsilon (delta=1e-5)',ylabel='ACC');ax.legend(fontsize=7)
    for ax in list(axes.flat)[len(names):]:ax.set_visible(False)
    fig.suptitle('Main comparison: PUBLIC fraction 20%, up to 50 dimensions per view')
    fig.tight_layout();fig.savefig(OUTPUT/'utility_privacy.png',dpi=180);plt.close(fig)
    selected=pilot[pilot.study.eq('main')&pilot.attack.eq('selected')&pilot.headline&pilot.calibrated]
    g=selected.groupby(['strategy','rho','method']).tpr_at_1fpr.mean()
    fig,ax=plt.subplots(figsize=(12,5));ax.bar(np.arange(len(g)),g.values)
    ax.set_xticks(np.arange(len(g)),[f'{s} {r:g}\n{m}' for s,r,m in g.index],rotation=75,ha='right',fontsize=7)
    ax.set(ylabel='Selected TPR at 1% FPR',title='Main comparison, random 5%/10%, calibrated cells')
    fig.tight_layout();fig.savefig(OUTPUT/'selected_tpr.png',dpi=180);plt.close(fig)
