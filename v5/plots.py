import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .protocol import OUTPUT,MAIN

def plots(health,pilot):
    scaling=pd.read_csv(OUTPUT/'scaling_summary.csv');fig,axes=plt.subplots(2,2,figsize=(13,9))
    for ax,name in zip(axes.flat,scaling.dataset.unique()):
        g=scaling[scaling.dataset.eq(name)&scaling.request_type.eq('single')]
        for (strategy,method,mode),part in g.groupby(['strategy','method','timing_mode']):
            if mode=='UPDATE+LABEL' and strategy=='NONPRIVATE':continue
            column='mean_ms' if strategy=='RANDOM' else 'median_ms';description='mean' if strategy=='RANDOM' else 'median'
            ax.loglog(part.n_train,part[column],'o-' if mode=='UPDATE' else 's--',label=f'{strategy} {method} {mode} ({description})')
        ax.set(title=name,xlabel='TRAIN rows',ylabel='Single-request latency (ms)');ax.grid(alpha=.2);ax.legend(fontsize=6)
    fig.tight_layout();fig.savefig(OUTPUT/'scaling_v5.png',dpi=180);plt.close(fig)
    capacity=pd.read_csv(OUTPUT/'capacity_law.csv');fig,ax=plt.subplots(figsize=(9,5));markers=['o','s','^','v','D','P','X','*','h']
    for j,(name,g) in enumerate(capacity.groupby('dataset')):
        for version,part in g.groupby('version'):
            ax.scatter(part.samples_per_anchor,part.excess_auc_vs_fresh,marker=markers[j%len(markers)],facecolors='none' if version=='v2' else f'C{j%10}',edgecolors=f'C{j%10}',label=name if version!='v2' and version==g.version.iloc[0] else None)
    ax.set(xscale='log',xlabel='Samples per anchor (n_train / m)',ylabel='NO-UNLEARN excess AUC vs own FRESH',title='Capacity law (hollow markers: v2, excluded from correlation)');ax.axhline(0,color='grey',lw=.7);ax.legend(fontsize=7);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUTPUT/'capacity_law.png',dpi=180);plt.close(fig)
    utility=health[health.study.eq('main')&health.pipeline.eq('MVAG')];specs=[('NONPRIVATE','PUBLIC',5),('PUBLIC','PUBLIC',5),('RANDOM','DI',20),('RANDOM','PUBLIC',20)];labels=['NONPRIVATE + PUBLIC-PREP','PUBLIC','RANDOM + DI (20c)','RANDOM + PUBLIC-PREP (20c)']
    fig,ax=plt.subplots(figsize=(13,5));x=np.arange(len(MAIN));width=.2
    for j,(strategy,prep,multiple) in enumerate(specs):
        means=utility[utility.strategy.eq(strategy)&utility.prep.eq(prep)&utility.multiple.eq(multiple)].groupby('dataset').acc.mean().reindex(MAIN)
        ax.bar(x+(j-1.5)*width,means,width,label=labels[j])
    ax.set_xticks(x,MAIN,rotation=25,ha='right');ax.set(ylabel='ACC',title='Base utility: seed means');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(OUTPUT/'utility.png',dpi=180);plt.close(fig)
    selected=pilot[pilot.study.eq('main')&pilot.attack.eq('selected')&pilot.headline&pilot.calibrated]
    g=selected.groupby(['strategy','prep','multiple','method']).tpr_at_1fpr.mean();fig,ax=plt.subplots(figsize=(13,5));ax.bar(np.arange(len(g)),g.values)
    ax.set_xticks(np.arange(len(g)),[f'{a}+{b}, {c}c\n{d}' for a,b,c,d in g.index],rotation=65,ha='right',fontsize=7);ax.set(ylabel='Selected TPR at 1% FPR',title='Random 5%/10%, calibrated cells')
    fig.tight_layout();fig.savefig(OUTPUT/'selected_tpr.png',dpi=180);plt.close(fig)
