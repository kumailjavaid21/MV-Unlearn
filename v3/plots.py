import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .protocol import OUTPUT
from .anchors import epsilon,key

def plot_all(output=OUTPUT):
    health=pd.read_csv(output/'base_health.csv');datasets=list(health.dataset.unique())
    fig,axes=plt.subplots((len(datasets)+1)//2,2,figsize=(13,4*((len(datasets)+1)//2)),constrained_layout=True,squeeze=False)
    for ax,dataset in zip(axes.ravel(),datasets):
        part=health[health.dataset==dataset]
        for rho,g in part[part.strategy=='DP'].groupby('rho'):
            calibrated=g.calibrated.all()
            ax.scatter(epsilon(rho),g.acc.mean(),facecolors='C0' if calibrated else 'none',edgecolors='C0',s=50)
        dp=part[part.strategy=='DP'].groupby('rho').acc.mean()
        ax.plot([epsilon(r) for r in dp.index],dp.values,color='C0',label='DP')
        for strategy,gscale,color in [('NONPRIVATE',0.,'C1'),('PUBLIC',0.,'C2'),('Q',.1,'C3'),('Q',.3,'C4')]:
            g=part[(part.strategy==strategy)&(part.g_scale==gscale)]
            label=key(strategy,0.,gscale)+(' [uncalibrated]' if not g.calibrated.all() else '')
            ax.axhline(g.acc.mean(),label=label,ls='--',color=color)
        ax.set(title=dataset,xlabel='DP epsilon (delta=1e-5)',ylabel='TRAIN ACC',ylim=(0,1));ax.legend(fontsize=7)
    for ax in axes.ravel()[len(datasets):]:ax.set_visible(False)
    fig.suptitle('Utility and privacy; open DP markers denote uncalibrated cells')
    fig.savefig(output/'utility_privacy.png',dpi=150);plt.close(fig)
    head=pd.read_csv(output/'headline_summary.csv')
    tpr_top=min(1.,max(.05,float(head.tpr_at_1fpr.max())*1.25))
    fig,axes=plt.subplots(3,1,figsize=(15,13),constrained_layout=True)
    for ax,strategies in zip(axes,[['NONPRIVATE'],['PUBLIC','DP'],['Q']]):
        subset=head[head.strategy.isin(strategies)].copy()
        labels=[key(r.strategy,r.rho,r.g_scale)+' '+r.method for r in subset.itertuples()]
        x=np.arange(len(subset));bars=ax.bar(x,subset.tpr_at_1fpr.fillna(0))
        for bar,r in zip(bars,subset.itertuples()):
            if r.n_eligible==0:bar.set_hatch('//');ax.text(bar.get_x()+bar.get_width()/2,.01,'UC',ha='center',fontsize=7)
        ax.set(xticks=x,xticklabels=labels,ylabel='FULL-ATTACK TPR at 1% FPR',ylim=(0,tpr_top))
        ax.tick_params(axis='x',rotation=30,labelsize=7)
    fig.suptitle('Calibrated random 5%/10% headline cells only; UC means no calibrated estimate')
    fig.savefig(output/'tpr_at_1fpr.png',dpi=160);plt.close(fig)
    locality=pd.read_csv(output/'locality.csv')
    fig,ax=plt.subplots(figsize=(8,6),constrained_layout=True)
    for dataset,g in locality.groupby('dataset'):
        ax.scatter(g.predicted_unchanged,g.observed_unchanged,label=dataset,alpha=.45,s=20)
    ax.plot([0,1],[0,1],ls='--',color='grey')
    ax.set(xlabel='Predicted unchanged fraction: (1-f_v)^6',ylabel='Observed unchanged per-view row fraction',xlim=(0,1),ylim=(0,1))
    ax.legend(fontsize=8);fig.savefig(output/'locality.png',dpi=160);plt.close(fig)
    if (output/'scaling.csv').exists():
        data=pd.read_csv(output/'scaling.csv');fig,ax=plt.subplots(figsize=(10,6),constrained_layout=True)
        for (s,r,g,m),part in data.groupby(['strategy','rho','g_scale','method']):
            grouped=part.groupby('n_train').speedup_vs_np_matched
            med=grouped.median();lo=grouped.quantile(.25);hi=grouped.quantile(.75)
            ax.plot(med.index,med,label=key(s,r,g)+' '+m,marker='o');ax.fill_between(med.index,lo,hi,alpha=.15)
        ax.set(xlabel='MNIST-10k TRAIN size',ylabel='Speed-up vs NONPRIVATE matched (median/IQR)',yscale='log')
        ax.axhline(10,ls='--',color='grey',label='10x criterion');ax.legend(fontsize=8)
        fig.savefig(output/'scaling.png',dpi=160);plt.close(fig)
    if (output/'stream.csv').exists():
        data=pd.read_csv(output/'stream.csv');fig,axes=plt.subplots(1,2,figsize=(15,6),constrained_layout=True)
        for ax,dataset in zip(axes,['Handwritten','MNIST-10k']):
            part=data[data.dataset==dataset]
            for (s,r,g,m),group in part.groupby(['strategy','rho','g_scale','method']):
                values=group.groupby('request').latency_ms.median();ax.plot(values.index,values,label=key(s,r,g)+' '+m)
            ax.set(title=dataset,xlabel='Deletion request K',ylabel='Median latency (ms)',yscale='log');ax.legend(fontsize=7)
        fig.savefig(output/'stream_latency.png',dpi=160);plt.close(fig)
        fig,ax=plt.subplots(figsize=(8,5),constrained_layout=True)
        k=np.arange(1,51)
        for rho in (.05,.25,1.,4.):ax.plot(k,[epsilon(rho,k=int(i)) for i in k],label=f'rho={rho:g}')
        ax.set(xlabel='Deleted records K',ylabel='epsilon(K), delta=1e-5',yscale='log');ax.legend()
        fig.savefig(output/'stream_epsilon.png',dpi=160);plt.close(fig)
    if (output/'capacity.csv').exists():
        data=pd.read_csv(output/'capacity.csv');ds=list(data.dataset.unique())
        fig,axes=plt.subplots(len(ds),2,figsize=(13,3.5*len(ds)),constrained_layout=True,squeeze=False)
        for i,dataset in enumerate(ds):
            part=data[data.dataset==dataset]
            for j,metric in enumerate(['lira_auc','tpr_at_1fpr']):
                ax=axes[i,j]
                for method,color in [('NO-UNLEARN','C0'),('FRESH-RETRAIN','C1')]:
                    graphs=part[(part.method==method)&part.model.eq('MVAG')]
                    means=graphs.groupby('n_anchors')[metric].mean();ax.plot(means.index,means,color=color,label=method)
                    for n,g in graphs.groupby('n_anchors'):
                        ax.scatter(n,g[metric].mean(),edgecolors=color,facecolors=color if g.calibrated.all() else 'none')
                    fuzzy=part[(part.method==method)&part.model.eq('MVFCM')]
                    if len(fuzzy):ax.scatter(fuzzy.n_anchors.iloc[0],fuzzy[metric].mean(),marker='^',color=color,label=method+' MVFCM')
                ax.set(title=dataset,xlabel='Anchors per view / fuzzy centres',ylabel=metric,ylim=(0,1));ax.legend(fontsize=7)
        fig.suptitle('Capacity: open markers are uncalibrated; triangles use two-feature fuzzy LiRA')
        fig.savefig(output/'capacity.png',dpi=150);plt.close(fig)
