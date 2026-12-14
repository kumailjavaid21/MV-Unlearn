import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from .protocol import ROOT,OUTPUT

def cells(frame,version,protocol,attack):
    frame=frame.copy()
    if 'attack' in frame:frame=frame[frame.attack.eq(attack)]
    # V2 names the same random-record setting "sample_random". Retain those
    # reference cells while excluding its view/adversarial experiments.
    if 'setting' in frame:frame=frame[frame.setting.isin(['random','sample_random'])]
    frame=frame[frame.rate.isin([.05,.1])&frame.method.isin(['FRESH-RETRAIN','NO-UNLEARN'])]
    if 'n_anchors' not in frame:frame['n_anchors']=np.minimum(200,frame.n_train//5)
    rows=[]
    for (name,m),g in frame.groupby(['dataset','n_anchors']):
        fresh=g[g.method.eq('FRESH-RETRAIN')];no=g[g.method.eq('NO-UNLEARN')]
        if fresh.empty or no.empty:continue
        paired=['dataset','seed','rate','n_anchors'];joined=no.merge(fresh[paired+['lira_auc','tpr_at_1fpr']],on=paired,suffixes=('_no','_fresh'))
        if joined.empty:continue
        a=float(joined.lira_auc_no.mean());b=float(joined.lira_auc_fresh.mean());t=float(joined.tpr_at_1fpr_no.mean());f=float(joined.tpr_at_1fpr_fresh.mean())
        components='; '.join(f'{name}:{count}' for name,count in no.selected_attack.value_counts().items()) if 'selected_attack' in no else attack
        rows.append(dict(dataset=name,n_anchors=m,n_train=float(no.n_train.mean()),samples_per_anchor=float((no.n_train/no.n_anchors).mean()),
            version=version,protocol=protocol,attack=attack,attack_components=components,no_auc=a,fresh_auc=b,excess_auc_vs_fresh=float((joined.lira_auc_no-joined.lira_auc_fresh).mean()),
            no_tpr_at_1fpr=t,fresh_tpr_at_1fpr=f,tpr_ratio=t/f if f>0 else np.inf if t>0 else np.nan,n_paired_cells=len(joined)))
    return rows

def run_capacity():
    rows=[];v3=pd.read_csv(ROOT/'results/v3/pilot_results.csv',low_memory=False)
    rows+=cells(v3[v3.strategy.eq('NONPRIVATE')],'v3_main','PUBLIC-PREP KMeans, 5c','full')
    capacity=pd.read_csv(ROOT/'results/v3/capacity.csv',low_memory=False)
    capacity=capacity[capacity.model.eq('MVAG')]
    rows+=cells(capacity,'v3_capacity','PUBLIC-PREP KMeans capacity sweep','full')
    v4=pd.read_csv(ROOT/'results/v4/pilot_results.csv',low_memory=False)
    rows+=cells(v4[v4.study.eq('main')&v4.strategy.eq('NONPRIVATE')],'v4_main','PUBLIC-PREP KMeans, 5c','selected')
    v2=pd.read_csv(ROOT/'results/v2/pilot_results.csv',low_memory=False)
    legacy=cells(v2[v2.model.eq('MVAG')],'v2','v2 preprocessing/split/anchor protocol','v2_original_LiRA')
    if not legacy:raise ValueError('V2 MVAG capacity references are missing')
    rows+=legacy
    result=pd.DataFrame(rows)
    # Capacity sweep may include m=5c already present in main. Preserve provenance,
    # pool duplicate v3 dataset/m cells once for the pre-registered correlation.
    result['correlation_eligible']=result.version.ne('v2')
    eligible=result[result.correlation_eligible].copy();eligible['family']=eligible.version.str[:2]
    pooled=eligible.groupby(['family','dataset','n_anchors']).agg(samples_per_anchor=('samples_per_anchor','mean'),excess_auc_vs_fresh=('excess_auc_vs_fresh','mean')).reset_index()
    rho,p=spearmanr(np.log(pooled.samples_per_anchor),pooled.excess_auc_vs_fresh)
    result.to_csv(OUTPUT/'capacity_law.csv',index=False);pooled.to_csv(OUTPUT/'capacity_law_cells.csv',index=False)
    summary=pd.DataFrame([dict(spearman_rho=float(rho),p_value=float(p),n_cells=len(pooled),passed=bool(rho<=-.5),
        pooling='Unique version-family/dataset/m; duplicate v3 main/sweep cells averaged, v2 excluded')]);summary.to_csv(OUTPUT/'capacity_law_correlation.csv',index=False)
    print('Capacity-law correlation:\n'+summary.to_string(index=False),flush=True);return summary
