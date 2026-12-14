from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np
import pandas as pd

from ..eval.metrics import quality
from ..v6.warm import warm_graph
from ..v6_1.statistics import exact_wilcoxon,hodges_lehmann,holm
from .common import ROOT,OUTPUT,DATASETS,SPECS,prepare,dump_model,load_model
from .reservoir import fit


def tag(multiple):return f'RESERVOIR_{multiple}r_20c'


def target(ctx,multiple):
    path=Path(ctx['directory'])/(tag(multiple)+'.pkl')
    if path.exists():return load_model(path,ctx['train'])
    started=time.perf_counter();model=fit(ctx,multiple);model.fit_update_seconds_=time.perf_counter()-started
    started=time.perf_counter();model.label();model.fit_label_seconds_=time.perf_counter()-started
    dump_model(path,model);return model


def utility_job(task):
    name,seed,prep=task;ctx=prepare(name,seed,prep)
    for multiple in (1,2,5,10):
        path=Path(ctx['directory'])/(tag(multiple)+'_utility.csv')
        if path.exists():continue
        model=target(ctx,multiple);labels=model.label();counts=np.bincount(labels,minlength=ctx['n_clusters'])
        row=dict(dataset=name,seed=seed,strategy='RESERVOIR',prep=prep,r_multiple=multiple,n_anchors=model.m,r=len(model.reservoir_),n_train=len(ctx['truth']),
                 **quality(labels,ctx['truth']),fit_update_seconds=model.fit_update_seconds_,fit_label_seconds=model.fit_label_seconds_,
                 converged=model.graph_.converged_,iterations=model.graph_.n_iter_,occupied_clusters=int((counts>0).sum()),effective_clusters=int((counts>=.01*len(labels)).sum()))
        pd.DataFrame([row]).to_csv(path,index=False);del model
        print(f'v7 utility {name} seed={seed} prep={prep} r={multiple}m complete',flush=True)
    return task


def run_utility():
    with ProcessPoolExecutor(max_workers=4,initializer=warm_graph) as executor:
        list(executor.map(utility_job,[(name,seed,prep) for name in DATASETS for seed in range(10) for prep in ('DI','PUBLIC')]))
    from .common import CACHE
    raw=pd.concat([pd.read_csv(p,float_precision='round_trip') for p in CACHE.glob('jobs/*/RESERVOIR_*_utility.csv')],ignore_index=True)
    assert len(raw)==320 and not raw.duplicated(['dataset','seed','prep','r_multiple']).any()
    raw.to_csv(OUTPUT/'reservoir_utility_seeds.csv',index=False)
    summary=raw.groupby(['dataset','prep','r_multiple','n_anchors','r','n_train']).agg(**{metric+'_'+stat:(metric,stat) for metric in ('acc','nmi','ari') for stat in ('mean','std')},n_seeds=('seed','nunique')).reset_index()
    summary.to_csv(OUTPUT/'reservoir_utility.csv',index=False)
    references=pd.read_csv(ROOT/'results/v6_1/utility_base_fits.csv',float_precision='round_trip')
    references=references[references.multiple.eq(20)&references.dataset.isin(DATASETS)]
    references.to_csv(OUTPUT/'reference_utility_seeds.csv',index=False);rows=[]
    for (dataset,prep,multiple),group in raw.groupby(['dataset','prep','r_multiple']):
        reference=references[references.dataset.eq(dataset)&references.strategy.eq('NONPRIVATE')].set_index('seed')
        for metric in ('acc','nmi','ari'):
            difference=group.set_index('seed')[metric].sort_index()-reference[metric].sort_index()
            test=exact_wilcoxon(difference.to_numpy());interval=hodges_lehmann(difference.to_numpy())
            rows.append(dict(dataset=dataset,prep=prep,r_multiple=multiple,metric=metric,mean_paired_difference=difference.mean(),wilcoxon_p=test['pvalue'],n_pairs=10,**interval))
    tests=pd.DataFrame(rows);tests['holm_p']=np.nan
    for _,group in tests.groupby(['prep','r_multiple','metric']):
        assert len(group)==4;tests.loc[group.index,'holm_p']=holm(group.wilcoxon_p.to_numpy())
    tests.to_csv(OUTPUT/'reservoir_utility_inference.csv',index=False)
    raw[~raw.converged.astype(bool)|raw.occupied_clusters.lt(raw.dataset.map(lambda name:SPECS[name][2]))].to_csv(OUTPUT/'health_failures.csv',index=False)
