from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import numpy as np
import pandas as pd
from .protocol import OUTPUT,LARGE,prepare,seeds
from .factory import Spec,build,matched,update
from ..v3.anchors import public_seed

def scaling_job(task):
    name,seed=task;ctx=prepare(name,seed);directory=Path(ctx['directory']);path=directory/'scaling_rows.csv'
    if path.exists():return str(path)
    n_full=len(ctx['train'][0]);sizes=sorted(set(n for n in (2000,4000,8000,n_full) if n<=n_full))
    order=np.random.default_rng(public_seed(seed,'v4_nested_scaling')).permutation(n_full);rows=[]
    for n in sizes:
        train=[x[order[:n]] for x in ctx['train']]
        originals={}
        for spec in (Spec('NONPRIVATE'),Spec('PUBLIC'),Spec('DP-REFINE',1.)):
            originals[spec.strategy]=build(ctx,train,spec,('scaling',n,'target'))
        requests=np.random.default_rng(public_seed(seed,'v4_scaling_requests')).permutation(n)[:20]
        sets=[('single',j,np.array([int(i)])) for j,i in enumerate(requests)]
        sets.append(('batch_1pct',0,np.sort(np.random.default_rng(public_seed(seed,'v4_scaling_batch')).permutation(n)[:round(.01*n)])))
        for request,j,deleted in sets:
            keep=np.ones(n,bool);keep[deleted]=False;retained=[x[keep] for x in train]
            original=originals['NONPRIVATE']
            t=time.perf_counter();mr=matched(ctx,original,train,deleted,('scaling',n,request,j,'matched'));matched_seconds=time.perf_counter()-t
            t=time.perf_counter();fr=build(ctx,retained,Spec('NONPRIVATE'),('scaling',n,request,j,'fresh'),fit_seed=public_seed(seed,'scaling_fresh',n,request,j));fresh_seconds=time.perf_counter()-t
            entries=[('NONPRIVATE','MATCHED-RETRAIN',matched_seconds,mr),('NONPRIVATE','FRESH-RETRAIN',fresh_seconds,fr)]
            for strategy,method in [('PUBLIC','ROW-DELETE'),('DP-REFINE','ROW-DELETE'),('NONPRIVATE','ANCHOR-DOWNDATE')]:
                t=time.perf_counter();model=update(ctx,originals[strategy],train,deleted,method,('scaling',n,request,j,'update'));elapsed=time.perf_counter()-t
                entries.append((strategy,method,elapsed,model))
            for strategy,method,elapsed,model in entries:
                rows.append(dict(dataset=name,seed=seed,n_train=n,n_full=n_full,n_anchors=model.n_anchors,request_type=request,request=j,
                    n_deleted=len(deleted),strategy=strategy,rho=1. if strategy=='DP-REFINE' else 0.,T=1,method=method,
                    seconds=elapsed,latency_ms=elapsed*1000,speedup_vs_matched=matched_seconds/elapsed,speedup_vs_fresh=fresh_seconds/elapsed,
                    np_matched_seconds=matched_seconds,np_fresh_seconds=fresh_seconds,**model.profile_))
        print(f'v4 scaling {name} seed={seed} n={n} complete',flush=True)
    pd.DataFrame(rows).to_csv(path,index=False);return str(path)

def run_scaling(available):
    tasks=[(name,seed) for name in LARGE if name in available for seed in seeds(name)]
    with ProcessPoolExecutor(max_workers=4) as ex:paths=list(ex.map(scaling_job,tasks))
    frame=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
    frame.to_csv(OUTPUT/'scaling_v4.csv',index=False)
    per_seed=frame.groupby(['dataset','seed','n_train','n_full','strategy','method','request_type'],dropna=False)[
        ['seconds','latency_ms','speedup_vs_matched','speedup_vs_fresh']].median().reset_index()
    slopes=[]
    for values,g in per_seed.groupby(['dataset','strategy','method','request_type']):
        med=g.groupby('n_train').latency_ms.median()
        slope=float(np.polyfit(np.log(med.index),np.log(med.values),1)[0]) if len(med)>=2 else np.nan
        slopes.append(dict(zip(['dataset','strategy','method','request_type'],values),slope=slope,n_sizes=len(med)))
    slopes=pd.DataFrame(slopes);slopes.to_csv(OUTPUT/'scaling_slopes.csv',index=False)
    summary=per_seed.groupby(['dataset','n_train','n_full','strategy','method','request_type'])[
        ['latency_ms','speedup_vs_matched','speedup_vs_fresh']].median().reset_index().merge(slopes,on=['dataset','strategy','method','request_type'])
    summary.to_csv(OUTPUT/'scaling_summary.csv',index=False)
    return frame
