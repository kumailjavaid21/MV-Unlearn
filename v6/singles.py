from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import numpy as np
import pandas as pd
from ..v3.anchors import public_seed
from .protocol import OUTPUT,MAIN,prepare,seeds
from .factory import MAIN_SPECS,build,matched,update,label
from .experiment import target,metadata

def single_job(task):
    name,seed,spec=task;path=OUTPUT/'jobs'/f'{name}_{spec.prep}_50_{seed}'/f'singles_{spec.key()}.csv'
    if path.exists():return str(path)
    ctx=prepare(name,seed,spec.prep)
    path=Path(ctx['directory'])/f'singles_{spec.key()}.csv'
    original=target(ctx,spec);n=len(ctx['train'][0]);chosen=np.random.default_rng(public_seed(seed,'v6_main_singles')).choice(n,50,replace=False);records=[]
    methods=['MATCHED-RETRAIN','FRESH-RETRAIN','ANCHOR-DOWNDATE','GRAPH-DOWNDATE','NO-UNLEARN'] if spec.strategy=='NONPRIVATE' else ['FRESH-RETRAIN','ROW-DELETE' if spec.strategy=='PUBLIC' else 'R-DELETE','NO-UNLEARN']
    for j,x in enumerate(chosen):
        deleted=np.array([x]);keep=np.ones(n,bool);keep[x]=False
        for method in methods:
            t=time.perf_counter()
            if method=='FRESH-RETRAIN':model=build(ctx,[a[keep] for a in ctx['train']],spec,('single',j,'fresh'),fit_seed=public_seed(seed,'v6_main_single_fresh',j),m=original.n_anchors)
            elif method=='MATCHED-RETRAIN':model=matched(ctx,original,ctx['train'],deleted,('single',j,'matched'))
            else:model=update(ctx,original,ctx['train'],deleted,method,('single',j,method))
            seconds=time.perf_counter()-t;ls=label(model)
            records.append({**metadata(ctx,spec,'single'),**model.profile_,**dict(method=method,request=j,update_seconds=seconds,label_seconds=ls,seconds=seconds+ls,anchor_hit=x in getattr(original,'anchor_slots_',{}),rows_recomputed=getattr(model,'rows_recomputed_',n-1 if method in ('MATCHED-RETRAIN','FRESH-RETRAIN','ANCHOR-DOWNDATE') else 0),dispatcher_path=getattr(model,'dispatcher_path_','baseline'))})
    pd.DataFrame(records).to_csv(path,index=False)
    print(f'v6 singles {name} seed={seed} {spec.key()} complete',flush=True)
    return str(path)

def run_singles():
    tasks=[(name,seed,spec) for name in MAIN for seed in seeds(name) for spec in MAIN_SPECS]
    from .warm import warm_graph
    with ProcessPoolExecutor(max_workers=4,initializer=warm_graph) as ex:paths=list(ex.map(single_job,tasks))
    pd.concat([pd.read_csv(p) for p in paths],ignore_index=True).to_csv(OUTPUT/'single_requests.csv',index=False)
