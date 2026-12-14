from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import numpy as np
import pandas as pd

from ..v3.anchors import public_seed
from ..v6.warm import warm_graph
from ..v6.protocol import SPECS
from .common import OUTPUT,CACHE,DATASETS,prepare,dump_model,load_model
from .study import target,tag
from .references import reference
from .reservoir import fit


def measure(model,ctx,metadata,path):
    if path.exists():return str(path)
    n=len(ctx['truth']);chosen=np.random.default_rng(public_seed(ctx['seed'],'v6_main_singles')).choice(n,50,replace=False)
    batch=np.random.default_rng(public_seed(ctx['seed'],'deletion')).permutation(n)[:max(1,round(.05*n))]
    rows=[]
    for j,deleted in [(j,np.array([index])) for j,index in enumerate(chosen)]+[(50,batch)]:
        started=time.perf_counter();changed=model.delete(deleted);elapsed=time.perf_counter()-started
        rows.append(dict(**metadata,n_train=n,request=j,request_type='single' if j<50 else 'batch_5pct',n_deleted=len(deleted),
                         update_seconds=elapsed,hit=changed.hit_,hit_fraction=getattr(changed,'hit_fraction_',float(changed.hit_)),path=changed.path_,
                         **{key:changed.graph_.profile_[key] for key in ('anchor_seconds','alignment_seconds','row_seconds','fusion_seconds','eigen_seconds','spectral_kmeans_seconds')}))
        del changed
    pd.DataFrame(rows).to_csv(path,index=False);return str(path)


def timing_job(task):
    name,seed,prep,multiple=task;ctx=prepare(name,seed,prep);path=Path(ctx['directory'])/(tag(multiple)+'_timing.csv')
    if path.exists():return str(path)
    model=target(ctx,multiple);metadata=dict(dataset=name,seed=seed,strategy='RESERVOIR',prep=prep,r_multiple=multiple,n_anchors=model.m,r=len(model.reservoir_),method='R-DELETE')
    result=measure(model,ctx,metadata,path)
    print(f'v7 timing {name} seed={seed} {prep} r={multiple}m complete',flush=True);return result


def reference_job(task):
    name,seed,method,prep=task;ctx=prepare(name,seed,prep);path=Path(ctx['directory'])/f'reference_{method}_timing.csv'
    if path.exists():return str(path)
    model=reference(name,seed,method,prep);strategy='NONPRIVATE' if 'RETRAIN' in method else 'PUBLIC' if method=='ROW-DELETE' else 'RANDOM'
    result=measure(model,ctx,dict(dataset=name,seed=seed,strategy=strategy,prep=prep,r_multiple=0,n_anchors=model.m,r=0,method=method),path)
    print(f'v7 reference {name} seed={seed} {method} {prep} complete',flush=True);return result


def scaling_job(task):
    name,seed,prep=task;ctx=prepare(name,seed,prep);directory=Path(ctx['directory']);final=directory/'reservoir_scaling.csv'
    if final.exists():return str(final)
    n_full=len(ctx['truth']);m=min(20*ctx['n_clusters'],400);order=np.random.default_rng(public_seed(seed,'v5_scaling_nested')).permutation(n_full);frames=[]
    for n in sorted(set(n for n in (2000,4000,8000,16000,n_full) if n<=n_full)):
        path=directory/f'reservoir_scaling_m{m}_n{n}.csv'
        if path.exists():frames.append(pd.read_csv(path));continue
        ids=order[:n];actual=dict(ctx,train=[x[ids] for x in ctx['train']],truth=ctx['truth'][ids],train_ids=ctx['train_ids'][ids])
        model_path=directory/f'reservoir_scaling_m{m}_n{n}.pkl'
        if model_path.exists():model=load_model(model_path,actual['train'])
        else:model=fit(actual,5,m=m,scope='scaling');dump_model(model_path,model)
        chosen=np.random.default_rng(public_seed(seed,'v5_scaling_single',n)).choice(n,50,replace=False);rows=[]
        batch=np.random.default_rng(public_seed(seed,'v5_scaling_batch',n)).permutation(n)[:max(1,round(.05*n))]
        for j,deleted in [(j,np.array([index])) for j,index in enumerate(chosen)]+[(50,batch)]:
            started=time.perf_counter();changed=model.delete(deleted);elapsed=time.perf_counter()-started
            rows.append(dict(dataset=name,seed=seed,prep=prep,n_train=n,n_full=n_full,n_anchors=m,r=len(model.reservoir_),r_multiple=5,request=j,
                             request_type='single' if j<50 else 'batch_5pct',update_seconds=elapsed,hit=changed.hit_,path=changed.path_))
            del changed
        frame=pd.DataFrame(rows);frame.to_csv(path,index=False);frames.append(frame);del model
        print(f'v7 scaling {name} seed={seed} {prep} n={n} complete',flush=True)
    pd.concat(frames,ignore_index=True).to_csv(final,index=False);return str(final)


def summarise_timing(frame):
    rows=[]
    keys=['dataset','strategy','prep','r_multiple','n_anchors','method','request_type']
    for values,group in frame.groupby(keys):
        seed_means=group.groupby('seed').update_seconds.mean()
        rows.append(dict(zip(keys,values))|dict(mean_update_ms=1000*group.update_seconds.mean(),seed_mean_sd_ms=1000*seed_means.std(),median_update_ms=1000*group.update_seconds.median(),p99_update_ms=1000*group.update_seconds.quantile(.99),hit_fraction=group.hit.mean(),n_seeds=group.seed.nunique(),n_requests=len(group),paths='; '.join(f'{key}:{count}' for key,count in group.path.value_counts().items())))
    return pd.DataFrame(rows)


def run_timing(manifest):
    # Version 2 fixes new FRESH reference fits to use the private anchor stream.
    # Preserve any preliminary v7 samples intact rather than deleting them.
    if manifest.get('reference_seed_protocol')!=2:
        archive=CACHE/'protocol_archive'/'reference_fresh_public_preliminary'
        for path in CACHE.glob('jobs/*/reference_FRESH-RETRAIN_timing.csv'):
            destination=archive/path.parent.name/path.name
            destination.parent.mkdir(parents=True,exist_ok=True)
            if destination.exists():raise FileExistsError(destination)
            path.rename(destination)
        manifest['reference_seed_protocol']=2
        import json
        (OUTPUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2))
    tasks=[(name,seed,prep,multiple) for name in DATASETS for seed in range(10) for prep in ('DI','PUBLIC') for multiple in (1,2,5,10)]
    with ProcessPoolExecutor(max_workers=4,initializer=warm_graph) as executor:paths=list(executor.map(timing_job,tasks))
    frame=pd.concat([pd.read_csv(path) for path in paths],ignore_index=True);frame.to_csv(OUTPUT/'reservoir_timing.csv',index=False)
    methods=[('MATCHED-RETRAIN','PUBLIC'),('FRESH-RETRAIN','PUBLIC'),('ROW-DELETE','PUBLIC'),('R-DELETE','DI'),('R-DELETE','PUBLIC')]
    with ProcessPoolExecutor(max_workers=4,initializer=warm_graph) as executor:
        refs=list(executor.map(reference_job,[(name,seed,method,prep) for name in DATASETS for seed in range(10) for method,prep in methods]))
    reference_frame=pd.concat([pd.read_csv(path) for path in refs],ignore_index=True);reference_frame.to_csv(OUTPUT/'reference_timing.csv',index=False)
    summarise_timing(pd.concat([frame,reference_frame],ignore_index=True)).to_csv(OUTPUT/'timing_summary.csv',index=False)
    with ProcessPoolExecutor(max_workers=4,initializer=warm_graph) as executor:
        paths=list(executor.map(scaling_job,[(name,seed,prep) for name in ('Reuters','NUS-WIDE-OBJ') for seed in range(10) for prep in ('DI','PUBLIC')]))
    scale=pd.concat([pd.read_csv(path) for path in paths],ignore_index=True);scale.to_csv(OUTPUT/'reservoir_scaling.csv',index=False)
    summary=scale[scale.request_type.eq('single')].groupby(['dataset','prep','n_train','n_anchors','r']).agg(mean_update_ms=('update_seconds',lambda x:1000*x.mean()),hit_fraction=('hit','mean'),n_seeds=('seed','nunique')).reset_index()
    summary.to_csv(OUTPUT/'reservoir_scaling_summary.csv',index=False);rows=[]
    for (name,prep),group in summary.groupby(['dataset','prep']):
        rows.append(dict(dataset=name,prep=prep,mean_update_slope=np.polyfit(np.log(group.n_train),np.log(group.mean_update_ms),1)[0],n_sizes=len(group),n_seeds=int(group.n_seeds.min())))
    pd.DataFrame(rows).to_csv(OUTPUT/'reservoir_scaling_slopes.csv',index=False)
