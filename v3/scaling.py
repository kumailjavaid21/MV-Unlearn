from concurrent.futures import ProcessPoolExecutor
import pickle
import time
import numpy as np
import pandas as pd
from .protocol import OUTPUT,prepare
from .anchors import key,public_seed
from .factory import build,matched_np,update

def scaling_job(seed):
    ctx=prepare('MNIST-10k',seed); directory=OUTPUT/'jobs'/f'MNIST-10k_{seed}'
    path=directory/'scaling_rows.csv'
    if path.exists():return str(path)
    order=np.random.default_rng(public_seed(seed,'scaling_subsets')).permutation(len(ctx['train'][0]))
    records=[]
    for n in (1000,2000,4000,6000):
        train=[x[order[:n]] for x in ctx['train']]
        deleted=np.sort(np.random.default_rng(public_seed(seed,'scaling_delete')).permutation(n)[:round(.05*n)])
        keep=np.ones(n,bool); keep[deleted]=False; retained=[x[keep] for x in train]
        local=dict(ctx,n_anchors=5*ctx['n_clusters'])
        original=build(local,train,'NONPRIVATE',scope=('scaling',n,'target'))
        t=time.perf_counter(); matched=matched_np(local,original,train,deleted); matched_seconds=time.perf_counter()-t
        t=time.perf_counter(); fresh=build(local,retained,'NONPRIVATE',fit_seed=public_seed(seed,'scale_fresh',n),scope=('scaling',n,'fresh'))
        fresh_seconds=time.perf_counter()-t
        t=time.perf_counter(); anchor,trigger,_=update(local,original,train,deleted,'ANCHOR-DOWNDATE',scope=('scaling',n,'delete'))
        anchor_seconds=time.perf_counter()-t
        entries=[('NONPRIVATE',0.,0.,'MATCHED-RETRAIN',matched_seconds,False,matched),
                 ('NONPRIVATE',0.,0.,'FRESH-RETRAIN',fresh_seconds,False,fresh),
                 ('NONPRIVATE',0.,0.,'ANCHOR-DOWNDATE',anchor_seconds,False,anchor)]
        for strategy,rho,g in [('PUBLIC',0.,0.),('DP',1.,0.),('Q',0.,.1),('Q',0.,.3)]:
            original=build(local,train,strategy,rho,g,scope=('scaling',n,'target'))
            t=time.perf_counter(); own_fresh=build(local,retained,strategy,rho,g,public_seed(seed,'scale_fresh',n),scope=('scaling',n,'fresh'))
            own_seconds=time.perf_counter()-t
            method='Q-DELETE' if strategy=='Q' else 'ROW-DELETE'
            t=time.perf_counter(); updated,trigger,_=update(local,original,train,deleted,method,scope=('scaling',n,'delete'))
            seconds=time.perf_counter()-t
            entries.append((strategy,rho,g,method,seconds,trigger,updated))
            updated.own_fresh_seconds_=own_seconds
        for strategy,rho,g,method,seconds,trigger,model in entries:
            own=getattr(model,'own_fresh_seconds_',fresh_seconds)
            records.append(dict(dataset='MNIST-10k',seed=seed,n_train=n,n_anchors=5*ctx['n_clusters'],strategy=strategy,rho=rho,g_scale=g,
                method=method,seconds=seconds,latency_ms=seconds*1000,speedup_vs_np_matched=matched_seconds/seconds,
                speedup_vs_own_fresh=own/seconds,np_matched_seconds=matched_seconds,trigger_rate=float(trigger),
                converged=model.converged_,iterations=model.n_iter_,**model.profile_))
        print(f'v3 scaling seed={seed} n={n} complete',flush=True)
    pd.DataFrame(records).to_csv(path,index=False)
    return str(path)

def run_scaling():
    with ProcessPoolExecutor(max_workers=4) as ex:paths=list(ex.map(scaling_job,range(3)))
    frame=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
    assert len(frame)==84
    frame.to_csv(OUTPUT/'scaling.csv',index=False)
    (OUTPUT/'SCALING.md').write_text('## Scaling\n\nMNIST-10k, seeds 0–2, nested TRAIN subsets of 1000/2000/4000/6000; 5% random deletion; fixed m=5c=50. PUBLIC preprocessing is frozen. PUBLIC and DP rho=1 use ROW-DELETE; both Q grid scales are included. Timings include all algorithm work and use the same fixed spectral seed. Scaling is timing-only and does not fit new attack calibrations.\n',encoding='utf-8')
