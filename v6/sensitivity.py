from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import numpy as np
import pandas as pd
from ..eval.metrics import quality
from ..v3.anchors import public_seed
from .protocol import OUTPUT,prepare,seeds
from .factory import Spec,build,update,matched,label
from .graph import GraphModel

def sensitivity_job(task):
    name,seed=task;rows=[]
    for strategy,prep in [('RANDOM','DI'),('NONPRIVATE','PUBLIC')]:
        ctx=prepare(name,seed,prep);path=Path(ctx['directory'])/f'sensitivity_{strategy}.csv'
        if path.exists():rows.extend(pd.read_csv(path).to_dict('records'));continue
        local=[]
        # One factor at a time around (20c, k=5, dim=50), specified before fits.
        configurations=sorted(set([(m,5,50) for m in (5,10,20,40)]+[(20,k,50) for k in (3,5,10)]+([(20,5,d) for d in (25,50,100)] if prep=='DI' else [])))
        sample_ids={}
        for multiple,k,dim in configurations:
            actual=ctx if dim==50 else prepare(name,seed,prep,dim);spec=Spec(strategy,prep,multiple,k=k)
            t=time.perf_counter();model=build(actual,actual['train'],spec,'sensitivity')
            if strategy=='RANDOM':
                if multiple not in sample_ids:sample_ids[multiple]=model.anchor_ids_.copy()
                elif not np.array_equal(sample_ids[multiple],model.anchor_ids_):
                    ids=sample_ids[multiple];model=GraphModel(actual['n_clusters'],model.seed,[x[ids] for x in actual['train']],anchor_ids=ids,k=k).fit(actual['train']);model.spec_=spec;model.fit_seed_=seed;model.anchor_state_=None;model.m_cap_reason_='same_sample_indices_across_k_and_dim'
            fit_time=time.perf_counter()-t;ls=label(model);timings=[]
            if k==5 and dim==50:
                chosen=np.random.default_rng(public_seed(seed,'v6_sensitivity_single',name)).choice(len(ctx['train'][0]),50,replace=False)
                for j,x in enumerate(chosen):
                    t=time.perf_counter()
                    if strategy=='RANDOM':changed=update(ctx,model,ctx['train'],[int(x)],'R-DELETE',('sensitivity_single',multiple,j))
                    else:changed=matched(ctx,model,ctx['train'],[int(x)],('sensitivity_single',multiple,j))
                    timings.append(time.perf_counter()-t)
            local.append(dict(dataset=name,seed=seed,strategy=strategy,prep=prep,multiple=multiple,n_anchors=model.n_anchors,k=k,dim=dim,design='one_factor_at_a_time',**quality(model.labels_,actual['truth']),fit_update_seconds=fit_time,label_seconds=ls,single_update_mean_seconds=np.mean(timings) if timings else np.nan,single_update_median_seconds=np.median(timings) if timings else np.nan,n_single_requests=len(timings),timing_method='R-DELETE' if strategy=='RANDOM' else 'MATCHED-RETRAIN'))
        pd.DataFrame(local).to_csv(path,index=False);rows.extend(local)
    return pd.DataFrame(rows)

def run_sensitivity(reduced=False):
    names=['Handwritten','MNIST-10k'] if reduced else ['Handwritten','OutdoorScene','MNIST-10k','NUS-WIDE-OBJ']
    from .warm import warm_graph
    with ProcessPoolExecutor(max_workers=4,initializer=warm_graph) as ex:frames=list(ex.map(sensitivity_job,[(n,s) for n in names for s in seeds(n)]))
    frame=pd.concat(frames,ignore_index=True);frame.to_csv(OUTPUT/'sensitivity.csv',index=False)
    frame.groupby(['dataset','strategy','prep','multiple','n_anchors','k','dim']).agg(acc_mean=('acc','mean'),acc_std=('acc','std'),nmi_mean=('nmi','mean'),nmi_std=('nmi','std'),ari_mean=('ari','mean'),ari_std=('ari','std'),single_mean_seconds=('single_update_mean_seconds','mean'),single_std_seconds=('single_update_mean_seconds','std')).reset_index().to_csv(OUTPUT/'sensitivity_summary.csv',index=False)
