from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pickle
import time
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score
from ..v2.lira import attack_metrics
from .protocol import OUTPUT,prepare
from .anchors import STRATEGIES,key,public_seed,epsilon
from .factory import build,matched_np,update
from .training import shadows

def stream_job(task):
    dataset,seed=task; ctx=prepare(dataset,seed); directory=OUTPUT/'jobs'/f'{dataset}_{seed}'
    destination=directory/'stream_rows.csv'
    if destination.exists():return str(destination)
    models={}; originals={}; train=ctx['train']; never=ctx['never']; n=len(train[0])
    for strategy,rho,g in STRATEGIES:
        with (directory/f'target_{key(strategy,rho,g)}.pkl').open('rb') as f:original=pickle.load(f)
        models[key(strategy,rho,g)]=original; originals[key(strategy,rho,g)]=original
    chosen=np.random.default_rng(public_seed(seed,'stream_order')).permutation(n)[:50]
    kept=np.arange(n); records=[]; final_models={}
    for request,global_id in enumerate(chosen,1):
        local_id=int(np.flatnonzero(kept==global_id)[0]); before=[x[kept] for x in train]
        t=time.perf_counter(); matched=matched_np(ctx,originals['NONPRIVATE'],train,chosen[:request],scope=('stream',request,'matched'))
        matched_seconds=time.perf_counter()-t
        entries=[('NONPRIVATE',0.,0.,'MATCHED-RETRAIN',matched_seconds,False,matched)]
        for strategy,rho,g in STRATEGIES:
            skey=key(strategy,rho,g); method='ANCHOR-DOWNDATE' if strategy=='NONPRIVATE' else 'Q-DELETE' if strategy=='Q' else 'ROW-DELETE'
            t=time.perf_counter(); model,trigger,_=update(ctx,models[skey],before,[local_id],method,scope=('stream',request,'delete'))
            seconds=time.perf_counter()-t; models[skey]=model
            entries.append((strategy,rho,g,method,seconds,trigger,model))
        kept=np.delete(kept,local_id)
        for strategy,rho,g,method,seconds,trigger,model in entries:
            records.append(dict(dataset=dataset,seed=seed,strategy=strategy,rho=rho,g_scale=g,n_anchors=ctx['n_anchors'],
                request=request,deleted_original_index=int(global_id),method=method,seconds=seconds,latency_ms=seconds*1000,
                np_matched_seconds=matched_seconds,speedup_vs_np_matched=matched_seconds/seconds,trigger_rate=float(trigger),
                epsilon=epsilon(rho,k=request) if strategy=='DP' else np.nan,converged=model.converged_,iterations=model.n_iter_,
                **model.profile_))
            if request==50:final_models[(strategy,rho,g,method)]=model
        if request%10==0:print(f'v3 stream {dataset} seed={seed} request={request} complete',flush=True)
    attacks=[]; pool=[np.concatenate((t,nv)) for t,nv in zip(train,never)]
    for (strategy,rho,g,method),model in final_models.items():
        original=originals[key(strategy,rho,g)]
        cal=shadows(ctx,strategy,rho,g,directory)
        # Match control ambiguity to each random deleted point, without class labels.
        deleted_u=original.predict_membership([x[chosen] for x in train]); never_u=original.predict_membership(never)
        deleted_gap=np.diff(np.sort(deleted_u,axis=1)[:,-2:],axis=1).ravel()
        never_gap=np.diff(np.sort(never_u,axis=1)[:,-2:],axis=1).ravel()
        r,indices=linear_sum_assignment(abs(deleted_gap[:,None]-never_gap[None,:]))
        indices=indices[np.argsort(r)]; ids=np.r_[chosen,n+indices]; queries=[x[ids] for x in pool]
        retained=[x[kept] for x in train]
        fresh=build(ctx,retained,strategy,rho,g,public_seed(seed,'stream_fresh'),scope=('stream',50,'fresh'))
        values=model.full_features(queries); fresh_values=fresh.full_features(queries)
        for attack,calibration in cal.items():
            cols=[0] if attack=='anchor' else [0,1,2,3]
            metrics=attack_metrics(calibration.score(values[:,cols],ids),50)
            ref=attack_metrics(calibration.score(fresh_values[:,cols],ids),50)
            row=dict(dataset=dataset,seed=seed,strategy=strategy,rho=rho,g_scale=g,method=method,attack=attack,n_anchors=ctx['n_anchors'],
                     request=50,**metrics,fresh_auc=ref['lira_auc'],fresh_tpr_at_1fpr=ref['tpr_at_1fpr'],
                     excess_auc_vs_fresh=metrics['lira_auc']-ref['lira_auc'],excess_tpr_at_1fpr=metrics['tpr_at_1fpr']-ref['tpr_at_1fpr'])
            attacks.append(row)
            last=next(r for r in reversed(records) if r['strategy']==strategy and r['rho']==rho and r['g_scale']==g and r['method']==method and r['request']==50)
            last.update({f'{attack}_{field}':value for field,value in metrics.items()})
    pd.DataFrame(records).to_csv(destination,index=False)
    pd.DataFrame(attacks).to_csv(directory/'stream_attack_rows.csv',index=False)
    return str(destination)

def run_streams():
    tasks=[(dataset,seed) for dataset in ('Handwritten','MNIST-10k') for seed in range(3)]
    with ProcessPoolExecutor(max_workers=4) as ex:paths=list(ex.map(stream_job,tasks))
    frame=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
    assert len(frame)==2700
    frame.to_csv(OUTPUT/'stream.csv',index=False)
    attacks=pd.concat([pd.read_csv(Path(p).parent/'stream_attack_rows.csv') for p in paths],ignore_index=True)
    attacks.to_csv(OUTPUT/'stream_attacks.csv',index=False)
    (OUTPUT/'STREAM.md').write_text('## Deletion stream\n\nHandwritten and MNIST-10k, seeds 0–2, 50 seeded single-record requests. Every strategy is served without refreshing frozen anchors; Q continues on its fixed grids when triggered, and the nonprivate matched reference restarts from stored original initialisation with cumulative deleted initial points replaced. After request 50 both attacks compare the deleted records with 50 distinct NEVER controls matched to their original-model ambiguity gaps by minimum-cost assignment. Full per-request latency and rho_K=K²rho accounting are in stream.csv; final paired attack metrics are also in stream_attacks.csv. Bounds concern the final postdeletion model, not the historical transcript.\n',encoding='utf-8')
