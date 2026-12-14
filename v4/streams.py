from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from ..v3.anchors import public_seed,epsilon
from .protocol import OUTPUT,prepare
from .factory import Spec,build,matched,update,fixed_rebuild
from .experiment import target,shadows,metadata
from .attacks import evaluate

def stream_job(task):
    name,seed=task;ctx=prepare(name,seed);directory=Path(ctx['directory']);path=directory/'stream_rows.csv'
    if path.exists() and (directory/'stream_attack_rows.csv').exists():return str(path)
    specs=[Spec('PUBLIC'),Spec('DP-REFINE',1.),Spec('PUBLIC',pipeline='LSC'),Spec('NONPRIVATE')]
    originals={s:target(ctx,s) for s in specs};models=dict(originals);train=ctx['train'];never=ctx['never'];n=len(train[0])
    chosen=np.random.default_rng(public_seed(seed,'v4_stream_order')).permutation(n)[:100];kept=np.arange(n);rows=[]
    for request,global_id in enumerate(chosen,1):
        local_id=int(np.flatnonzero(kept==global_id)[0]);before=[x[kept] for x in train]
        for spec in specs:
            method='MATCHED-RETRAIN' if spec.strategy=='NONPRIVATE' else 'LSC-DELETE' if spec.pipeline=='LSC' else 'ROW-DELETE'
            t=time.perf_counter()
            if spec.strategy=='NONPRIVATE':model=matched(ctx,originals[spec],train,chosen[:request],('stream',request,'matched'))
            else:model=update(ctx,models[spec],before,[local_id],method,('stream',request,'delete'))
            elapsed=time.perf_counter()-t;models[spec]=model
            rows.append(dict(**metadata(ctx,spec,'stream'),request=request,deleted_original_index=int(global_id),method=method,
                seconds=elapsed,latency_ms=elapsed*1000,epsilon_deleted=epsilon(spec.rho,k=request) if spec.rho else np.nan,
                converged=model.converged_,iterations=model.n_iter_,**model.profile_))
        kept=np.delete(kept,local_id)
        if request%20==0:print(f'v4 stream {name} seed={seed} request={request} complete',flush=True)
    attacks=[];pool=[np.concatenate((t,nv)) for t,nv in zip(train,never)]
    for spec,model in models.items():
        original=originals[spec];cals,selection=shadows(ctx,spec)
        du=original.predict_membership([x[chosen] for x in train]);nu=original.predict_membership(never)
        dg=np.diff(np.sort(du,axis=1)[:,-2:],axis=1).ravel();ng=np.diff(np.sort(nu,axis=1)[:,-2:],axis=1).ravel()
        r,indices=linear_sum_assignment(abs(dg[:,None]-ng[None,:]));indices=indices[np.argsort(r)]
        ids=np.r_[chosen,n+indices];queries=[x[ids] for x in pool]
        fresh=build(ctx,[x[kept] for x in train],spec,('stream',100,'fresh'),fit_seed=public_seed(seed,'stream_fresh'))
        labels_identical=np.nan;statistic_difference=np.nan
        if spec.strategy!='NONPRIVATE':
            conditional=fixed_rebuild(original,[x[kept] for x in train]);matrix='g_' if spec.pipeline=='LSC' else 's0_'
            labels_identical=bool(np.array_equal(model.labels_,conditional.labels_))
            statistic_difference=float(np.max(abs(getattr(model,matrix)-getattr(conditional,matrix))))
            if not labels_identical or statistic_difference>=1e-8:raise AssertionError('Cumulative stream rebuild mismatch')
        values=evaluate(model.full_features(queries),ids,100,cals,selection);references=evaluate(fresh.full_features(queries),ids,100,cals,selection)
        method='MATCHED-RETRAIN' if spec.strategy=='NONPRIVATE' else 'LSC-DELETE' if spec.pipeline=='LSC' else 'ROW-DELETE'
        for attack,metrics in values.items():
            ref=references[attack]
            attacks.append(dict(**metadata(ctx,spec,'stream'),**selection,method=method,request=100,attack=attack,**metrics,
                fresh_auc=ref['lira_auc'],fresh_tpr_at_1fpr=ref['tpr_at_1fpr'],excess_auc_vs_fresh=metrics['lira_auc']-ref['lira_auc'],
                excess_tpr_at_1fpr=metrics['tpr_at_1fpr']-ref['tpr_at_1fpr'],epsilon_deleted=epsilon(spec.rho,k=100) if spec.rho else np.nan))
            attacks[-1].update(conditional_labels_identical=labels_identical,statistic_max_abs_diff=statistic_difference)
    pd.DataFrame(rows).to_csv(path,index=False);pd.DataFrame(attacks).to_csv(directory/'stream_attack_rows.csv',index=False);return str(path)

def run_streams(available):
    tasks=[(name,seed) for name in ('NUS-WIDE-26K','MNIST-10k') if name in available for seed in range(3)]
    with ProcessPoolExecutor(max_workers=4) as ex:paths=list(ex.map(stream_job,tasks))
    pd.concat([pd.read_csv(p) for p in paths],ignore_index=True).to_csv(OUTPUT/'stream.csv',index=False)
    pd.concat([pd.read_csv(Path(p).parent/'stream_attack_rows.csv') for p in paths],ignore_index=True).to_csv(OUTPUT/'stream_attacks.csv',index=False)
