from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from ..v3.anchors import public_seed
from ..v4.attacks import evaluate
from .protocol import OUTPUT,prepare
from .factory import Spec,build,update,matched,label,fixed_rebuild
from .experiment import target,shadows,metadata,audit

def stream_job(task):
    name,seed=task;public=prepare(name,seed,'PUBLIC');di=prepare(name,seed,'DI');directory=Path(public['directory']);path=directory/'stream_rows.csv'
    if path.exists() and (directory/'stream_attacks.csv').exists():return str(path)
    specs=[Spec('RANDOM','DI',20),Spec('PUBLIC'),Spec('NONPRIVATE')];contexts={s:di if s.prep=='DI' else public for s in specs}
    originals={s:target(contexts[s],s) for s in specs};models=dict(originals);n=len(public['train'][0]);chosen=np.random.default_rng(public_seed(seed,'v5_stream_order')).permutation(n)[:200]
    records=[];deleted=[]
    for request,idx in enumerate(chosen,1):
        deleted.append(int(idx))
        for spec in specs:
            ctx=contexts[spec];method='R-DELETE' if spec.strategy=='RANDOM' else 'ROW-DELETE' if spec.strategy=='PUBLIC' else 'MATCHED-RETRAIN';t=time.perf_counter()
            if spec.strategy=='NONPRIVATE':model=matched(ctx,originals[spec],ctx['train'],deleted,('stream',request,'matched'))
            else:model=update(ctx,models[spec],ctx['train'],[int(idx)],method,('stream',request,method))
            elapsed=time.perf_counter()-t;models[spec]=model;events=getattr(model,'events_',[])
            records.append({**metadata(ctx,spec,'stream'),**model.profile_,**dict(method=method,request=request,deleted_original_index=int(idx),
                update_seconds=elapsed,label_seconds=np.nan,seconds=elapsed,anchor_hit=any(e['anchor_hit'] for e in events),
                anchor_hit_fraction=float(any(e['anchor_hit'] for e in events)),rows_recomputed=n-request if spec.strategy=='NONPRIVATE' else sum(e['rows_recomputed'] for e in events),
                view_rows_recomputed=(n-request)*len(ctx['train']) if spec.strategy=='NONPRIVATE' else sum(e['view_rows_recomputed'] for e in events),retained_row_reads=getattr(model,'retained_row_reads_',np.nan),retained_feature_reads=(n-request)*len(ctx['train']) if spec.strategy=='NONPRIVATE' else getattr(model,'retained_feature_reads_',np.nan))})
        if request%25==0:print(f'v5 stream {name} seed={seed} request={request} complete',flush=True)
    attacks=[];audits=[]
    keep=np.ones(n,bool);keep[chosen]=False
    for spec in specs:
        ctx=contexts[spec];original=originals[spec];model=models[spec];label_seconds=label(model);remaining=[x[keep] for x in ctx['train']]
        method='R-DELETE' if spec.strategy=='RANDOM' else 'ROW-DELETE' if spec.strategy=='PUBLIC' else 'MATCHED-RETRAIN'
        if spec.strategy!='NONPRIVATE':
            record,_=audit(original,model,remaining,metadata(ctx,spec,'stream'),'stream',200/n,method);record['request']=200;audits.append(record)
        cals,selection=shadows(ctx,spec);du=original.predict_membership([x[chosen] for x in ctx['train']]);nu=original.predict_membership(ctx['never'])
        dg=np.diff(np.sort(du,axis=1)[:,-2:],axis=1).ravel();ng=np.diff(np.sort(nu,axis=1)[:,-2:],axis=1).ravel();r,negative=linear_sum_assignment(abs(dg[:,None]-ng[None,:]));negative=negative[np.argsort(r)]
        pool=[np.concatenate((a,b)) for a,b in zip(ctx['train'],ctx['never'])];ids=np.r_[chosen,n+negative];queries=[x[ids] for x in pool]
        fresh=build(ctx,remaining,spec,('stream',200,'fresh'),fit_seed=public_seed(seed,'stream_fresh'),m=original.n_anchors)
        metrics=evaluate(model.full_features(queries),ids,200,cals,selection);references=evaluate(fresh.full_features(queries),ids,200,cals,selection)
        for attack,score in metrics.items():
            ref=references[attack];attacks.append({**metadata(ctx,spec,'stream'),**selection,**score,**dict(method=method,request=200,setting='stream',rate=200/n,attack=attack,
                fresh_auc=ref['lira_auc'],fresh_tpr_at_1fpr=ref['tpr_at_1fpr'],excess_auc_vs_fresh=score['lira_auc']-ref['lira_auc'],
                excess_tpr_at_1fpr=score['tpr_at_1fpr']-ref['tpr_at_1fpr'],label_seconds=label_seconds)})
    pd.DataFrame(records).to_csv(path,index=False);pd.DataFrame(attacks).to_csv(directory/'stream_attacks.csv',index=False)
    pd.DataFrame(audits).to_csv(directory/'stream_exact.csv',index=False);return str(path)

def run_streams(mnist_only=False):
    names=['MNIST-10k'] if mnist_only else ['NUS-WIDE-OBJ','MNIST-10k']
    with ProcessPoolExecutor(max_workers=4) as ex:paths=list(ex.map(stream_job,[(n,s) for n in names for s in range(3)]))
    pd.concat([pd.read_csv(p) for p in paths],ignore_index=True).to_csv(OUTPUT/'stream.csv',index=False)
    pd.concat([pd.read_csv(Path(p).parent/'stream_attacks.csv') for p in paths],ignore_index=True).to_csv(OUTPUT/'stream_attacks.csv',index=False)
