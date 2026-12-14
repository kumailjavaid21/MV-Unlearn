from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from ..v3.anchors import public_seed
from .attack_scores import evaluate
from .protocol import OUTPUT,prepare
from .factory import Spec,build,update,matched,label,fixed_rebuild
from .experiment import target,shadows,metadata,audit

def stream_job(task):
    name,seed,length,stride=task;public=prepare(name,seed,'PUBLIC');di=prepare(name,seed,'DI');directory=Path(public['directory']);path=directory/'stream_rows_v6.csv'
    if path.exists() and (directory/'stream_attacks.csv').exists():return str(path)
    specs=[Spec('RANDOM','DI',20),Spec('PUBLIC','PUBLIC',20),Spec('NONPRIVATE','PUBLIC',20)];contexts={s:di if s.prep=='DI' else public for s in specs}
    originals={s:target(contexts[s],s) for s in specs};models=dict(originals);n=len(public['train'][0]);chosen=np.random.default_rng(public_seed(seed,'v5_stream_order')).permutation(n)[:length]
    records=[];deleted=[];audits=[]
    for request,idx in enumerate(chosen,1):
        deleted.append(int(idx))
        for spec in specs:
            if spec.strategy=='NONPRIVATE' and request%stride!=0:continue
            ctx=contexts[spec];method='R-DELETE' if spec.strategy=='RANDOM' else 'ROW-DELETE' if spec.strategy=='PUBLIC' else 'MATCHED-RETRAIN';t=time.perf_counter()
            if spec.strategy=='NONPRIVATE':model=matched(ctx,originals[spec],ctx['train'],deleted,('stream',request,'matched'))
            else:model=update(ctx,models[spec],ctx['train'],[int(idx)],method,('stream',request,method))
            elapsed=time.perf_counter()-t;models[spec]=model;events=getattr(model,'events_',[])
            records.append({**metadata(ctx,spec,'stream'),**model.profile_,**dict(method=method,request=request,deleted_original_index=int(idx),
                update_seconds=elapsed,label_seconds=np.nan,seconds=elapsed,anchor_hit=any(e['anchor_hit'] for e in events),
                anchor_hit_fraction=float(any(e['anchor_hit'] for e in events)),dispatcher_path=getattr(model,'dispatcher_path_','matched_retrain'),rows_recomputed=n-request if spec.strategy=='NONPRIVATE' else getattr(model,'rows_recomputed_',sum(e['rows_recomputed'] for e in events)),
                view_rows_recomputed=(n-request)*len(ctx['train']) if spec.strategy=='NONPRIVATE' else sum(e['view_rows_recomputed'] for e in events),retained_row_reads=getattr(model,'retained_row_reads_',np.nan),retained_feature_reads=(n-request)*len(ctx['train']) if spec.strategy=='NONPRIVATE' else getattr(model,'retained_feature_reads_',np.nan))})
        if request%100==0 or request==length:
            keep=np.ones(n,bool);keep[chosen[:request]]=False
            for spec in specs:
                model=models[spec];label(model);ctx=contexts[spec]
                record,_=audit(originals[spec],model,[x[keep] for x in ctx['train']],metadata(ctx,spec,'stream'),'stream',request/n,'checkpoint')
                record['request']=request;audits.append(record)
            pd.DataFrame(records).to_csv(directory/'stream_partial_v6.csv',index=False)
            pd.DataFrame(audits).to_csv(directory/'stream_exact.csv',index=False)
        if request%25==0:print(f'v6 stream {name} seed={seed} request={request} complete',flush=True)
    attacks=[]
    keep=np.ones(n,bool);keep[chosen]=False
    for spec in specs:
        ctx=contexts[spec];original=originals[spec];model=models[spec];label_seconds=label(model);remaining=[x[keep] for x in ctx['train']]
        method='R-DELETE' if spec.strategy=='RANDOM' else 'ROW-DELETE' if spec.strategy=='PUBLIC' else 'MATCHED-RETRAIN'
        cals,selection=shadows(ctx,spec);du=original.predict_membership([x[chosen] for x in ctx['train']]);nu=original.predict_membership(ctx['never'])
        dg=np.diff(np.sort(du,axis=1)[:,-2:],axis=1).ravel();ng=np.diff(np.sort(nu,axis=1)[:,-2:],axis=1).ravel();r,negative=linear_sum_assignment(abs(dg[:,None]-ng[None,:]));negative=negative[np.argsort(r)]
        pool=[np.concatenate((a,b)) for a,b in zip(ctx['train'],ctx['never'])];ids=np.r_[chosen,n+negative];queries=[x[ids] for x in pool]
        fresh=build(ctx,remaining,spec,('stream',length,'fresh'),fit_seed=public_seed(seed,'stream_fresh'),m=original.n_anchors)
        metrics,raw=evaluate(model.full_features(queries),ids,length,cals,selection);references,ref_raw=evaluate(fresh.full_features(queries),ids,length,cals,selection)
        np.savez_compressed(directory/f'stream_scores_{spec.key()}.npz',score=raw['selected'],fresh=ref_raw['selected'],n_positive=np.array(length),ids=ids)
        for attack,score in metrics.items():
            ref=references[attack];attacks.append({**metadata(ctx,spec,'stream'),**selection,**score,**dict(method=method,request=length,setting='stream',rate=length/n,attack=attack,
                fresh_auc=ref['lira_auc'],fresh_tpr_at_1fpr=ref['tpr_at_1fpr'],excess_auc_vs_fresh=score['lira_auc']-ref['lira_auc'],
                excess_tpr_at_1fpr=score['tpr_at_1fpr']-ref['tpr_at_1fpr'],label_seconds=label_seconds)})
    pd.DataFrame(records).to_csv(path,index=False);pd.DataFrame(attacks).to_csv(directory/'stream_attacks.csv',index=False)
    pd.DataFrame(audits).to_csv(directory/'stream_exact.csv',index=False);return str(path)

def run_streams(length=500,stride=1):
    names=['NUS-WIDE-OBJ','Reuters']
    from .warm import warm_graph
    with ProcessPoolExecutor(max_workers=4,initializer=warm_graph) as ex:paths=list(ex.map(stream_job,[(n,s,length,stride) for n in names for s in range(3)]))
    pd.concat([pd.read_csv(p) for p in paths],ignore_index=True).to_csv(OUTPUT/'stream_v6.csv',index=False)
    pd.concat([pd.read_csv(Path(p).parent/'stream_attacks.csv') for p in paths],ignore_index=True).to_csv(OUTPUT/'stream_attacks.csv',index=False)
    summarize_stream_privacy(length)

def summarize_stream_privacy(length):
    from .statistics_reporting import paired_record_bootstrap
    attack=pd.read_csv(OUTPUT/'stream_attacks.csv');rows=[]
    for (name,strategy,prep,method),g in attack[attack.attack.eq('selected')].groupby(['dataset','strategy','prep','method']):
        draws=[]
        for seed in sorted(g.seed.unique()):
            directory=OUTPUT/'jobs'/f'{name}_PUBLIC_50_{int(seed)}';spec=Spec(strategy,prep,20)
            with np.load(directory/f'stream_scores_{spec.key()}.npz') as data:
                a,t,f,ft=paired_record_bootstrap(data['score'],data['fresh'],int(data['n_positive']),np.random.default_rng(public_seed(seed,'v6_stream_bootstrap',name,strategy)))
                draws.append((a,t,a-f,t-ft,f))
        means=np.mean(np.asarray(draws),axis=0);row=dict(dataset=name,strategy=strategy,prep=prep,method=method,n_seeds=len(draws),n_deleted=length,auc=g.lira_auc.mean(),tpr_at_1fpr=g.tpr_at_1fpr.mean(),excess_auc=g.excess_auc_vs_fresh.mean(),excess_tpr_at_1fpr=g.excess_tpr_at_1fpr.mean(),fresh_auc=g.fresh_auc.mean())
        for index,metric in enumerate(('auc','tpr_at_1fpr','excess_auc','excess_tpr_at_1fpr','fresh_auc')):row[metric+'_ci_low'],row[metric+'_ci_high']=np.quantile(means[index],[.025,.975])
        row['calibrated']=bool(.45<=row['fresh_auc']<=.55 and row['fresh_auc_ci_low']<=.5<=row['fresh_auc_ci_high']);rows.append(row)
    pd.DataFrame(rows).to_csv(OUTPUT/'stream_privacy.csv',index=False)
