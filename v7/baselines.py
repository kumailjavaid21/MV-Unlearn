from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import time
from copy import copy
import numpy as np
import pandas as pd

from ..eval.metrics import quality
from ..v3.anchors import public_seed
from ..v6.warm import warm_graph
from .common import ROOT,OUTPUT,CACHE,prepare,dump_model,load_model
from .study import target as reservoir_target
from .references import reference
from .ginart_adapters import GinartPipeline

BASELINE_DATA=['Handwritten','MNIST-10k','Reuters','NUS-WIDE-OBJ']
REFERENCE_METHODS=['PUBLIC','RANDOM-DI','RANDOM-PUBLIC','RESERVOIR-DI','RESERVOIR-PUBLIC','NONPRIVATE-MATCHED','NONPRIVATE-FRESH']


def configs(manifest):
    methods=['Q-default','DC-default']
    if not manifest.get('ginart_defaults_only'):
        if manifest.get('ginart_q_alternative',True):methods+=['Q-half']
        if manifest.get('ginart_dc_sensitivity',True):methods+=['DC-w8','DC-w32']
    return methods


def model_for(name,split,method):
    prep='DI' if method.endswith('-DI') else 'PUBLIC';ctx=prepare(name,split,prep)
    if method.startswith(('Q-','DC-')):
        path=Path(ctx['directory'])/f'ginart_{method}.pkl'
        if path.exists():return ctx,load_model(path,ctx['train'])
        kind,parameter=method.split('-',1);parameter=int(parameter[1:]) if parameter.startswith('w') else parameter
        started=time.perf_counter();model=GinartPipeline(ctx,kind,parameter);model.fit_update_seconds_=time.perf_counter()-started
        started=time.perf_counter();model.label();model.fit_label_seconds_=time.perf_counter()-started
        dump_model(path,model);return ctx,model
    if method.startswith('RESERVOIR'):return ctx,reservoir_target(ctx,5)
    mapped={'PUBLIC':'ROW-DELETE','RANDOM-DI':'R-DELETE','RANDOM-PUBLIC':'R-DELETE','NONPRIVATE-MATCHED':'MATCHED-RETRAIN','NONPRIVATE-FRESH':'FRESH-RETRAIN'}[method]
    return ctx,reference(name,split,mapped,prep)


def parameters(model):
    if not hasattr(model,'learners_'):return dict(epsilon_by_view='',requested_width='',nominal_widths_by_view='',widths_by_view='',width_reductions=0,minimum_leaf_sizes='',leaf_sizes_by_view='',leaf_caps=0,root_padding=0)
    q=model.kind=='Q'
    return dict(epsilon_by_view=json.dumps([learner.epsilon for learner in model.learners_]) if q else '',gamma=.2 if q else None,
                requested_width=str(model.parameter) if not q else '',widths_by_view=json.dumps([learner.width_ for learner in model.learners_]) if not q else '',
                nominal_widths_by_view=json.dumps([learner.nominal_width(learner.n) for learner in model.learners_]) if not q else '',
                width_reductions=0 if q else sum(learner.width_<learner.nominal_width(learner.n) for learner in model.learners_),
                minimum_leaf_sizes=json.dumps([int(learner.counts_.min()) for learner in model.learners_]) if not q else '',
                leaf_sizes_by_view=json.dumps([learner.counts_.tolist() for learner in model.learners_]) if not q else '',
                leaf_caps=0 if q else sum(learner.leaf_cap_count_ for learner in model.learners_),root_padding=0 if q else sum(learner.root_padded_centres_ for learner in model.learners_))


def refit_input(original,order,count):
    model=copy(original);model.deleted_=set(map(int,order[:count]));model.requests_=count
    return model


def shared_a_requests(name,split,method):
    """Reuse the identical v7 A single/batch protocol, never duplicate fits."""
    if name not in ('Handwritten','MNIST-10k','Reuters'):return []
    prep='DI' if method.endswith('-DI') else 'PUBLIC';directory=CACHE/'jobs'/f'{name}_{prep}_50_{split}'
    if method.startswith('RESERVOIR'):path=directory/'RESERVOIR_5r_20c_timing.csv'
    else:
        mapped={'PUBLIC':'ROW-DELETE','RANDOM-DI':'R-DELETE','RANDOM-PUBLIC':'R-DELETE','NONPRIVATE-MATCHED':'MATCHED-RETRAIN','NONPRIVATE-FRESH':'FRESH-RETRAIN'}
        if method not in mapped:return []
        path=directory/f'reference_{mapped[method]}_timing.csv'
    if not path.exists():return []
    frame=pd.read_csv(path);rows=[]
    for r in frame.itertuples():
        rows.append(dict(dataset=name,seed=split,method=method,prep=prep,n_anchors=r.n_anchors,n_train=r.n_train,request_type=r.request_type,
                         request=int(r.request) if r.request_type=='single' else 0,update_seconds=r.update_seconds,
                         retrain_trigger=r.hit,anchors_changed=r.hit,path=r.path,timing_source='v7 A identical requests/call protocol'))
    return rows


def utility_job(task):
    name,split,method=task;prep='PUBLIC';directory=CACHE/'jobs'/f'{name}_{prep}_50_{split}';path=directory/f'ginart_{method}_utility.csv'
    if path.exists():return str(path)
    ctx,model=model_for(name,split,method);labels=model.label();counts=np.bincount(labels,minlength=ctx['n_clusters'])
    row=dict(dataset=name,seed=split,method=method,prep=prep,n_anchors=model.m,n_train=len(ctx['truth']),**quality(labels,ctx['truth']),**parameters(model),
             fit_update_seconds=model.fit_update_seconds_,fit_label_seconds=model.fit_label_seconds_,converged=model.graph_.converged_,occupied_clusters=int((counts>0).sum()))
    pd.DataFrame([row]).to_csv(path,index=False);print(f'v7 Ginart utility {name} seed={split} {method} complete',flush=True);return str(path)


def case_job(task):
    name,split,method=task;prep='DI' if method.endswith('-DI') else 'PUBLIC';directory=CACHE/'jobs'/f'{name}_{prep}_50_{split}';path=directory/f'B_{method}_summary.csv'
    if path.exists():return str(path)
    ctx,original=model_for(name,split,method);n=len(ctx['truth']);metric=quality(original.label(),ctx['truth'])
    fit_seconds=getattr(original,'fit_update_seconds_',getattr(original.graph_,'original_update_seconds_',np.nan))
    train_source='v7 measured fit' if hasattr(original,'fit_update_seconds_') else 'unchanged v6 historical target fit'
    rawpath=directory/f'B_{method}_requests.csv';rows=pd.read_csv(rawpath).to_dict('records') if rawpath.exists() else shared_a_requests(name,split,method)
    complete={(row['request_type'],int(row['request'])) for row in rows};audits=[];apath=directory/f'B_{method}_exact.csv'
    if apath.exists():audits=pd.read_csv(apath).to_dict('records')
    def record(changed,elapsed,kind,request):
        rows.append(dict(dataset=name,seed=split,method=method,prep=prep,n_anchors=original.m,n_train=n,request_type=kind,request=request,update_seconds=elapsed,
                         retrain_trigger=changed.hit_,anchors_changed=getattr(changed,'anchors_changed_',changed.hit_),path=changed.path_,timing_source='v7 B measured',**parameters(changed)))
        pd.DataFrame(rows).to_csv(rawpath,index=False)
    singles=np.random.default_rng(public_seed(split,'v6_main_singles')).choice(n,50,replace=False)
    for request,index in enumerate(singles):
        if ('single',request) in complete:continue
        started=time.perf_counter();changed=original.delete([int(index)]);elapsed=time.perf_counter()-started;record(changed,elapsed,'single',request);del changed
    if ('batch_5pct',0) not in complete:
        batch=np.random.default_rng(public_seed(split,'deletion')).permutation(n)[:max(1,round(.05*n))]
        started=time.perf_counter();changed=original.delete(batch);elapsed=time.perf_counter()-started;record(changed,elapsed,'batch_5pct',0);del changed
    order=np.random.default_rng(public_seed(split,'v5_stream_order')).permutation(n)[:200]
    stream_done=max([int(row['request']) for row in rows if row['request_type']=='stream'] or [0])
    running=original;statepath=directory/f'B_{method}_stream_state.pkl';stateinfo=directory/f'B_{method}_stream_state.json';checkpoint=0
    if stream_done and statepath.exists() and stateinfo.exists():
        try:
            checkpoint=int(json.loads(stateinfo.read_text())['request']);running=load_model(statepath,ctx['train'])
        except Exception:running=original;checkpoint=0
    if stream_done and method.startswith('NONPRIVATE'):
        from copy import copy
        running=copy(original);running.deleted_=set(map(int,order[:stream_done]));running.requests_=stream_done;checkpoint=stream_done
    for request,index in enumerate(order,1):
        if request<=checkpoint:continue
        if request<=stream_done:
            running=running.delete([int(index)]);continue
        started=time.perf_counter();running=running.delete([int(index)]);elapsed=time.perf_counter()-started
        if request%100==0 and hasattr(running,'cold'):
            from .engineering import audit
            if not any(int(row['request'])==request for row in audits):audits.append(audit(running,dict(dataset=name,seed=split,prep=prep,r_multiple=5 if method.startswith('RESERVOIR') else 0,study='B_stream',method=method,request=request,request_type='checkpoint',n_deleted=request)))
            pd.DataFrame(audits).to_csv(apath,index=False)
        record(running,elapsed,'stream',request)
        if request%10==0 and hasattr(running,'cold'):
            dump_model(statepath,running);stateinfo.write_text(json.dumps(dict(request=request)))
        if request%25==0:print(f'v7 B stream {name} seed={split} {method} request={request}',flush=True)
    frame=pd.DataFrame(rows)
    if len(frame)!=251 or frame.duplicated(['request_type','request']).any():raise AssertionError('Incomplete B timing cell')
    single=frame[frame.request_type.eq('single')];batch=frame[frame.request_type.eq('batch_5pct')];stream=frame[frame.request_type.eq('stream')]
    row=dict(dataset=name,seed=split,method=method,prep=prep,n_anchors=original.m,n_train=n,**metric,**parameters(original),
             single_mean_ms=1000*single.update_seconds.mean(),single_median_ms=1000*single.update_seconds.median(),single_p99_ms=1000*single.update_seconds.quantile(.99),
             single_retrain_trigger_rate=single.retrain_trigger.mean(),batch_5pct_seconds=float(batch.update_seconds.iloc[0]),batch_path=batch.path.iloc[0],
             stream_update_seconds=stream.update_seconds.sum(),stream_mean_update_ms=1000*stream.update_seconds.mean(),stream_retrain_trigger_rate=stream.retrain_trigger.mean(),
             train_update_seconds=fit_seconds,train_timing_source=train_source,amortised_train_plus_stream_seconds=(fit_seconds+stream.update_seconds.sum())/200,
             update_timing_sources='; '.join(map(str,frame.timing_source.dropna().unique())),
             n_single_requests=50,n_stream_requests=200,final_parameters=json.dumps(parameters(running)),guarantee='exact conditional keys / exact in distribution for fixed requests' if method.startswith(('Q-','DC-','RESERVOIR')) else 'exact in distribution for fixed requests' if method.startswith('RANDOM') else 'deterministic frozen-public exact' if method=='PUBLIC' else 'independent fresh refit' if method=='NONPRIVATE-FRESH' else 'matched-initialization reference')
    pd.DataFrame([row]).to_csv(path,index=False);print(f'v7 B complete {name} seed={split} {method}',flush=True);return str(path)


def retrain_block(task):
    """Refits need the retained set, not the preceding fitted model.

    Partition their independent calls into six checkpoints so five expensive
    NUS seeds can share four workers without a whole-seed scheduling tail.
    Stream states retain exactly the same cumulative deletions and fit scope.
    """
    name,split,method,block=task;ctx,original=model_for(name,split,method)
    directory=Path(ctx['directory']);path=directory/f'B_{method}_block{block}.csv'
    rows=pd.read_csv(path).to_dict('records') if path.exists() else []
    if not rows and block in (0,1):
        rows=[row for row in shared_a_requests(name,split,method) if row['request_type']==('single' if block==0 else 'batch_5pct')]
        if rows:pd.DataFrame(rows).to_csv(path,index=False)
    if len(rows)==(1 if block==1 else 50):return str(path)
    n=len(ctx['truth']);order=np.random.default_rng(public_seed(split,'v5_stream_order')).permutation(n)[:200]
    if block==0:
        chosen=np.random.default_rng(public_seed(split,'v6_main_singles')).choice(n,50,replace=False)
        calls=[('single',j,np.array([index],int),None) for j,index in enumerate(chosen)]
    elif block==1:
        batch=np.random.default_rng(public_seed(split,'deletion')).permutation(n)[:max(1,round(.05*n))]
        calls=[('batch_5pct',0,batch,None)]
    else:
        start=(block-2)*50;calls=[('stream',j+1,np.array([order[j]],int),j) for j in range(start,start+50)]
    done={int(row['request']) for row in rows}
    for kind,request,deleted,prior in calls:
        if request in done:continue
        model=refit_input(original,order,prior) if prior is not None else original
        started=time.perf_counter();changed=model.delete(deleted);seconds=time.perf_counter()-started
        rows.append(dict(dataset=name,seed=split,method=method,prep='PUBLIC',n_anchors=original.m,n_train=n,request_type=kind,request=request,update_seconds=seconds,
                         retrain_trigger=changed.hit_,anchors_changed=changed.hit_,path=changed.path_,timing_source='v7 B measured',**parameters(changed)))
        pd.DataFrame(rows).to_csv(path,index=False);del changed
    print(f'v7 B refit block {name} seed={split} {method} block={block} complete',flush=True);return str(path)


def dispatch(task):
    kind,*value=task
    return retrain_block(tuple(value)) if kind=='block' else case_job(tuple(value))


def run_baselines(manifest):
    manifest['budget_execution_optimisations']=['Reuse identical v7 A reference/reservoir singles and batches for B, with explicit provenance','Schedule independent NONPRIVATE refits in 50-call blocks over four workers']
    from .ginart_validation import run_appendix
    run_appendix()
    selected=configs(manifest)
    tasks=[(name,split,method) for name in BASELINE_DATA for split in range(5) for method in selected]
    with ProcessPoolExecutor(max_workers=4,initializer=warm_graph) as executor:paths=list(executor.map(utility_job,tasks))
    utility=pd.concat([pd.read_csv(path) for path in paths],ignore_index=True);utility.to_csv(OUTPUT/'ginart_utility_seeds.csv',index=False)
    from .common import SPECS
    utility[~utility.converged.astype(bool)|utility.occupied_clusters.lt(utility.dataset.map(lambda name:SPECS[name][2]))].to_csv(OUTPUT/'ginart_health_failures.csv',index=False)
    cases=[(name,split,method) for name in BASELINE_DATA for split in range(5) for method in selected+REFERENCE_METHODS]
    old=pd.read_csv(ROOT/'results/v6/base_health.csv');cold=old[old.study.eq('main')&old.multiple.eq(20)&old.strategy.eq('NONPRIVATE')].groupby('dataset').update_seconds.mean().to_dict()
    tasks=[]
    for name,split,method in cases:
        if method.startswith('NONPRIVATE'):
            tasks.extend(('block',name,split,method,block) for block in range(6))
        else:tasks.append(('case',name,split,method))
    def weight(task):
        kind,name,split,method,*block=task
        factor=1. if method=='NONPRIVATE-FRESH' else .3 if method=='NONPRIVATE-MATCHED' or method.startswith(('Q-','DC-')) else .15 if method.startswith('RESERVOIR') else .005
        calls=(1 if block[0]==1 else 50) if kind=='block' else 251
        return cold[name]*factor*calls
    tasks.sort(key=weight,reverse=True)
    with ProcessPoolExecutor(max_workers=4,initializer=warm_graph) as executor:list(executor.map(dispatch,tasks))
    paths=[]
    for name,split,method in cases:
        if method.startswith('NONPRIVATE'):
            directory=CACHE/'jobs'/f'{name}_PUBLIC_50_{split}'
            frame=pd.concat([pd.read_csv(directory/f'B_{method}_block{block}.csv') for block in range(6)],ignore_index=True)
            frame.to_csv(directory/f'B_{method}_requests.csv',index=False)
        paths.append(case_job((name,split,method)))
    pd.concat([pd.read_csv(path) for path in paths],ignore_index=True).to_csv(OUTPUT/'ginart_baselines.csv',index=False)
    exact=[pd.read_csv(path) for path in CACHE.glob('jobs/*/B_*_exact.csv')]
    if exact:
        baseline_exact=pd.concat(exact,ignore_index=True);baseline_exact.to_csv(OUTPUT/'baseline_exactness.csv',index=False)
        original=pd.read_csv(OUTPUT/'exactness.csv');original=original[original.study.ne('B_stream')]
        pd.concat([original,baseline_exact],ignore_index=True).to_csv(OUTPUT/'exactness.csv',index=False)
