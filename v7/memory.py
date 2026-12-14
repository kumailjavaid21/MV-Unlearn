"""Separate memory profiling: published latency samples are never traced."""
from concurrent.futures import ProcessPoolExecutor
from copy import copy
import gc
import json
import pickle
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd

from ..v3.anchors import public_seed
from ..v6.warm import warm_graph
from ..v6.graph import GraphModel
from ..v6.factory import build
from .common import OUTPUT,CACHE,DATASETS,prepare,load_model
from .study import target
from .reservoir import fit
from .baselines import BASELINE_DATA,REFERENCE_METHODS,configs,model_for,refit_input


def array_bytes(value,seen=None):
    """Count unique backing allocations, including persistent cache parents."""
    seen=set() if seen is None else seen
    if isinstance(value,np.ndarray):
        base=value
        while isinstance(base.base,np.ndarray):base=base.base
        token=('array',id(base))
        if token in seen:return 0
        seen.add(token);return int(base.nbytes)
    if isinstance(value,(list,tuple,set,frozenset)):
        return sum(array_bytes(item,seen) for item in value)
    if isinstance(value,dict):return sum(array_bytes(item,seen) for item in value.values())
    if hasattr(value,'order') and hasattr(value,'overrides'):
        token=('cache',id(value))
        if token in seen:return 0
        seen.add(token)
        return sum(array_bytes(getattr(value,key),seen) for key in ('order','distances','parent','overrides'))
    return 0


def logical_row_bytes(caches):
    seen_nodes=set();seen_arrays=set();total=0
    for node in caches:
        while node is not None and id(node) not in seen_nodes:
            seen_nodes.add(id(node))
            arrays=[node.order,node.distances]+[array for pair in node.overrides.values() for array in pair]
            for array in arrays:
                if array is not None and id(array) not in seen_arrays:
                    seen_arrays.add(id(array));total+=array.nbytes
            node=node.parent
    return int(total)


def resident(model):
    graph=model.graph_;seen=set();parts={}
    parts['row_cache_bytes']=array_bytes(graph.caches_,seen)
    names=('cross_','overlap_','s0_','degree_','weights_','embedding_','anchor_labels_','spectral_centres_','permutations_','labels_','u_','label_ids_')
    parts['statistics_bytes']=array_bytes([getattr(graph,key,None) for key in names],seen)
    parts['anchor_bytes']=array_bytes(graph.anchors_,seen)
    parts['record_metadata_bytes']=array_bytes([getattr(graph,'anchor_ids_',None),getattr(model,'ids_',None),getattr(model,'reservoir_',None)],seen)
    learner=[];banks={}
    if hasattr(model,'bank'):banks[model.bank.path]=model.bank.population*8
    for item in getattr(model,'learners_',[]):
        learner.append({key:value for key,value in vars(item).items() if key not in ('x','ids','bank')})
        learner.append(item.ids)
        if hasattr(item,'bank'):banks[item.bank.path]=item.bank.population*8
    if hasattr(graph,'anchor_state_'):learner.append(graph.anchor_state_)
    if hasattr(model,'origin_'):learner.append(vars(model.origin_))
    parts['learner_metadata_bytes']=array_bytes(learner,seen)
    # Memmapped priority vectors are logical resident cache sizes, not an RSS
    # claim. Counting uses metadata only and never reads the private values.
    parts['private_key_bytes']=int(sum(banks.values()))
    parts['resident_cache_bytes']=sum(parts.values())
    parts['row_cache_logical_bytes']=logical_row_bytes(graph.caches_)
    parts['row_cache_unused_backing_bytes']=max(0,parts['row_cache_bytes']-parts['row_cache_logical_bytes'])
    parts['resident_cache_logical_row_bytes']=parts['resident_cache_bytes']-parts['row_cache_unused_backing_bytes']
    parts['feature_store_bytes']=array_bytes([model.views_,getattr(graph,'views_',None)])
    released=model.released()
    parts['released_array_bytes']=array_bytes(vars(released))
    parts['released_pickle_bytes']=len(pickle.dumps(released,protocol=5))
    return parts


def traced_call(fn):
    gc.collect();tracemalloc.start(1);tracemalloc.reset_peak()
    started=time.perf_counter()
    try:
        model=fn();seconds=time.perf_counter()-started;current,peak=tracemalloc.get_traced_memory()
    finally:tracemalloc.stop()
    return model,seconds,int(current),int(peak)


def train_call(ctx,original,method,multiple):
    if method.startswith('RESERVOIR'):return fit(ctx,multiple)
    if method.startswith(('Q-','DC-')):
        from .ginart_adapters import GinartPipeline
        return GinartPipeline(ctx,original.kind,original.parameter)
    if method.startswith('NONPRIVATE'):
        result=copy(original)
        from .private import seed
        fit_seed=seed('memory_full_fit',ctx['dataset'],ctx['seed'],method)
        result.graph_=build(ctx,ctx['train'],original.origin_.spec_,('v7_memory_fit',method),fit_seed=fit_seed,m=original.m)
        return result
    # PUBLIC/RANDOM anchors were frozen or already privately sampled. This
    # profiles row/statistic/downstream construction with those exact anchors.
    result=copy(original);g=original.graph_
    graph=GraphModel(g.n_clusters,g.seed,g.anchors_,permutations=g.permutations_,dynamic_alignment=g.dynamic_alignment,anchor_ids=g.anchor_ids_)
    for attr in ('spec_','anchor_state_','fit_seed_','m_cap_reason_'):setattr(graph,attr,getattr(g,attr))
    graph.fit(ctx['train']);result.graph_=graph
    return result


def stream_call(ctx,original,method,multiple):
    if ctx['dataset'] not in BASELINE_DATA or (method.startswith('RESERVOIR') and multiple!=5):return None
    order=np.random.default_rng(public_seed(0,'v5_stream_order')).permutation(len(ctx['truth']))[:201]
    if method.startswith('NONPRIVATE'):
        model=refit_input(original,order,199)
        return 'stream_request_200',lambda:model.delete([int(order[199])])
    if method in ('PUBLIC','RANDOM-DI','RANDOM-PUBLIC'):
        model=original
        # Replay inexpensive graph updates outside the trace; this recovers
        # the persistent overlay/cache history rather than a cold surrogate.
        for index in order[:199]:model=model.delete([int(index)])
        return 'stream_request_200',lambda:model.delete([int(order[199])])
    alias='RESERVOIR-'+ctx['prep'] if method=='RESERVOIR' else method
    path=Path(ctx['directory'])/f'B_{alias}_stream_state.pkl'
    info=json.loads(path.with_suffix('.json').read_text())
    if info['request']!=200:raise AssertionError('Memory requires the complete 200-request stream state')
    model=load_model(path,ctx['train'])
    return 'post_stream_request_201',lambda:model.delete([int(order[200])])


def memory_job(task):
    name,prep,method,multiple=task;path=CACHE/'memory'/f'{name}_{prep}_{method}_{multiple}.csv';path.parent.mkdir(exist_ok=True)
    if path.exists():return str(path)
    ctx=prepare(name,0,prep)
    if method.startswith('RESERVOIR'):original=target(ctx,multiple)
    else:ctx,original=model_for(name,0,method)
    n=len(ctx['truth']);rows=[]
    requests=[('train',None)]
    hitset=original.reservoir_set_ if method.startswith('RESERVOIR') else set(original.graph_.anchor_slots_)
    if hitset:requests.append(('single_hit',np.array([min(hitset)],int)))
    miss=next((i for i in range(n) if i not in hitset),None)
    if miss is not None:requests.append(('single_miss' if hitset else 'single',np.array([miss],int)))
    batch=np.random.default_rng(public_seed(0,'deletion')).permutation(n)[:max(1,round(.05*n))]
    requests.append(('batch_5pct',batch))
    for kind,request in requests:
        fn=(lambda:train_call(ctx,original,method,multiple)) if kind=='train' else (lambda:original.delete(request))
        changed,seconds,current,peak=traced_call(fn)
        rows.append(dict(dataset=name,seed=0,prep=prep,method=method,r_multiple=multiple,n_anchors=original.m,n_train=n,
                         call=kind,traced_seconds=seconds,traced_current_bytes=current,peak_traced_bytes=peak,
                         path='train' if kind=='train' else changed.path_,**resident(changed),
                         train_scope='frozen-anchor graph construction' if kind=='train' and method in ('PUBLIC','RANDOM-DI','RANDOM-PUBLIC') else 'complete method call'))
        del changed
    evolved=stream_call(ctx,original,method,multiple)
    if evolved is not None:
        kind,fn=evolved;changed,seconds,current,peak=traced_call(fn)
        rows.append(dict(dataset=name,seed=0,prep=prep,method=method,r_multiple=multiple,n_anchors=original.m,n_train=n,
                         call=kind,traced_seconds=seconds,traced_current_bytes=current,peak_traced_bytes=peak,path=changed.path_,**resident(changed),train_scope='complete method call on evolved stream state'))
        del changed
    pd.DataFrame(rows).to_csv(path,index=False);print(f'v7 memory {name} {prep} {method} r={multiple} complete',flush=True);return str(path)


def overhead_check():
    """Paired, interleaved calls; instrumentation never supplies paper times."""
    path=OUTPUT/'memory_instrumentation_check.csv'
    if path.exists():return
    warm_graph()
    ctx=prepare('Handwritten',0,'DI');original=target(ctx,5)
    # Warm both paths outside the paired benchmark, including main-process
    # JIT/loading and the priority memmap, before comparing tracing overhead.
    original.delete([int(original.reservoir_[0])])
    outside=next(i for i in range(len(ctx['truth'])) if i not in original.reservoir_set_)
    original.delete([outside])
    requests=np.random.default_rng(public_seed(0,'v7_memory_overhead')).choice(len(ctx['truth']),20,replace=False)
    rows=[]
    for j,index in enumerate(requests):
        pair={}
        for traced in ((False,True) if j%2==0 else (True,False)):
            if traced:changed,seconds,_,_=traced_call(lambda:original.delete([int(index)]))
            else:
                gc.collect();started=time.perf_counter();changed=original.delete([int(index)]);seconds=time.perf_counter()-started
            pair[traced]=(seconds,changed)
        a,b=pair[False][1],pair[True][1]
        difference=float(np.max(np.abs(a.graph_.s0_-b.graph_.s0_)))
        labels=bool(np.array_equal(a.label(),b.label()))
        if difference>=1e-8 or not labels:raise AssertionError('Memory instrumentation changed the model')
        rows.append(dict(dataset='Handwritten',seed=0,method='RESERVOIR',prep='DI',r_multiple=5,n_anchors=original.m,n_train=len(ctx['truth']),request=j,hit=a.hit_,untraced_seconds=pair[False][0],traced_seconds=pair[True][0],labels_identical=labels,s0_max_abs=difference))
    pd.DataFrame(rows).to_csv(path,index=False)


def run_memory(manifest):
    tasks=[(name,prep,'RESERVOIR',multiple) for name in DATASETS for prep in ('DI','PUBLIC') for multiple in (1,2,5,10)]
    for name in sorted(set(DATASETS+BASELINE_DATA)):
        methods=REFERENCE_METHODS+configs(manifest) if name in BASELINE_DATA else REFERENCE_METHODS
        tasks.extend((name,'DI' if method.endswith('-DI') else 'PUBLIC',method,5 if method.startswith('RESERVOIR') else 0) for method in methods)
    # RESERVOIR-DI/PUBLIC aliases in B are already covered by the same A model.
    tasks=[task for task in tasks if task[2] not in ('RESERVOIR-DI','RESERVOIR-PUBLIC') or task[0] not in DATASETS]
    with ProcessPoolExecutor(max_workers=4,initializer=warm_graph) as executor:paths=list(executor.map(memory_job,tasks))
    frame=pd.concat([pd.read_csv(path) for path in paths],ignore_index=True);frame.to_csv(OUTPUT/'memory.csv',index=False)
    baseline=pd.read_csv(OUTPUT/'ginart_baselines.csv')
    peaks=frame.groupby(['dataset','method']).peak_traced_bytes.max().rename('peak_traced_bytes_seed0').reset_index()
    # Both reservoir prep aliases have their own measured memory cells.
    for prep in ('DI','PUBLIC'):
        extra=frame[frame.method.eq('RESERVOIR')&frame.prep.eq(prep)&frame.r_multiple.eq(5)].groupby('dataset').peak_traced_bytes.max().reset_index(name='peak_traced_bytes_seed0')
        extra['method']='RESERVOIR-'+prep;peaks=pd.concat([peaks,extra],ignore_index=True)
    baseline=baseline.drop(columns=['peak_traced_bytes_seed0'],errors='ignore').merge(peaks,on=['dataset','method'],how='left',validate='many_to_one')
    if baseline.peak_traced_bytes_seed0.isna().any():raise AssertionError('Missing baseline memory coverage')
    baseline.to_csv(OUTPUT/'ginart_baselines.csv',index=False)
    overhead_check();check=pd.read_csv(OUTPUT/'memory_instrumentation_check.csv')
    ratio=float(check.traced_seconds.sum()/check.untraced_seconds.sum())
    manifest['memory_instrumentation_ratio']=ratio;manifest['memory_instrumentation_material_threshold']=.10
    manifest['memory_instrumentation_material']=bool(abs(ratio-1)>.10)
    pd.DataFrame([
        dict(check='outputs unchanged',observed=f'max S0 diff={check.s0_max_abs.max():.6g}; identical labels={check.labels_identical.all()}',threshold='S0 diff <1e-8 and identical labels',passed=bool(check.s0_max_abs.lt(1e-8).all()&check.labels_identical.all())),
        dict(check='raw tracemalloc overhead',observed=f'traced/untraced={ratio:.6g}',threshold='ratio within [0.9,1.1]',passed=bool(abs(ratio-1)<=.10))
    ]).to_csv(OUTPUT/'memory_instrumentation_test.csv',index=False)
    (OUTPUT/'memory_protocol.json').write_text(json.dumps(dict(seeds=[0],scope='Every Stage A/B method and dataset; independent cold train, hit/miss when defined, and 5% batch calls. Stage B methods additionally profile request 200 (PUBLIC/RANDOM replay, independent NONPRIVATE refit) or request 201 from the saved 200-request reservoir/Ginart state.',
        peak='Peak live tracemalloc allocation above preloaded input/cache; not process RSS and may omit untracked native allocations',
        resident='Unique NumPy backing allocations plus full logical memmapped key vectors. Logical row-view nbytes and unused backing allocations are also reported: nearest-neighbor slices can retain full argsort buffers, while serialized caches compact them. These are implementation footprints, not space lower bounds. TRAIN feature stores including duplicate retained-fit arrays are separate; Python container overhead and shared experiment/public/never-source context excluded',
        released='Unique released NumPy backing allocations and protocol-5 pickle bytes; no rows, keys, or learner metadata',
        instrumentation_ratio=ratio,material_threshold=.10,material=bool(abs(ratio-1)>.10),
        timing_policy='All scientific timing samples are measured without tracemalloc; traced times are diagnostic only'),indent=2))
    large=Path(OUTPUT.parent.parent/'data/raw/large/YouTubeFace_sel_fea.mat')
    if large.exists():raise RuntimeError('Large optional file is now present: validate and execute the specified large-data stage before finalizing')
    manifest['optional_large']='Skipped: no user-supplied >=100000-record dataset was present in the initial raw-data inventory; YouTubeFace_sel_fea.mat remains absent.'
