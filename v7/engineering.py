from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from ..v3.anchors import kmeans_fit,public_seed
from ..v6.warm import warm_graph
from .common import OUTPUT,CACHE,DATASETS,prepare
from .private import rng,seed
from .study import target,tag


def audit(model,metadata):
    labels=model.label();cold=model.cold();other=cold.label()
    difference=float(np.max(np.abs(model.graph_.s0_-cold.graph_.s0_)))
    equal=bool(np.array_equal(labels,other))
    row=dict(**metadata,max_abs_diff=difference,labels_identical=equal,passed=equal and difference<1e-8)
    if not row['passed']:raise AssertionError('Reservoir cold-key equality failed: '+str(row))
    return row


def exact_job(task):
    name,split,prep,multiple=task;ctx=prepare(name,split,prep);path=Path(ctx['directory'])/(tag(multiple)+'_exact.csv')
    if path.exists():return str(path)
    model=target(ctx,multiple);n=len(ctx['truth']);base=dict(dataset=name,seed=split,prep=prep,r_multiple=multiple,study='deterministic')
    order=np.random.default_rng(public_seed(split,'deletion')).permutation(n)
    cases=[('reservoir_hit',np.array([model.reservoir_[0]])),('batch_5pct',order[:max(1,round(.05*n))]),('batch_10pct',order[:max(1,round(.1*n))])]
    outside=[i for i in range(n) if i not in model.reservoir_set_]
    if outside:cases.insert(0,('reservoir_miss',np.array([outside[0]])))
    rows=[]
    for kind,deleted in cases:
        changed=model.delete(deleted);rows.append(audit(changed,dict(**base,request_type=kind,n_deleted=len(deleted),path=changed.path_)))
    running=model
    for number,index in enumerate(order[:3],1):
        running=running.delete([int(index)])
    rows.append(audit(running,dict(**base,request_type='three_request_sequence',n_deleted=3,path=running.path_)))
    pd.DataFrame(rows).to_csv(path,index=False)
    print(f'v7 exact {name} seed={split} {prep} r={multiple}m complete',flush=True)
    return str(path)


def stream_job(task):
    split,prep=task;ctx=prepare('Reuters',split,prep);directory=Path(ctx['directory']);path=directory/'reservoir_stream.csv';apath=directory/'reservoir_stream_exact.csv'
    if path.exists() and apath.exists():return str(path),str(apath)
    model=target(ctx,5);order=np.random.default_rng(public_seed(split,'v5_stream_order')).permutation(len(ctx['truth']))[:200];rows=[];audits=[]
    for request,index in enumerate(order,1):
        started=time.perf_counter();model=model.delete([int(index)]);elapsed=time.perf_counter()-started
        rows.append(dict(dataset='Reuters',seed=split,prep=prep,r_multiple=5,request=request,update_seconds=elapsed,reservoir_hit=model.hit_,path=model.path_))
        if request%100==0:
            audits.append(audit(model,dict(dataset='Reuters',seed=split,prep=prep,r_multiple=5,study='stream',request_type='checkpoint',request=request,n_deleted=request,path=model.path_)))
            pd.DataFrame(rows).to_csv(directory/'reservoir_stream_partial.csv',index=False)
            pd.DataFrame(audits).to_csv(apath,index=False)
        if request%50==0:print(f'v7 stream Reuters seed={split} {prep} request={request}',flush=True)
    pd.DataFrame(rows).to_csv(path,index=False);pd.DataFrame(audits).to_csv(apath,index=False)
    return str(path),str(apath)


def distribution():
    path=OUTPUT/'distributional_test.csv'
    if path.exists():return
    combinations_retained=list(combinations(range(1,12),4));mask_to_index=np.full(4096,-1,int);anchor_values=[]
    x=np.arange(12,dtype=float)[:,None];fixed_seed=seed('distributional_F')
    for index,ids in enumerate(combinations_retained):
        mask_to_index[sum(1<<i for i in ids)]=index
        centres=kmeans_fit(x[list(ids)],2,fixed_seed,n_init=10)['centres']
        anchor_values.append(tuple(np.round(np.sort(centres[:,0]),12)))
    unique,anchor_codes=np.unique(np.asarray(anchor_values),axis=0,return_inverse=True)
    count=200000;arms=[]
    for arm in ('fit_then_delete','fresh_remaining'):
        random=rng('distributional',arm);hist=np.zeros(len(combinations_retained),np.int64)
        for start in range(0,count,10000):
            size=min(10000,count-start)
            if arm=='fit_then_delete':
                keys=random.random((size,12));top=np.argsort(keys,axis=1,kind='stable')[:,-5:][:,::-1]
                selected=top[:,:4].copy();selected=np.where(selected==0,top[:,[4]],selected)
            else:
                keys=random.random((size,11));selected=np.argsort(keys,axis=1,kind='stable')[:,-4:]+1
            masks=np.left_shift(1,selected).sum(1);codes=mask_to_index[masks]
            if np.any(codes<0):raise AssertionError('Invalid retained reservoir')
            hist+=np.bincount(codes,minlength=len(hist))
        arms.append(hist)
    rows=[]
    for identity,counts in [('reservoir',np.asarray(arms)),('anchor_set',np.asarray([np.bincount(anchor_codes,weights=a,minlength=len(unique)) for a in arms]))]:
        active=counts.sum(0)>0;stat,pvalue,df,expected=chi2_contingency(counts[:,active],correction=False)
        rows.append(dict(identity=identity,n=12,r=4,m=2,deleted_record=0,runs_per_arm=count,n_categories=int(active.sum()),chi_square=stat,degrees_of_freedom=df,p_value=pvalue,min_expected=expected.min(),passed=bool(pvalue>.01)))
        pd.DataFrame(dict(identity=np.flatnonzero(active),fit_then_delete=counts[0,active],fresh=counts[1,active])).to_csv(OUTPUT/f'distribution_{identity}_counts.csv',index=False)
    pd.DataFrame(rows).to_csv(path,index=False);print(pd.DataFrame(rows).to_string(index=False),flush=True)


def run_exactness():
    distribution()
    tasks=[(name,split,prep,multiple) for name in DATASETS for split in range(10) for prep in ('DI','PUBLIC') for multiple in (5,10)]
    with ProcessPoolExecutor(max_workers=4,initializer=warm_graph) as executor:
        paths=list(executor.map(exact_job,tasks))
    with ProcessPoolExecutor(max_workers=4,initializer=warm_graph) as executor:
        streams=list(executor.map(stream_job,[(split,prep) for split in range(3) for prep in ('DI','PUBLIC')]))
    pd.concat([pd.read_csv(path) for path in paths]+[pd.read_csv(pair[1]) for pair in streams],ignore_index=True).to_csv(OUTPUT/'exactness.csv',index=False)
    pd.concat([pd.read_csv(pair[0]) for pair in streams],ignore_index=True).to_csv(OUTPUT/'reservoir_stream.csv',index=False)
