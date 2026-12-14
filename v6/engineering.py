from pathlib import Path
import pickle,time,json
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import chi2_contingency
from ..v3.graph import cross_statistics as old_cross
from .protocol import OUTPUT,ROOT,MAIN,prepare
from .factory import Spec,build
from .graph import GraphModel,rows
from .statistics import cross_statistics
from .private import private_rng,sample_indices
from .sampling import joint_replacements

def distributional():
    out=[];n=12;m=3
    for count in (2,3):
        deleted=set(range(count));sets=list(combinations(range(count,n),m));lookup={x:i for i,x in enumerate(sets)};a=np.zeros(len(sets),int);b=a.copy()
        ra=private_rng('joint_distribution',count,'update');rb=private_rng('joint_distribution',count,'fresh')
        for repeat in range(200000):
            anchors=sample_indices(n,m,ra);slots=np.flatnonzero(np.isin(anchors,list(deleted)));ys=joint_replacements(n,anchors,deleted,len(slots),ra);anchors[slots]=ys
            a[lookup[tuple(sorted(anchors))]]+=1
            fresh=sample_indices(n-count,m,rb)+count;b[lookup[tuple(sorted(fresh))]]+=1
        stat,p,dof,_=chi2_contingency(np.vstack((a,b)));out.append(dict(case=f'joint_batch_{count}',runs_per_arm=200000,chi_square=stat,p_value=p,dof=dof,passed=p>.01))
    frame=pd.DataFrame(out);frame.to_csv(OUTPUT/'distributional_test.csv',index=False)
    if not frame.passed.all():raise AssertionError('Pre-registered distributional check failed; no reroll')

def calibrate():
    path=OUTPUT/'dispatcher.json'
    if path.exists():return
    observations=[];xi=[];yi=[];xr=[];yr=[]
    for name in ('Handwritten','MNIST-10k'):
        for strategy,prep in [('PUBLIC','PUBLIC'),('RANDOM','DI')]:
            ctx=prepare(name,0,prep)
            for multiple in (5,20):
                spec=Spec(strategy,prep,multiple);model=build(ctx,ctx['train'],spec,'dispatcher_calibration');n=len(ctx['train'][0])
                for rate in (1/n,.01,.05,.1):
                    deleted=np.random.default_rng(129).permutation(n)[:max(1,round(n*rate))];features=model.cost_features(len(deleted));times={}
                    for mode in ('incremental','rebuild'):
                        measured=[]
                        for rep in range(3):
                            t=time.perf_counter();model.row_delete(deleted,private_rng('dispatcher',name,multiple,rate,rep),mode=mode);measured.append(time.perf_counter()-t)
                        times[mode]=float(np.median(measured))
                    xi.append(features[0]);yi.append(times['incremental']);xr.append(features[1]);yr.append(times['rebuild'])
                    observations.append(dict(dataset=name,strategy=strategy,multiple=multiple,rate=rate,**times))
    def fit(x,y):
        x=np.asarray(x);scale=np.maximum(np.max(x,axis=0),1);coeff,_=nnls(x/scale,np.asarray(y));return (coeff/scale).tolist()
    result=dict(incremental=fit(xi,yi),rebuild=fit(xr,yr),calibration_datasets=['Handwritten','MNIST-10k'],calibration_seed=0,repetitions=3,frozen=True,
        incremental_features=['deleted*V(V+1)/2*k^2','n*sum(d)*expected_hits','n*sum(d)*m*expected_affected_fraction','(m/200)^3','constant'],rebuild_features=['n*sum(d)*m','n*V(V+1)/2*k^2','(m/200)^3','constant'])
    path.write_text(json.dumps(result,indent=2));pd.DataFrame(observations).to_csv(OUTPUT/'dispatcher_calibration.csv',index=False)

def real_audits():
    checks=[]
    for name in MAIN:
        for strategy,prep,multiple in [('PUBLIC','PUBLIC',5),('RANDOM','DI',20),('RANDOM','PUBLIC',20)]:
            ctx=prepare(name,0,prep);model=build(ctx,ctx['train'],Spec(strategy,prep,multiple),'engineering');n=len(ctx['train'][0]);deleted=np.random.default_rng(87).permutation(n)[:max(2,round(.05*n))]
            bs=[model._rows(v,deleted) for v in range(len(ctx['train']))];compiled_equal=True
            for i in range(len(bs)):
                for j in range(i,len(bs)):
                    # V5 rounds each row product before integer accumulation;
                    # batching that exact integer sum cannot change its value.
                    previous=old_cross(bs[i],bs[j])
                    compiled_equal=compiled_equal and np.array_equal(previous,cross_statistics(bs[i],bs[j]))
            a=model.row_delete(deleted,private_rng('engineering',name,prep),mode='incremental');b=model.row_delete(deleted,private_rng('engineering',name,prep),mode='rebuild')
            identical=np.array_equal(a.label(),b.label());difference=float(np.max(abs(a.s0_-b.s0_)));passed=compiled_equal and identical and difference<1e-8
            checks.append(dict(dataset=name,strategy=strategy,prep=prep,multiple=multiple,test='compiled_batch_and_dispatcher',compiled_bit_identical=compiled_equal,labels_identical=identical,max_abs_diff=difference,passed=passed));pd.DataFrame(checks).to_csv(OUTPUT/'engineering_exactness.csv',index=False)
            if not passed:raise AssertionError(checks[-1])
            print('v6 engineering exact:',name,strategy,prep,flush=True)

def run_engineering():
    distributional();real_audits();calibrate()
