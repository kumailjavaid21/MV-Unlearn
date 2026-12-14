"""Privileged model training; attackers receive only released-model statistics."""
from copy import copy
from pathlib import Path
import pickle
import time
import numpy as np
from scipy.spatial.distance import cdist
from .protocol import OUTPUT
from .graph import GraphModel,PROFILE
from .anchors import public_seed,key,public_anchors,public_initial,kmeans_fit,dp_fit,q_fit,q_delete,nonprivate_downdate
from .private_noise import noise_seed

def public_cache(ctx,m,output=OUTPUT):
    directory=Path(output)/'jobs'/f'{ctx["dataset"]}_{ctx["seed"]}'; path=directory/f'public_{m}.pkl'
    if path.exists():
        with path.open('rb') as f:return pickle.load(f)
    t=time.perf_counter(); anchors=public_anchors(ctx['public'],m,ctx['seed'],ctx['n_init'])
    result=dict(anchors=anchors,seconds=time.perf_counter()-t)
    with path.open('wb') as f:pickle.dump(result,f,protocol=5)
    return result

def build(ctx,views,strategy,rho=0.,g_scale=0.,fit_seed=None,scope='target',m=None,spectral_seed=None,initial=None,offsets=None):
    m=m or ctx['n_anchors']; fit_seed=ctx['seed'] if fit_seed is None else fit_seed
    spectral_seed=public_seed(ctx['seed'],'spectral') if spectral_seed is None else spectral_seed
    started=time.perf_counter()
    if strategy=='NONPRIVATE':
        states=[kmeans_fit(x,m,public_seed(fit_seed,'anchor',v),ctx['n_init'],None if initial is None else initial[v]) for v,x in enumerate(views)]
        anchors=[s['centres'] for s in states]
    elif strategy=='PUBLIC':
        anchors=public_cache(ctx,m)['anchors']; states=None
    else:
        start=public_initial(ctx['public'],m,fit_seed) if initial is None else initial
        if strategy=='DP':
            private_scope=(ctx['dataset'],ctx['seed'],key(strategy,rho,g_scale),scope)
            anchors,states=dp_fit(views,start,ctx['radii'],rho,noise_seed(private_scope))
        elif strategy=='Q':anchors,states=q_fit(views,start,ctx['radii'],g_scale,fit_seed,offsets)
        else:raise ValueError(strategy)
    anchor_seconds=time.perf_counter()-started
    model=GraphModel(ctx['n_clusters'],spectral_seed,anchors)
    model.anchor_state_=states; model.strategy_=strategy; model.rho_=rho; model.g_scale_=g_scale; model.fit_seed_=fit_seed
    if strategy=='NONPRIVATE':
        model.anchor_iterations_=max(s['iterations'] for s in states); model.anchor_converged_=all(s['converged'] for s in states)
    else:model.anchor_iterations_=5 if strategy in ('DP','Q') else 0
    model.profile_['anchor_seconds']=anchor_seconds
    model.fit(views)
    return model

def matched_np(ctx,original,views,deleted,scope='matched'):
    deleted=np.asarray(deleted,int); keep=np.ones(len(views[0]),bool); keep[deleted]=False
    starts=[]
    for v,(state,x) in enumerate(zip(original.anchor_state_,views)):
        initial=state['initial'].copy(); ids=state['initial_ids']
        if ids is not None:
            changed=np.flatnonzero(~keep[ids])
            if len(changed):initial[changed]=x[keep][cdist(initial[changed],x[keep]).argmin(1)]
        starts.append(initial)
    return build(ctx,[x[keep] for x in views],'NONPRIVATE',fit_seed=original.fit_seed_,scope=scope,
                 m=original.n_anchors,spectral_seed=original.seed,initial=starts)

def update(ctx,original,views,deleted,method,scope='delete'):
    deleted=np.asarray(deleted,int); keep=np.ones(len(views[0]),bool); keep[deleted]=False
    if method=='NO-UNLEARN':
        model=copy(original); model.labels_=original.labels_[keep]; model.u_=original.u_[keep]
        model.n_iter_=0; model.profile_={name:0. for name in PROFILE}; model.profile_['fusion_iterations']=0
        return model,False,[]
    if original.strategy_=='DP':
        # Reserve a distinct private stream even though frozen-anchor ROW-DELETE
        # draws no new noise; refreshes would consume this request's own stream.
        noise_seed((ctx['dataset'],ctx['seed'],key('DP',original.rho_),scope,'request'))
    if method in ('ROW-DELETE','GRAPH-DOWNDATE'):return original.row_delete(deleted),False,[]
    if method=='WARM-START':
        model=build(ctx,[x[keep] for x in views],'NONPRIVATE',fit_seed=original.fit_seed_,
                    m=original.n_anchors,initial=original.anchors_,scope=scope,spectral_seed=original.seed)
        return model,False,[]
    if method=='ANCHOR-DOWNDATE':
        t=time.perf_counter(); anchors,states,nchecked=nonprivate_downdate(original.anchor_state_,views,deleted,1)
        seconds=time.perf_counter()-t
        model=GraphModel(original.n_clusters,original.seed,anchors)
        model.strategy_='NONPRIVATE'; model.rho_=0.; model.g_scale_=0.; model.fit_seed_=original.fit_seed_
        model.anchor_state_=states; model.anchor_iterations_=1; model.anchor_converged_=all(s['converged'] for s in states)
        model.n_rechecked_=nchecked; model.profile_['anchor_seconds']=seconds; model.fit([x[keep] for x in views])
        locality=[]
        for v,(before,after,b0,b1) in enumerate(zip(original.anchors_,anchors,original.b_raw_,model.b_raw_)):
            moved=float((np.linalg.norm(after-before,axis=1)>1e-12).mean())
            diff=(b0[keep]-b1).tocsr(); diff.data[np.abs(diff.data)<1e-12]=0; diff.eliminate_zeros()
            unchanged=float((np.diff(diff.indptr)==0).mean())
            locality.append(dict(view=v,fraction_anchors_moved=moved,predicted_unchanged=(1-moved)**6,observed_unchanged=unchanged))
        return model,False,locality
    if method=='Q-DELETE':
        t=time.perf_counter(); anchors,state,trigger=q_delete(original.anchor_state_,views,deleted); seconds=time.perf_counter()-t
        if not trigger:
            model=original.row_delete(deleted); model.anchor_state_=state
            model.profile_['anchor_seconds']+=seconds
        else:
            model=GraphModel(original.n_clusters,original.seed,anchors)
            model.strategy_='Q'; model.rho_=0.; model.g_scale_=original.g_scale_; model.fit_seed_=original.fit_seed_
            model.anchor_state_=state; model.anchor_iterations_=5; model.profile_['anchor_seconds']=seconds
            model.fit([x[keep] for x in views])
        return model,trigger,[]
    raise ValueError(method)
