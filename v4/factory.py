from dataclasses import dataclass
from copy import copy
from pathlib import Path
import pickle
import time
import numpy as np
from scipy.spatial.distance import cdist
from ..v3.anchors import kmeans_fit,public_anchors,public_initial,public_seed,scales,gaussian_statistics,nonprivate_downdate
from ..v3.private_noise import noise_seed as existing_noise_seed
from ..v3.protocol import OUTPUT as V3_OUTPUT
from ..v2.anchor import hard_statistics
from ..v3.graph import PROFILE
from .protocol import anchor_count
from .mvag import GraphModel

@dataclass(frozen=True)
class Spec:
    strategy:str
    rho:float=0.
    T:int=1
    pipeline:str='MVAG'
    alpha:float=1.
    def key(self):return f'{self.pipeline}_{self.strategy}_r{self.rho:g}_T{self.T}_a{self.alpha:g}'

MAIN_SPECS=[Spec('NONPRIVATE'),Spec('PUBLIC'),*[Spec('DP-REFINE',r) for r in (.25,1.,4.)],Spec('DP-LLOYD-5',1.,5)]

def public_cache(ctx,m):
    from .cache import cache_lock
    with cache_lock(Path(ctx['directory'])/f'public_m{m}.pkl'):return _public_cache(ctx,m)

def _public_cache(ctx,m):
    path=Path(ctx['directory'])/f'public_m{m}.pkl'
    if path.exists():
        with path.open('rb') as f:return pickle.load(f)
    result=public_anchors(ctx['public'],m,ctx['seed'],ctx['n_init'])
    with path.open('wb') as f:pickle.dump(result,f,protocol=5)
    return result

def dp_steps(views,initial,radii,rho,T,seed_value):
    rng=np.random.default_rng(seed_value);sigma_s,sigma_c=scales(radii,rho,T);centres=[a.copy() for a in initial]
    for _ in range(T):
        for v,x in enumerate(views):
            labels=cdist(x,centres[v],'sqeuclidean').argmin(1)
            sums,counts=hard_statistics(x,labels,len(centres[v]))
            noisy_sums,noisy_counts=gaussian_statistics(sums,counts,sigma_s[v],sigma_c,rng)
            active=noisy_counts>=5;centres[v][active]=noisy_sums[active]/noisy_counts[active,None]
            norm=np.linalg.norm(centres[v],axis=1);centres[v]*=np.minimum(1,radii[v]/np.maximum(norm,1e-300))[:,None]
    return centres

def anchors(ctx,views,spec,fit_seed,scope,initial=None):
    m,reason=anchor_count(ctx,spec.strategy)
    if m<ctx['n_clusters']:raise ValueError(f'infeasible_m_lt_c: m={m}, c={ctx["n_clusters"]}, {reason}')
    t=time.perf_counter();state=None
    if spec.strategy=='NONPRIVATE':
        state=[kmeans_fit(x,m,public_seed(fit_seed,'anchor',v),ctx['n_init'],None if initial is None else initial[v]) for v,x in enumerate(views)]
        centres=[s['centres'] for s in state]
    elif spec.strategy=='PUBLIC':centres=public_cache(ctx,m)
    else:
        start=public_cache(ctx,m) if spec.strategy=='DP-REFINE' else public_initial(ctx['public'],m,fit_seed)
        private_scope=('v4',ctx['identifier'],spec.key(),scope)
        private_seed=existing_noise_seed(private_scope,output=V3_OUTPUT)
        centres=dp_steps(views,start,ctx['radii'],spec.rho,spec.T,private_seed)
    return centres,state,time.perf_counter()-t,m,reason

def build(ctx,views,spec,scope,fit_seed=None,initial=None,spectral_n_init=3,spectral_seed=None):
    fit_seed=ctx['seed'] if fit_seed is None else fit_seed
    centres,state,seconds,m,reason=anchors(ctx,views,spec,fit_seed,scope,initial)
    seed=public_seed(ctx['seed'],'spectral') if spectral_seed is None else spectral_seed
    if spec.pipeline=='MVAG':model=GraphModel(ctx['n_clusters'],seed,centres,spectral_n_init=spectral_n_init)
    else:
        from .lsc import LSCModel
        model=LSCModel(ctx['n_clusters'],seed,centres,spec.alpha)
    model.spec_=spec;model.anchor_state_=state;model.fit_seed_=fit_seed;model.m_cap_reason_=reason
    model.anchor_iterations_=max(s['iterations'] for s in state) if state is not None else spec.T if spec.rho else 0
    model.anchor_converged_=all(s['converged'] for s in state) if state is not None else True
    model.profile_['anchor_seconds']=seconds
    return model.fit(views)

def matched(ctx,original,views,deleted,scope):
    keep=np.ones(len(views[0]),bool);keep[np.asarray(deleted,int)]=False;remaining=[x[keep] for x in views]
    if original.spec_.strategy!='NONPRIVATE':return fixed_rebuild(original,remaining)
    starts=[]
    for state,x in zip(original.anchor_state_,views):
        start=state['initial'].copy();ids=state['initial_ids']
        if ids is not None:
            replace=np.flatnonzero(~keep[ids])
            if len(replace):start[replace]=x[keep][cdist(start[replace],x[keep]).argmin(1)]
        starts.append(start)
    return build(ctx,remaining,original.spec_,scope,fit_seed=original.fit_seed_,initial=starts)

def fixed_rebuild(original,remaining):
    if original.spec_.pipeline=='MVAG':model=GraphModel(original.n_clusters,original.seed,original.anchors_)
    else:
        from .lsc import LSCModel
        model=LSCModel(original.n_clusters,original.seed,original.anchors_,original.spec_.alpha)
    for name in ('spec_','anchor_state_','fit_seed_','m_cap_reason_'):setattr(model,name,getattr(original,name))
    return model.fit(remaining)

def update(ctx,original,views,deleted,method,scope):
    keep=np.ones(len(views[0]),bool);keep[np.asarray(deleted,int)]=False
    if method=='NO-UNLEARN':
        model=copy(original);model.labels_=original.labels_[keep];model.u_=original.u_[keep];model.n_iter_=0
        model.profile_={name:0. for name in PROFILE};model.profile_['fusion_iterations']=0
        return model
    if original.spec_.rho:existing_noise_seed(('v4',ctx['identifier'],original.spec_.key(),scope,'request'),output=V3_OUTPUT)
    if method in ('ROW-DELETE','GRAPH-DOWNDATE','LSC-DELETE'):return original.row_delete(deleted)
    if method=='WARM-START':return build(ctx,[x[keep] for x in views],original.spec_,scope,fit_seed=original.fit_seed_,initial=original.anchors_)
    if method=='ANCHOR-DOWNDATE':
        t=time.perf_counter();centres,state,checked=nonprivate_downdate(original.anchor_state_,views,deleted,1);seconds=time.perf_counter()-t
        model=GraphModel(original.n_clusters,original.seed,centres)
        model.spec_=original.spec_;model.anchor_state_=state;model.fit_seed_=original.fit_seed_;model.m_cap_reason_=original.m_cap_reason_
        model.anchor_iterations_=1;model.anchor_converged_=all(s['converged'] for s in state);model.n_rechecked_=checked
        model.profile_['anchor_seconds']=seconds
        return model.fit([x[keep] for x in views])
    raise ValueError(method)
