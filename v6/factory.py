from dataclasses import dataclass
from pathlib import Path
from copy import copy
import pickle,time
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from ..v3.anchors import public_seed,kmeans_fit,public_anchors,nonprivate_downdate
from ..v4.cache import cache_lock
from .graph import GraphModel,nearest,coupled_rebuild
from .private import private_rng,sample_indices

@dataclass(frozen=True)
class Spec:
    strategy:str
    prep:str='PUBLIC'
    multiple:int=5
    pipeline:str='MVAG'
    k:int=5
    alpha:float=1.
    def key(self):return f'{self.pipeline}_{self.strategy}_{self.prep}_{self.multiple}c_k{self.k}_a{self.alpha:g}'
    @property
    def anchor_type(self):return {'NONPRIVATE':'kmeans','PUBLIC':'public','RANDOM':'random'}[self.strategy]

MAIN_SPECS=[Spec(strategy,prep,multiple) for multiple in (5,20) for strategy,prep in [('NONPRIVATE','PUBLIC'),('PUBLIC','PUBLIC'),('RANDOM','DI'),('RANDOM','PUBLIC')]]

def anchor_count(ctx,spec):
    requested=spec.multiple*ctx['n_clusters'];caps={'requested':requested,'cap_1000':1000,'train_floor_n_over_5':len(ctx['train'][0])//5}
    if spec.strategy=='PUBLIC':caps['public_floor_n_over_2']=len(ctx['public'][0])//2
    m=min(caps.values());return m,';'.join(k for k,v in caps.items() if v==m)

def public_cache(ctx,m):
    path=Path(ctx['directory'])/f'public_{m}.pkl'
    with cache_lock(path):
        if path.exists():
            with path.open('rb') as f:return pickle.load(f)
        centres=public_anchors(ctx['public'],m,ctx['seed'],ctx['n_init']);labels=[nearest(x,a)[0][:,0] for x,a in zip(ctx['public'],centres)];perms=[np.arange(m)]
        for assignment in labels[1:]:
            counts=np.zeros((m,m),np.int64);np.add.at(counts,(labels[0],assignment),1);r,c=linear_sum_assignment(-counts);perms.append(c[np.argsort(r)])
        value=(centres,perms)
        with path.open('wb') as f:pickle.dump(value,f,protocol=5)
        return value

def build(ctx,views,spec,scope,fit_seed=None,m=None,initial=None,spectral_seed=None):
    t=time.perf_counter();m=anchor_count(ctx,spec)[0] if m is None else m;fit_seed=ctx['seed'] if fit_seed is None else fit_seed
    state=None;ids=None;perms=None
    if spec.strategy=='NONPRIVATE':
        state=[kmeans_fit(x,m,public_seed(fit_seed,'anchor',v),ctx['n_init'],None if initial is None else initial[v]) for v,x in enumerate(views)];anchors=[s['centres'] for s in state]
    elif spec.strategy=='PUBLIC':anchors,perms=public_cache(ctx,m)
    else:
        ids=sample_indices(len(views[0]),m,private_rng(ctx['identifier'],spec.key(),scope,'selection'));anchors=[x[ids] for x in views]
    seed=public_seed(ctx['seed'],'spectral') if spectral_seed is None else spectral_seed
    if spec.pipeline=='LSC':
        from .lsc import LSCModel
        model=LSCModel(ctx['n_clusters'],seed,anchors,alpha=spec.alpha)
        model.anchor_ids_=ids
        if spec.alpha==0:
            from .lsc_study import choose_alpha
            model.alpha,model.alpha_grid_=choose_alpha(ctx['public'],anchors,ctx['n_clusters'])
            model.alpha_public_=ctx['public']
    else:model=GraphModel(ctx['n_clusters'],seed,anchors,permutations=perms,dynamic_alignment=spec.strategy=='NONPRIVATE',anchor_ids=ids,k=spec.k)
    model.spec_=spec;model.anchor_state_=state;model.fit_seed_=fit_seed;model.m_cap_reason_=anchor_count(ctx,spec)[1]
    model.anchor_iterations_=max(s['iterations'] for s in state) if state is not None else 0
    model.anchor_converged_=all(s['converged'] for s in state) if state is not None else True
    model.profile_['anchor_seconds']=time.perf_counter()-t
    return model.fit(views)

def label(model):
    t=time.perf_counter()
    if model.spec_.pipeline=='MVAG':model.label()
    return time.perf_counter()-t

def fixed_rebuild(original,views):
    if original.spec_.pipeline=='LSC':
        from .lsc import LSCModel
        result=LSCModel(original.n_clusters,original.seed,original.anchors_,original.alpha)
    else:result=GraphModel(original.n_clusters,original.seed,original.anchors_,permutations=original.permutations_,dynamic_alignment=original.dynamic_alignment,k=original.k)
    for attr in ('spec_','anchor_state_','fit_seed_','m_cap_reason_'):setattr(result,attr,getattr(original,attr))
    return result.fit(views)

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
    return build(ctx,remaining,original.spec_,scope,fit_seed=original.fit_seed_,m=original.n_anchors,initial=starts)

def update(ctx,original,views,deleted,method,scope,mode='auto'):
    if method in ('ROW-DELETE','GRAPH-DOWNDATE','R-DELETE'):
        rng=private_rng(ctx['identifier'],original.spec_.key(),scope,'replacement') if method=='R-DELETE' else None
        return original.row_delete(deleted,rng=rng,guard=method=='ROW-DELETE',mode=mode if method!='GRAPH-DOWNDATE' else 'incremental')
    if method=='LSC-DELETE':return original.row_delete(deleted)
    if method=='NO-UNLEARN':
        result=copy(original);result.profile_={k:0. for k in original.profile_};result.events_=[];result.n_iter_=0
        if original.spec_.pipeline=='MVAG':result.deleted_=original.deleted_|set(map(int,deleted));result.labels_=None;result.u_=None
        else:
            keep=np.ones(len(views[0]),bool);keep[deleted]=False;result.labels_=original.labels_[keep];result.u_=original.u_[keep]
        return result
    if method=='ANCHOR-DOWNDATE':
        t=time.perf_counter();centres,state,checked=nonprivate_downdate(original.anchor_state_,views,deleted,1);anchor_seconds=time.perf_counter()-t
        keep=np.ones(len(views[0]),bool);keep[deleted]=False
        model=GraphModel(original.n_clusters,original.seed,centres,dynamic_alignment=True,k=original.spec_.k)
        model.spec_=original.spec_;model.anchor_state_=state;model.fit_seed_=original.fit_seed_;model.m_cap_reason_=original.m_cap_reason_
        model.n_rechecked_=checked;model.anchor_iterations_=1;model.anchor_converged_=all(s['converged'] for s in state);model.profile_['anchor_seconds']=anchor_seconds
        return model.fit([x[keep] for x in views])
    raise ValueError(method)
