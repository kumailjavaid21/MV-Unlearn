from copy import copy, deepcopy
from itertools import combinations
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import adjusted_rand_score
from ..models.mvfcm import statistics
from .fuzzy import MVFCM
from .anchor import MVAnchor

def retained(views, deleted=(), drop_view=-1):
    keep = np.ones(len(views[0]),bool); keep[np.asarray(deleted,dtype=int)] = False
    active = [v for v in range(len(views)) if v != drop_view]
    return [views[v][keep] for v in active], keep, active

def initialisation(model, views, deleted=(), drop_view=-1):
    remaining, keep, active = retained(views,deleted,drop_view)
    starts=[]
    for v,x in zip(active,remaining):
        start=model.initial_centres_[v].copy()
        ids=model.initial_ids_[v] if model.initial_ids_ is not None else None
        if ids is not None:
            replace=np.flatnonzero(~keep[np.asarray(ids)])
            if len(replace):
                nearest=cdist(start[replace],x,'sqeuclidean').argmin(1)
                start[replace]=x[nearest]
        starts.append(start)
    return starts

def fresh(model, remaining, seed=None):
    seed = model.seed if seed is None else seed
    if isinstance(model,MVFCM):
        return MVFCM(model.n_clusters,seed,m=model.m).fit(remaining)
    return MVAnchor(model.n_clusters,seed,n_anchors=model.n_anchors).fit(remaining)

def matched(model, views, deleted=(), drop_view=-1):
    remaining,_,_=retained(views,deleted,drop_view)
    starts=initialisation(model,views,deleted,drop_view)
    if isinstance(model,MVFCM):
        return MVFCM(model.n_clusters,model.seed,m=model.m).fit(remaining,init_centres=starts)
    return MVAnchor(model.n_clusters,model.seed,n_anchors=model.n_anchors).fit(remaining,init_centres=starts,align=False)

def noise_floor(model, remaining, seeds, record=None):
    labels=[]
    for seed in seeds:
        fitted=fresh(model,remaining,seed)
        labels.append(fitted.labels_.copy())
        if record: record(fitted,'noise_floor',noise_seed=seed)
    return float(np.mean([adjusted_rand_score(a,b) for a,b in combinations(labels,2)]))

def fuzzy_update(model, views, deleted=(), drop_view=-1, method='WARM-START', budget=3):
    remaining,keep,active=retained(views,deleted,drop_view)
    if method=='NO-UNLEARN':
        old=deepcopy(model); old.u_=old.u_[keep]; old.labels_=old.labels_[keep]
        old.n_iter_=0
        return old
    weights=model.weights_[active].copy(); weights/=weights.sum()
    params=dict(n_clusters=model.n_clusters,seed=model.seed,m=model.m,max_iter=1000 if method=='WARM-START' else budget)
    stats=None
    if method=='STAT-DOWNDATE':
        ds,dn=statistics([x[np.asarray(deleted,dtype=int)] for x in views],model.u_[np.asarray(deleted,dtype=int)],model.m)
        stats=([model.s_[v]-ds[v] for v in active],model.n_-dn)
    elif method!='WARM-START': raise ValueError(method)
    return MVFCM(**params).fit(remaining,init_u=model.u_[keep],init_weights=weights,init_stats=stats)
