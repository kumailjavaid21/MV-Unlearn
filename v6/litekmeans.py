"""Lloyd updates and restart selection matching the official litekmeans math."""
from types import SimpleNamespace
import numpy as np

def cluster(x,k,seed,starts=None):
    rng=np.random.RandomState(seed);best=None;n=len(x);aa=np.sum(x*x,axis=1)
    for rep in range(10):
        ids=rng.choice(n,k,replace=False) if starts is None else starts[:,rep]
        centres=x[ids].copy();previous=None;converged=False
        for iteration in range(100):
            d=np.sum(centres*centres,axis=1)[None,:]-2*(x@centres.T);labels=np.argmin(d,axis=1)
            missing=np.setdiff1d(np.arange(k),np.unique(labels))
            if len(missing):
                worst=np.argsort(-(aa+d[np.arange(n),labels]),kind='stable')[:len(missing)];labels[worst]=missing
            new=np.zeros_like(centres);np.add.at(new,labels,x);new/=np.bincount(labels,minlength=k)[:,None];centres=new
            if previous is not None and np.array_equal(previous,labels):converged=True;break
            previous=labels.copy()
        if iteration==99:d=np.sum(centres*centres,axis=1)[None,:]-2*(x@centres.T)
        # Official litekmeans ranks restarts by SUM OF EUCLIDEAN distances,
        # although its assignments/centroid updates minimise squared distance.
        objective=float(np.sqrt(np.maximum(aa+d[np.arange(n),labels],0)).sum())
        if best is None or objective<best.inertia_:best=SimpleNamespace(labels_=labels.copy(),cluster_centers_=centres.copy(),inertia_=objective,n_iter_=iteration+1,converged_=converged)
    return best
