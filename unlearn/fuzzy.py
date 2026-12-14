"""MVFCM deletion, retaining original coordinates for cached preprocessing."""
from copy import deepcopy
import numpy as np
from ..models.mvfcm import MVFCM, statistics

def subtract_statistics(model, deleted_views, deleted_u):
    ds, dn = statistics(deleted_views, deleted_u, model.m)
    return [s - delta for s, delta in zip(model.s_, ds)], model.n_ - dn

def unlearn_fuzzy(model, views, deleted=(), drop_view=None, method='RETRAIN', budget=3):
    deleted = np.asarray(deleted, dtype=int)
    if not len(deleted) and drop_view is None:
        return deepcopy(model)
    keep = np.ones(len(views[0]), bool)
    keep[deleted] = False
    indices = [i for i in range(len(views)) if i != drop_view]
    if not indices:
        raise ValueError('Cannot delete the last view')
    if method == 'NO-UNLEARN':
        # Predictions and centres retain the original model, including a removed view.
        old = deepcopy(model)
        old.u_, old.labels_ = old.u_[keep], old.labels_[keep]
        return old
    remaining = [views[i][keep] for i in indices]
    params = dict(n_clusters=model.n_clusters, seed=model.seed, m=model.m, p=model.p,
                  tol=model.tol, max_iter=model.max_iter)
    if method == 'RETRAIN':
        return MVFCM(**params).fit(remaining)
    w = model.weights_[indices].copy()
    w /= w.sum()
    if method == 'WARM-START':
        return MVFCM(**params).fit(remaining, init_u=model.u_[keep], init_weights=w)
    if method != 'STAT-DOWNDATE' or budget < 1:
        raise ValueError('Unknown method or invalid budget')
    stats_s, stats_n = subtract_statistics(model, [x[deleted] for x in views], model.u_[deleted])
    params['max_iter'] = budget
    return MVFCM(**params).fit(remaining, init_u=model.u_[keep], init_weights=w,
                              init_stats=([stats_s[i] for i in indices], stats_n))
