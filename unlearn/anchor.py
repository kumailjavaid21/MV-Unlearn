from copy import deepcopy
import numpy as np
from ..models.mvanchor import MVAnchor, graph_statistics, subtract_graph

def unlearn_anchor(model, views, deleted=(), drop_view=None, method='RETRAIN'):
    deleted = np.asarray(deleted, dtype=int)
    if not len(deleted) and drop_view is None:
        return deepcopy(model)
    keep = np.ones(len(views[0]), bool)
    keep[deleted] = False
    indices = [i for i in range(len(views)) if i != drop_view]
    if not indices:
        raise ValueError('Cannot delete the last view')
    if method == 'NO-UNLEARN':
        old = deepcopy(model)
        old.b_, old.u_, old.labels_ = old.b_[keep], old.u_[keep], old.labels_[keep]
        old.b_views_ = [b[keep] for b in old.b_views_]
        old.row_degree_ = old.row_degree_[keep]
        return old
    remaining = [views[i][keep] for i in indices]
    params = dict(n_clusters=model.n_clusters, seed=model.seed,
                  max_anchors=model.max_anchors, neighbors=model.neighbors)
    if method == 'RETRAIN':
        return MVAnchor(**params).fit(remaining)
    if method == 'WARM-START':
        return MVAnchor(**params).fit(remaining, init_anchors=[model.anchors_[i] for i in indices])
    if method != 'GRAPH-DOWNDATE':
        raise ValueError('Unknown anchor deletion method')
    old = deepcopy(model)
    old.anchors_ = [old.anchors_[i] for i in indices]
    old.b_views_ = [old.b_views_[i][keep] for i in indices]
    old.weights_ = np.full(len(indices), 1 / len(indices))
    if drop_view is None:
        old.b_ = old.b_[keep]
        old.s0_, old.degree_ = subtract_graph(model.s0_, model.b_[deleted])
    else:
        old.b_ = sum(w * b for w, b in zip(old.weights_, old.b_views_))
        old.s0_, old.degree_ = graph_statistics(old.b_)
    old.row_degree_ = old.b_.sum(1)
    return old.spectral()
