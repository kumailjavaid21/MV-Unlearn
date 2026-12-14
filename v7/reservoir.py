from copy import copy
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from ..v3.anchors import kmeans_fit, public_seed
from ..v5.graph import RowCache
from ..v6.graph import GraphModel
from ..v6.factory import Spec, anchor_count
from .common import SPECS
from .private import KeyBank, seed


def alignment(views, anchors):
    m = len(anchors[0])
    assignments = [cdist(x, a, 'sqeuclidean').argmin(1) for x, a in zip(views, anchors)]
    permutations = [np.arange(m)]
    for other in assignments[1:]:
        counts = np.zeros((m,m), np.int64)
        np.add.at(counts, (assignments[0], other), 1)
        rows, columns = linear_sum_assignment(-counts)
        permutations.append(columns[np.argsort(rows)])
    return permutations


def lift_graph(graph, original_views, deleted):
    n = len(original_views[0])
    active = np.array([i for i in range(n) if i not in deleted], int)
    for cache in graph.caches_:
        indices = np.zeros((n, cache.width()), int)
        distances = np.zeros(indices.shape)
        indices[active], distances[active] = cache.order, cache.distances
        cache.order, cache.distances = indices, distances
    graph.views_, graph.n_original_, graph.deleted_ = original_views, n, set(deleted)
    return graph


class Reservoir:
    def __init__(self, ctx, views, ids, m, multiple, scope='target', bank=None):
        self.dataset, self.prep, self.split_seed = ctx['dataset'], ctx['prep'], int(ctx['seed'])
        self.n_clusters, self.n_init = ctx['n_clusters'], ctx['n_init']
        self.m, self.multiple = int(m), int(multiple)
        self.views_, self.ids_ = views, np.asarray(ids, int)
        self.seed = public_seed(self.split_seed, 'spectral')
        # One priority per record for a fit: reservoirs are nested across r and
        # shared across preps. FRESH/shadow scopes supply independent priorities.
        self.bank = bank or KeyBank((self.dataset,self.split_seed,scope), SPECS[self.dataset][0])
        self.deleted_ = set()
        self.rebuilds_, self.requests_ = 0, 0
        self.graph_ = None

    def _metadata(self,graph):
        graph.spec_=Spec('RESERVOIR',self.prep,20)
        graph.anchor_state_=None
        graph.fit_seed_=self.split_seed
        graph.m_cap_reason_='v7_fixed_capacity'

    def _anchors(self, active):
        chosen = self.bank.top(self.ids_[active], self.multiple*self.m)
        positions = active[chosen]
        reservoir = [x[positions] for x in self.views_]
        anchors, iterations, converged = [], 0, True
        for view, x in enumerate(reservoir):
            state = kmeans_fit(x, self.m, seed('reservoir_F',self.dataset,self.split_seed,self.m,view), self.n_init)
            anchors.append(state['centres'])
            iterations = max(iterations, state['iterations'])
            converged = converged and state['converged']
        return positions, anchors, alignment(reservoir, anchors), iterations, converged

    def _fit_graph(self):
        started = time.perf_counter()
        active = np.array([i for i in range(len(self.ids_)) if i not in self.deleted_], int)
        positions, anchors, permutations, iterations, converged = self._anchors(active)
        anchor_seconds = time.perf_counter()-started
        graph = GraphModel(self.n_clusters, self.seed, anchors, permutations=permutations, dynamic_alignment=False)
        self._metadata(graph)
        graph.anchor_iterations_, graph.anchor_converged_ = iterations, converged
        graph.profile_['anchor_seconds'] = anchor_seconds
        graph.fit([x[active] for x in self.views_])
        self.graph_ = lift_graph(graph, self.views_, self.deleted_) if self.deleted_ else graph
        self.reservoir_ = positions
        self.reservoir_set_ = frozenset(map(int, positions))
        return self

    def fit(self):
        return self._fit_graph()

    def delete(self, requests, mode='auto'):
        requests = np.asarray(requests, int)
        if len(set(map(int, requests))) != len(requests) or any(int(i) in self.deleted_ or i<0 or i>=len(self.ids_) for i in requests):
            raise ValueError('Invalid or repeated deletion')
        result = copy(self)
        result.deleted_ = self.deleted_ | set(map(int, requests))
        result.requests_ += len(requests)
        result.hit_ = any(int(i) in self.reservoir_set_ for i in requests)
        result.hit_fraction_ = float(np.mean([int(i) in self.reservoir_set_ for i in requests]))
        if result.hit_:
            result._fit_graph()
            result.rebuilds_ += 1
            result.path_ = 'rebuild_reservoir_hit'
        else:
            result.graph_ = self.graph_.row_delete(requests, mode=mode)
            result.path_ = result.graph_.dispatcher_path_
        return result

    def cold(self):
        result = copy(self)
        return result._fit_graph()

    def label(self):
        return self.graph_.label()

    def full_features(self, views):
        return self.graph_.full_features(views)

    def predict_membership(self, views):
        return self.graph_.predict_membership(views)

    def released(self):
        return self.graph_.released()


def fit(ctx, multiple=5, m=None, scope='target', views=None, ids=None):
    m = anchor_count(ctx, Spec('RANDOM',ctx['prep'],20))[0] if m is None else m
    views = ctx['train'] if views is None else views
    ids = ctx['train_ids'] if ids is None else ids
    return Reservoir(ctx, views, ids, m, multiple, scope).fit()
