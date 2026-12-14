"""v6 graph semantics with compact caches and owned, mutable delete history."""
from copy import copy
import json
import time

import numpy as np
from scipy.spatial.distance import cdist

from ..v3.graph import PROFILE
from ..v5.graph import RowCache
from ..v6.graph import GraphModel, nearest as previous_nearest, rows
from ..v6.protocol import OUTPUT as V6_OUTPUT
from ..v6.statistics import cross_statistics


def nearest(features, anchors, k):
    order, distances = previous_nearest(features, anchors, k)
    return order.copy(), distances


def cache_depth(cache):
    depth = 0
    while cache.parent is not None:
        depth += 1
        cache = cache.parent
    return depth


def stable_index_lift(graph, views, deleted):
    size = len(views[0])
    retained = np.fromiter((i for i in range(size) if i not in deleted), int, count=size - len(deleted))
    for cache in graph.caches_:
        order = np.zeros((size, cache.width()), dtype=int)
        distance = np.zeros(order.shape)
        order[retained], distance[retained] = cache.order, cache.distances
        cache.order, cache.distances = order, distance
    graph.views_ = views
    graph.n_original_ = size
    graph.deleted_ = deleted
    return graph


def replacements(n, occupied, removed, count, rng):
    if n - len(occupied) - len(removed) + sum(i in removed for i in occupied) < count:
        raise ValueError('Not enough retained non-anchors')
    selected = set()
    ordered = []
    while len(ordered) < count:
        record = int(rng.integers(n))
        if record not in occupied and record not in removed and record not in selected:
            selected.add(record)
            ordered.append(record)
    return ordered


class CompactGraph(GraphModel):
    def fit(self, views):
        start = time.perf_counter()
        self.views_, self.n_original_ = views, len(views[0])
        self.caches_ = [RowCache(*nearest(x, a, self.k)) for x, a in zip(views, self.anchors_)]
        matrices = [rows(cache.order, cache.distances, self.n_anchors) for cache in self.caches_]
        n_views = len(views)
        self.cross_ = [[None] * n_views for _ in views]
        for i in range(n_views):
            for j in range(i, n_views):
                matrix = cross_statistics(matrices[i], matrices[j])
                self.cross_[i][j] = matrix
                self.cross_[j][i] = matrix.T
        self.overlap_ = []
        if self.dynamic_alignment:
            first = self.caches_[0].order[:, 0]
            for cache in self.caches_:
                counts = np.zeros((self.n_anchors, self.n_anchors), dtype=np.int64)
                np.add.at(counts, (first, cache.order[:, 0]), 1)
                self.overlap_.append(counts)
        if self.permutations_ is None:
            self.permutations_ = [np.arange(self.n_anchors) for _ in views]
        self.profile_['row_seconds'] += time.perf_counter() - start
        return self.downstream()

    def fork_owned(self, deletion_history):
        """Copy writable numerical state and share the one owned ID set."""
        result = copy(self)
        result.anchors_ = [a.copy() for a in self.anchors_]
        result.anchor_ids_ = None if self.anchor_ids_ is None else self.anchor_ids_.copy()
        result.anchor_slots_ = self.anchor_slots_.copy()
        result.deleted_ = deletion_history
        result.caches_ = [RowCache(parent=c.parent if c.parent is not None and not c.overrides else c)
                          for c in self.caches_]
        n_views = len(self.cross_)
        result.cross_ = [[None] * n_views for _ in self.cross_]
        for i in range(n_views):
            for j in range(i, n_views):
                matrix = self.cross_[i][j].copy()
                result.cross_[i][j] = matrix
                result.cross_[j][i] = matrix.T
        result.overlap_ = [matrix.copy() for matrix in self.overlap_]
        result.profile_ = {name: 0. for name in PROFILE}
        result.profile_['fusion_iterations'] = 0
        result.retained_row_reads_ = result.retained_feature_reads_ = 0
        result.events_ = []
        result.anchor_iterations_ = 0
        result.labels_ = result.u_ = None
        return result

    def rebuild(self):
        retained = self.active_ids()
        result = CompactGraph(self.n_clusters, self.seed, self.anchors_, permutations=self.permutations_,
                              dynamic_alignment=self.dynamic_alignment, anchor_ids=self.anchor_ids_, k=self.k)
        result.fit([view[retained] for view in self.views_])
        for name in ('spec_', 'anchor_state_', 'fit_seed_', 'm_cap_reason_'):
            if hasattr(self, name):
                setattr(result, name, getattr(self, name))
        result.rows_recomputed_ = len(retained)
        result.view_rows_recomputed_ = len(retained) * len(self.views_)
        result.retained_feature_reads_ = len(retained) * len(self.views_)
        return stable_index_lift(result, self.views_, self.deleted_)

    def incremental(self, requests, changed_slots, start):
        old = [self._rows(view, requests) for view in range(len(self.views_))]
        self._statistics(old, -1)
        if self.dynamic_alignment:
            assigned = [self._nearest(view, requests)[0][:, 0] for view in range(len(self.views_))]
            for labels, counts in zip(assigned, self.overlap_):
                np.add.at(counts, (assigned[0], labels), -1)
        union = np.empty(0, dtype=int)
        affected = []
        if changed_slots:
            active = self.active_ids()
            slot_array = np.asarray(changed_slots)[None, :]
            for view, features in enumerate(self.views_):
                order, distances = self._nearest(view, active)
                self.retained_feature_reads_ += len(active)
                new = cdist(features[active], self.anchors_[view][changed_slots], 'sqeuclidean')
                entrants = (new < distances[:, [-1]]) | ((new == distances[:, [-1]]) & (slot_array < order[:, [-1]]))
                mask = np.isin(order, changed_slots).any(axis=1) | entrants.any(axis=1)
                affected.append(active[mask])
            union = np.unique(np.concatenate(affected))
            before = [self._rows(view, union) for view in range(len(self.views_))]
            for view, ids in enumerate(affected):
                self.caches_[view].put(ids, *nearest(self.views_[view][ids], self.anchors_[view], self.k))
            after = [self._rows(view, union) for view in range(len(self.views_))]
            self._statistics(before, -1)
            self._statistics(after, 1)
        self.rows_recomputed_ = len(union)
        self.view_rows_recomputed_ = sum(map(len, affected))
        self.profile_['row_seconds'] += time.perf_counter() - start
        self.downstream()
        return self

    def row_delete_owned(self, requests, rng=None, mode='auto'):
        start = time.perf_counter()
        requests = np.asarray(requests, dtype=int)
        if len(np.unique(requests)) != len(requests) or any(i in self.deleted_ or i < 0 or i >= self.n_original_ for i in requests):
            raise ValueError('Invalid or repeated deletion')
        # v6 computes the estimate against the preceding history.
        incremental, rebuild = self.cost_features(len(requests))
        costs = json.loads((V6_OUTPUT / 'dispatcher.json').read_text())
        estimate_inc = float(incremental @ costs['incremental'])
        estimate_rebuild = float(rebuild @ costs['rebuild'])
        if mode == 'auto':
            mode = 'incremental' if estimate_inc <= estimate_rebuild else 'rebuild'
        if mode not in ('incremental', 'rebuild'):
            raise ValueError(mode)

        result = self.fork_owned(self.deleted_)
        result.allowed_reads_ = set(map(int, requests))
        result.guard_ = False
        changed_slots = sorted(self.anchor_slots_[i] for i in requests if i in self.anchor_slots_)
        result.deleted_.update(map(int, requests))
        try:
            if changed_slots:
                if rng is None:
                    raise ValueError('Private replacement stream required')
                chosen = replacements(self.n_original_, self.anchor_slots_, result.deleted_, len(changed_slots), rng)
                for slot, record in zip(changed_slots, chosen):
                    result.anchor_slots_.pop(int(result.anchor_ids_[slot]))
                    result.anchor_ids_[slot] = record
                    result.anchor_slots_[record] = slot
                    for anchors, view in zip(result.anchors_, self.views_):
                        anchors[slot] = view[record]
            result = result.rebuild() if mode == 'rebuild' else result.incremental(requests, changed_slots, start)
            compact_start = time.perf_counter()
            result.compacted_views_ = 0
            for view, cache in enumerate(result.caches_):
                if cache_depth(cache) > 64:
                    result.caches_[view] = RowCache(*cache.gather(np.arange(result.n_original_)))
                    result.compacted_views_ += 1
            result.compaction_seconds_ = time.perf_counter() - compact_start if result.compacted_views_ else 0.
        except BaseException:
            self.deleted_.difference_update(map(int, requests))
            raise
        result.dispatcher_path_ = mode
        result.estimated_incremental_ = estimate_inc
        result.estimated_rebuild_ = estimate_rebuild
        result.anchor_hits_ = len(changed_slots)
        result.actual_update_seconds_ = time.perf_counter() - start
        return result
