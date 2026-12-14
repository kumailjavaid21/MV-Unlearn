"""Owned v8 stream models. Frozen v7 models remain independently reusable."""
from copy import copy
import time

import numpy as np

from ..v6.graph import rows
from ..v6.private import private_rng
from .compact_graph import CompactGraph, stable_index_lift


class StreamModel:
    def __init__(self, original, name, context):
        self.name = name
        self.identifier = context['identifier']
        self.ids_ = context['train_ids']
        self.views = context['train']
        self.m = original.m
        self.requests = 0
        graph = copy(original.graph_)
        graph.__class__ = CompactGraph
        graph.deleted_ = set()
        self.graph_ = graph
        self.hit_ = False
        self.path_ = 'initial'
        if name == 'RESERVOIR':
            self.reservoir_state = copy(original)
            self.reservoir_state.deleted_ = graph.deleted_
            self.reservoir_state.graph_ = graph

    @property
    def deleted_(self):
        return self.graph_.deleted_

    def reservoir_rebuild(self):
        state = self.reservoir_state
        start = time.perf_counter()
        active = self.graph_.active_ids()
        positions, anchors, permutations, iterations, converged = state._anchors(active)
        anchor_seconds = time.perf_counter() - start
        graph = CompactGraph(state.n_clusters, state.seed, anchors, permutations=permutations)
        state._metadata(graph)
        graph.anchor_iterations_ = iterations
        graph.anchor_converged_ = converged
        graph.profile_['anchor_seconds'] = anchor_seconds
        graph.fit([view[active] for view in self.views])
        state.reservoir_ = positions
        state.reservoir_set_ = frozenset(map(int, positions))
        if self.deleted_:
            self.graph_ = stable_index_lift(graph, self.views, self.deleted_)
        else:
            graph.deleted_ = self.deleted_
            self.graph_ = graph
        self.graph_.rows_recomputed_ = len(active)
        self.graph_.estimated_incremental_ = self.graph_.estimated_rebuild_ = np.nan
        self.graph_.dispatcher_path_ = 'rebuild_reservoir_hit'
        self.graph_.compacted_views_ = 0
        self.graph_.compaction_seconds_ = 0.
        state.graph_ = self.graph_

    def delete(self, requests, mode='auto'):
        start = time.perf_counter()
        requests = np.asarray(requests, dtype=int)
        if len(np.unique(requests)) != len(requests) or any(i in self.deleted_ or i < 0 or i >= len(self.views[0]) for i in requests):
            raise ValueError('Invalid or repeated deletion')
        count = self.requests + len(requests)
        if self.name == 'RESERVOIR':
            hit = any(i in self.reservoir_state.reservoir_set_ for i in requests)
            if hit:
                self.deleted_.update(map(int, requests))
                try:
                    self.reservoir_rebuild()
                except BaseException:
                    self.deleted_.difference_update(map(int, requests))
                    raise
            else:
                self.graph_ = self.graph_.row_delete_owned(requests, mode=mode)
        else:
            hit = any(i in self.graph_.anchor_slots_ for i in requests)
            scope = ('v7_reference', count, tuple(map(int, requests)))
            rng = private_rng(self.identifier, self.graph_.spec_.key(), scope, 'replacement') if self.name == 'RANDOM' else None
            self.graph_ = self.graph_.row_delete_owned(requests, rng=rng, mode=mode)
        if self.name == 'RESERVOIR':
            self.reservoir_state.graph_ = self.graph_
        self.requests = count
        self.hit_ = hit
        self.path_ = self.graph_.dispatcher_path_
        self.elapsed_seconds_ = time.perf_counter() - start
        return self

    def label(self):
        return self.graph_.label()

    def released(self):
        return self.graph_.released()

    def label_one(self, record):
        if record in self.deleted_:
            raise ValueError('Cannot label an erased training record')
        graph = self.graph_
        index = np.array([record])
        aligned = [weight * rows(*cache.gather(index), graph.n_anchors)[:, permutation]
                   for weight, cache, permutation in zip(graph.weights_, graph.caches_, graph.permutations_)]
        return int(graph.vote(sum(aligned).tocsr()).argmax(axis=1)[0])
