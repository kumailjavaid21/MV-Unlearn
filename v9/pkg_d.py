"""Package D: SISA baseline (keyed shards of the full NONPRIVATE pipeline, Hungarian-matched majority vote)."""
import hashlib
import hmac
import time
from copy import copy

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from . import core
from .common import append, deletion_order, done, singles, timed
from ..v3.anchors import public_seed
from ..v6.factory import Spec, build
from ..v8.audit import compare_arrays

OUT = core.OUTPUT


def shard_of(ids, key, s):
    return np.array([int.from_bytes(hmac.new(key, str(int(i)).encode(), hashlib.sha256).digest()[:8], 'big') % s
                     for i in ids], dtype=np.int64)


class Infeasible(Exception):
    pass


class Sisa:
    def __init__(self, ctx, prep, s, views=None, ids=None):
        self.ctx, self.prep, self.s = ctx, prep, int(s)
        self.views_ = ctx['train'] if views is None else views
        self.ids_ = np.asarray(ctx['train_ids'] if ids is None else ids, np.int64)
        self.key = core.secret('sisa', ctx['dataset'], ctx['seed'], s)
        self.shard_ = shard_of(self.ids_, self.key, self.s)
        self.live_ = np.ones(len(self.ids_), bool)
        self.models_ = [None] * self.s
        self.timing_ = {}
        t = time.perf_counter()
        for j in range(self.s):
            self.models_[j] = self._fit_shard(j)
        self.timing_['retrain_seconds'] = time.perf_counter() - t
        self._match(range(self.s))
        self._relabel(range(self.s))

    def _positions(self, j):
        # Canonical shard input: records in increasing global id, independent of storage order.
        positions = np.flatnonzero(self.live_ & (self.shard_ == j))
        return positions[np.argsort(self.ids_[positions], kind='stable')]

    def _fit_shard(self, j):
        positions = self._positions(j)
        c = self.ctx['n_clusters']
        m = int(min(20 * c, 1000, len(positions) // 5))
        if m < c or len(positions) < m:
            raise Infeasible(f'shard {j}: n_shard={len(positions)}, m_s={m}, c={c}')
        seed = public_seed(self.ctx['seed'], 'v9_sisa', self.s, j)
        return build(self.ctx, [v[positions] for v in self.views_], Spec('NONPRIVATE', self.prep, 20), ('v9_sisa', j),
                     fit_seed=seed, m=m)

    def reference(self):
        g = self.models_[0]
        return [a[np.asarray(p)] for a, p in zip(g.anchors_, g.permutations_)]

    def _match(self, changed):
        t = time.perf_counter()
        changed = set(changed)
        if 0 in changed or not hasattr(self, 'ref_labels_'):
            ref = self.reference()
            self.ref_labels_ = [g.predict_membership(ref).argmax(1) for g in self.models_]
        else:
            ref = self.reference()
            for j in changed:
                self.ref_labels_[j] = self.models_[j].predict_membership(ref).argmax(1)
        c = self.ctx['n_clusters']
        self.mapping_ = []
        for labels in self.ref_labels_:
            counts = np.zeros((c, c), np.int64)
            np.add.at(counts, (labels, self.ref_labels_[0]), 1)
            rows, cols = linear_sum_assignment(-counts)
            mapping = np.empty(c, int)
            mapping[rows] = cols
            self.mapping_.append(mapping)
        self.timing_['match_seconds'] = time.perf_counter() - t

    def _relabel(self, changed):
        t = time.perf_counter()
        live = np.flatnonzero(self.live_)
        if not hasattr(self, 'raw_labels_') or len(changed) == self.s:
            self.raw_labels_ = [None] * self.s
            changed = range(self.s)
        for j in changed:
            full = np.full(len(self.ids_), -1, np.int64)
            full[live] = self.models_[j].predict_membership([v[live] for v in self.views_]).argmax(1)
            self.raw_labels_[j] = full
        c = self.ctx['n_clusters']
        votes = np.zeros((len(live), c), np.int64)
        for raw, mapping in zip(self.raw_labels_, self.mapping_):
            np.add.at(votes, (np.arange(len(live)), mapping[raw[live]]), 1)
        self.labels_ = votes.argmax(1)
        self.label_positions_ = live
        self.timing_['relabel_seconds'] = time.perf_counter() - t

    def delete(self, positions, relabel=True):
        result = copy(self)
        result.live_ = self.live_.copy()
        result.models_ = list(self.models_)
        result.ref_labels_ = list(self.ref_labels_)
        result.raw_labels_ = list(self.raw_labels_)
        result.timing_ = {}
        positions = np.asarray(positions, int)
        result.live_[positions] = False
        affected = sorted(set(map(int, self.shard_[positions])))
        t = time.perf_counter()
        for j in affected:
            result.models_[j] = result._fit_shard(j)
        result.timing_['retrain_seconds'] = time.perf_counter() - t
        result._match(affected)
        if relabel:
            result._relabel(affected)
        result.affected_ = affected
        return result

    def labels_by_id(self):
        ids = self.ids_[self.label_positions_]
        order = np.argsort(ids, kind='stable')
        return ids[order], self.labels_[order]

    def components(self):
        for j, g in enumerate(self.models_):
            for v, (a, p) in enumerate(zip(g.anchors_, g.permutations_)):
                yield f'shard{j}_anchors_v{v}', a
                yield f'shard{j}_permutation_v{v}', np.asarray(p)
            yield f'shard{j}_weights', g.weights_
            yield f'shard{j}_S0', g.s0_
            yield f'shard{j}_anchor_labels', g.anchor_labels_
            yield f'shard{j}_reference_labels', self.ref_labels_[j]
            yield f'shard{j}_mapping', self.mapping_[j]
        ids, labels = self.labels_by_id()
        yield 'retained_ids', ids
        yield 'retained_labels', labels


def cold_sisa(ctx, prep, s, retained_views, retained_ids):
    order = np.argsort(retained_ids, kind='stable')
    return Sisa(ctx, prep, s, views=[v[order] for v in retained_views], ids=np.asarray(retained_ids)[order])


def utility_cell(task):
    dataset, seed, prep, s = task
    ctx = core.context(dataset, seed, prep)
    row = dict(dataset=dataset, seed=seed, prep=prep, s=s, n_train=len(ctx['train_ids']))
    try:
        model, seconds = timed(lambda: Sisa(ctx, prep, s))
    except Infeasible as error:
        return dict(row, feasible=False, reason=str(error))
    scores = core.acc(model, ctx)
    sizes = np.bincount(model.shard_, minlength=s)
    return dict(row, feasible=True, reason='', shard_min=int(sizes.min()), shard_max=int(sizes.max()),
                m_shard_min=int(min(g.n_anchors for g in model.models_)), acc=scores['acc'], nmi=scores['nmi'],
                ari=scores['ari'], fit_seconds_untimed_parallel=seconds)


def audit_cell(task):
    dataset, seed, prep, s, count = task
    ctx = core.context(dataset, seed, prep)
    try:
        model = Sisa(ctx, prep, s)
    except Infeasible as error:
        return [dict(dataset=dataset, seed=seed, prep=prep, s=s, step=0, component='', equal='', feasible=False, reason=str(error))]
    rows = []
    for step, record in enumerate(singles(ctx)[:count], 1):
        model = model.delete([int(record)])
        live = np.flatnonzero(model.live_)
        cold = cold_sisa(ctx, prep, s, [v[live] for v in model.views_], model.ids_[live])
        for (key, a), (other, b) in zip(model.components(), cold.components(), strict=True):
            assert key == other
            result = compare_arrays(a, b)
            result['max_abs_diff'] = '' if result['max_abs_diff'] is None else result['max_abs_diff']
            rows.append(dict(dataset=dataset, seed=seed, prep=prep, s=s, step=step, affected_shards=str(model.affected_),
                             component=key, feasible=True, reason='', **result))
    return rows


def timing_cell(dataset, seed, prep, s):
    ctx = core.context(dataset, seed, prep)
    try:
        model, fit_seconds = timed(lambda: Sisa(ctx, prep, s))
    except Infeasible as error:
        return [dict(dataset=dataset, seed=seed, prep=prep, s=s, feasible=False, reason=str(error))]
    rows = []
    n = len(ctx['train_ids'])
    plan = [('single', j, np.array([int(i)])) for j, i in enumerate(singles(ctx), 1)]
    plan.append(('batch_5pct', 1, deletion_order(ctx)[:max(1, round(n * .05))]))
    for kind, index, deleted in plan:
        changed, without = timed(lambda: model.delete(deleted, relabel=False))
        core_parts = dict(changed.timing_)
        _, relabel = timed(lambda: changed._relabel(changed.affected_))
        rows.append(dict(dataset=dataset, seed=seed, prep=prep, s=s, feasible=True, reason='', request_type=kind,
                         request=index, n_deleted=len(deleted), affected_shards=len(changed.affected_),
                         update_seconds_without_relabel=without, relabel_seconds=relabel,
                         update_seconds_with_relabel=without + relabel, retrain_seconds=core_parts.get('retrain_seconds'),
                         match_seconds=core_parts.get('match_seconds'), fit_seconds=fit_seconds))
    return rows
