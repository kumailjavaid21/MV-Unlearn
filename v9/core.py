"""v9 core: keyed anchors, keyed reservoirs with insertion, SELF-PREP and independent cold references.

Every v9 entry point runs under ``python -B`` so that importing frozen modules writes no bytecode.
Secrets are derived on demand through the frozen private-seed helper with the scope prefix ``v9`` and
are never printed, logged or saved.
"""
import csv
import hashlib
import hmac
import os
import time
from copy import copy
from functools import lru_cache
from pathlib import Path

THREADS = {'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
           'NUMEXPR_NUM_THREADS': '1', 'NUMBA_NUM_THREADS': '1', 'BLIS_NUM_THREADS': '1',
           'VECLIB_MAXIMUM_THREADS': '1'}
for _name, _value in THREADS.items():
    os.environ.setdefault(_name, _value)

import numpy as np
from numba import njit
from scipy import sparse
from scipy.spatial.distance import cdist

from ..eval.metrics import quality
from ..v3.anchors import kmeans_fit, public_seed
from ..v3.private_noise import noise_seed
from ..v3.protocol import OUTPUT as MASTER_OUTPUT, clip
from ..v4.protocol import Preprocessor, split
from ..v5 import graph as spectral
from ..v5.graph import RowCache
from ..v6.graph import nearest, rows
from ..v6.protocol import ROOT, SPECS as V6_SPECS, load as load_raw
from ..v6.statistics import cross_statistics
from ..v6.warm import warm_graph
from ..v7.common import CACHE as V7_CACHE
from ..v7.private import KeyBank, seed as v7_seed
from ..v7.reservoir import alignment
from ..v8.compact_graph import CompactGraph, cache_depth, stable_index_lift

OUTPUT = ROOT / 'results' / 'v9'
PRIVATE = OUTPUT / 'private'
STANDARD = ['Caltech101-7', 'Handwritten', 'OutdoorScene', 'NUS-WIDE', 'MNIST-10k', 'ALOI', 'Reuters', 'NUS-WIDE-OBJ']
YTF = 'YouTubeFace'
YTF_NAME = 'YouTubeFace_sel_fea'
YTF_PATH = ROOT / 'data/raw/large/YouTubeFace_sel_fea.mat'
LARGE = {'NUS-WIDE-OBJ', 'Reuters', 'MNIST-10k', 'ALOI', YTF}
DATASETS = STANDARD + [YTF]


def n_seeds(dataset):
    return 5 if dataset == YTF else 10


# --------------------------------------------------------------------------- spectrum capture
_EIGH = spectral.eigh
SPECTRUM = {'on': False, 'last': None}


def _capture(*args, **kwargs):
    values, vectors = _EIGH(*args, **kwargs)
    if SPECTRUM['on']:
        SPECTRUM['last'] = (values.copy(), vectors.copy())
    return values, vectors


spectral.eigh = _capture


# --------------------------------------------------------------------------- secrets and banks
def secret(*scope):
    """16-byte HMAC key from the frozen master seed, scope prefixed with v9. Never printed or saved."""
    return int(noise_seed(('v9', 'keyed_secret', *scope), output=MASTER_OUTPUT)).to_bytes(16, 'little')


def priorities(ids, key):
    """First 8 bytes of HMAC-SHA256(key, decimal id) as uint64."""
    return np.array([int.from_bytes(hmac.new(key, str(int(i)).encode(), hashlib.sha256).digest()[:8], 'big')
                     for i in ids], dtype=np.uint64)


def priority_order(ids, key):
    """Indices of ids in decreasing priority, ties to the smaller id."""
    ids = np.asarray(ids, np.int64)
    return np.lexsort((ids, ~priorities(ids, key)))


class MemoryBank(KeyBank):
    """A v9 key bank for (dataset, split, scope) cells that have no frozen bank. Derived, never stored."""
    def __init__(self, scope, population):
        self.scope, self.population, self.path = scope, int(population), None
        self._values = np.random.default_rng(noise_seed(('v9', 'reservoir_keys', scope), output=MASTER_OUTPUT)).random(self.population)

    def values(self, ids):
        return self._values[np.asarray(ids, int)]


class FrozenBank(KeyBank):
    """Read-only view of an existing v7/v8 key bank; never takes a lock or writes."""
    def __init__(self, path, scope, population):
        self.scope, self.population, self.path = scope, int(population), str(path)
        self._values = np.load(path, mmap_mode='r', allow_pickle=False)

    def values(self, ids):
        return np.asarray(self._values[np.asarray(ids, int)])


def population(dataset):
    return 101499 if dataset == YTF else V6_SPECS[dataset][0]


def bank(dataset, split_seed, scope='target'):
    name = YTF_NAME if dataset == YTF else dataset
    full = (name, int(split_seed), scope)
    filename = hashlib.sha256(repr((full, population(dataset))).encode()).hexdigest() + '.npy'
    for directory in (V7_CACHE / 'private', ROOT / 'results/v8/private'):
        if (directory / filename).is_file():
            result = FrozenBank(directory / filename, full, population(dataset))
            result.source = directory.relative_to(ROOT).as_posix() if directory.is_relative_to(ROOT) else 'results/v7/cache/private'
            return result
    result = MemoryBank(full, population(dataset))
    result.source = 'v9 derived'
    return result


# --------------------------------------------------------------------------- data
def _read_context(path):
    import gzip
    import pickle
    with path.open('rb') as stream:
        compressed = stream.read(2) == b'\x1f\x8b'
    with (gzip.open(path, 'rb') if compressed else path.open('rb')) as stream:
        return pickle.load(stream)


@lru_cache(maxsize=1)
def ytf_data():
    from ..v8.large_scale import validated_data
    features, truth, provenance = validated_data(YTF_PATH)
    return features, truth


@lru_cache(maxsize=6)
def context(dataset, seed, prep):
    """Frozen v6/v6.1 context (read-only); YouTubeFace contexts are rebuilt exactly as in v8 E4."""
    if dataset == YTF:
        from ..v8.large_scale import context_for
        features, truth = ytf_data()
        result = context_for(features, truth, seed, prep)
        result = dict(result, dataset=YTF, identifier=f'{YTF}_{prep}_50_{seed}', directory=str(OUTPUT / 'work'),
                      context_source='rebuilt as v8 E4 context_for')
        return result
    identifier = f'{dataset}_{prep}_50_{seed}'
    for version in ('v6', 'v6_1'):
        path = ROOT / 'results' / version / 'jobs' / identifier / 'context.pkl'
        if path.is_file():
            ctx = _read_context(path)
            return dict(ctx, context_source=path.relative_to(ROOT).as_posix(), directory=str(OUTPUT / 'work' / identifier))
    raise FileNotFoundError(identifier)


@lru_cache(maxsize=2)
def raw_dataset(dataset):
    """Raw views (dense float64 except Reuters CSR) and labels for the full dataset."""
    if dataset == YTF:
        features, truth = ytf_data()
        return features, truth
    xs, y = load_raw(dataset)
    out = []
    for x in xs:
        if dataset == 'Reuters':
            out.append(sparse.csr_matrix(x))
        else:
            out.append(np.ascontiguousarray(x.toarray() if sparse.issparse(x) else np.asarray(x, np.float64)))
    return out, y


def raw_rows(dataset, global_ids):
    xs, _ = raw_dataset(dataset)
    ids = np.asarray(global_ids, int)
    return [x[ids] for x in xs]


def anchor_count(ctx):
    n_train = len(ctx['train_ids'])
    return int(min(20 * ctx['n_clusters'], 1000, n_train // 5))


# --------------------------------------------------------------------------- SELF-PREP
@njit(cache=False, fastmath=False)
def _dense_project(z, mean, components_t):
    """Row-wise (z - mean) @ C.T, each output row accumulated in feature order, independent of other rows."""
    n, d = z.shape
    f = components_t.shape[1]
    out = np.zeros((n, f))
    for i in range(n):
        for j in range(d):
            value = z[i, j] - mean[j]
            for h in range(f):
                out[i, h] += value * components_t[j, h]
    return out


@njit(cache=False, fastmath=False)
def _sparse_project(indptr, indices, data, components_t):
    n = len(indptr) - 1
    f = components_t.shape[1]
    out = np.zeros((n, f))
    for i in range(n):
        for a in range(indptr[i], indptr[i + 1]):
            value = data[a]
            j = indices[a]
            for h in range(f):
                out[i, h] += value * components_t[j, h]
    return out


@njit(cache=False, fastmath=False)
def _row_norms(z):
    n, d = z.shape
    out = np.empty(n)
    for i in range(n):
        s = 0.
        for j in range(d):
            s += z[i, j] * z[i, j]
        out[i] = np.sqrt(s)
    return out


def row_clip(z, radius):
    norms = _row_norms(np.ascontiguousarray(z))
    return np.ascontiguousarray(z * np.minimum(1, radius / np.maximum(norms, 1e-300))[:, None])


class SelfPrep:
    """PUBLIC-PREP transform class (v4 Preprocessor) fitted on raw reservoir rows; row-independent apply."""
    def __init__(self, split_seed, text):
        self.split_seed, self.text = int(split_seed), bool(text)

    def fit(self, raw_views):
        self.base_ = Preprocessor(self.split_seed, 50, text=self.text).fit(raw_views)
        self.n_fit_rows_ = raw_views[0].shape[0]
        self.radii_ = np.array([np.percentile(_row_norms(z), 90) for z in self.raw_transform(raw_views)])
        return self

    def raw_transform(self, views, block=8192):
        result = []
        for x, (first, reducer) in zip(views, self.base_.transforms):
            parts = []
            for start in range(0, x.shape[0], block):
                part = x[start:start + block]
                if self.text:
                    z = first.transform(sparse.csr_matrix(part))
                    z = sparse.csr_matrix(z)
                    if reducer is not None:
                        y = _sparse_project(z.indptr.astype(np.int64), z.indices.astype(np.int64),
                                            z.data.astype(np.float64), np.ascontiguousarray(reducer.components_.T))
                    else:
                        y = z.toarray()
                else:
                    z = np.array(part.toarray() if sparse.issparse(part) else part, dtype=np.float64, copy=True)
                    if first.with_mean:
                        z -= first.mean_
                    if first.with_std:
                        z /= first.scale_
                    if reducer is not None:
                        y = _dense_project(np.ascontiguousarray(z), np.ascontiguousarray(reducer.mean_),
                                           np.ascontiguousarray(reducer.components_.T))
                    else:
                        y = z
                parts.append(np.ascontiguousarray(y, dtype=np.float64))
            result.append(np.ascontiguousarray(np.concatenate(parts)) if parts else np.zeros((0, 0)))
        return result

    def transform(self, views):
        return [row_clip(z, r) for z, r in zip(self.raw_transform(views), self.radii_)]

    def params(self):
        for v, (first, reducer) in enumerate(self.base_.transforms):
            if self.text:
                yield f'prep_idf_v{v}', np.asarray(first.idf_)
            else:
                yield f'prep_mean_v{v}', np.asarray(first.mean_)
                yield f'prep_scale_v{v}', np.asarray(first.scale_)
            if reducer is not None:
                yield f'prep_components_v{v}', np.asarray(reducer.components_)
                if hasattr(reducer, 'mean_') and not self.text:
                    yield f'prep_pca_mean_v{v}', np.asarray(reducer.mean_)
        yield 'prep_radii', np.asarray(self.radii_)


# --------------------------------------------------------------------------- graphs
def _costs():
    table = {}
    with (ROOT / 'results/v8_2/rental_calibration.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            table[row['dataset']] = tuple(float(row[k]) for k in (
                'extra_gather_ms_per_retained_row_view_level', 'compact_ms_per_original_row_view',
                'compact_ms_per_original_row_view_level'))
    return table


COSTS = _costs()


def layers(cache):
    depth = 0
    while cache.parent is not None:
        depth += bool(cache.overrides)
        cache = cache.parent
    return depth


class FixedGraph(CompactGraph):
    """CompactGraph with fixed anchors, insertion, split row/T timing and canonical ordering by construction."""
    def fit(self, views):
        t0 = time.perf_counter()
        self.views_, self.n_original_ = views, len(views[0])
        self.caches_ = [RowCache(*_nearest_copy(x, a, self.k)) for x, a in zip(views, self.anchors_)]
        matrices = [rows(cache.order, cache.distances, self.n_anchors) for cache in self.caches_]
        t1 = time.perf_counter()
        n_views = len(views)
        self.cross_ = [[None] * n_views for _ in views]
        for i in range(n_views):
            for j in range(i, n_views):
                matrix = cross_statistics(matrices[i], matrices[j])
                self.cross_[i][j] = matrix
                self.cross_[j][i] = matrix.T
        self.overlap_ = []
        if self.permutations_ is None:
            self.permutations_ = [np.arange(self.n_anchors) for _ in views]
        t2 = time.perf_counter()
        self.profile_['row_seconds'] += t2 - t0
        self.split_ = dict(rows_seconds=t1 - t0, T_seconds=t2 - t1)
        return self.downstream()

    def downstream(self):
        result = super().downstream()
        if SPECTRUM['on']:
            self.spectrum_ = SPECTRUM['last']
        return result

    def rebuild(self):
        retained = self.active_ids()
        result = type(self)(self.n_clusters, self.seed, self.anchors_, permutations=self.permutations_,
                            dynamic_alignment=False, anchor_ids=self.anchor_ids_, k=self.k)
        result.fit([view[retained] for view in self.views_])
        for name in ('spec_', 'anchor_state_', 'fit_seed_', 'm_cap_reason_'):
            if hasattr(self, name):
                setattr(result, name, getattr(self, name))
        result.rows_recomputed_ = len(retained)
        return stable_index_lift(result, self.views_, set(self.deleted_))

    def own(self):
        """Independent copy that later frozen in-place operations cannot reach back from."""
        result = copy(self)
        result.deleted_ = set(self.deleted_)
        return result

    def rows_update(self, delete=(), insert=()):
        """Subtract deleted rows, add inserted rows, reapply Psi. Anchors unchanged."""
        start = time.perf_counter()
        S, T = np.asarray(delete, int), np.asarray(insert, int)
        if len(S) and (len(np.unique(S)) != len(S) or any(int(i) in self.deleted_ for i in S)):
            raise ValueError('Invalid deletion')
        if len(T) and (len(np.unique(T)) != len(T) or any(int(i) not in self.deleted_ for i in T)):
            raise ValueError('Invalid insertion')
        result = self.fork_owned(set(self.deleted_))
        result.allowed_reads_ = set(map(int, S))
        if len(S):
            result._statistics([result._rows(v, S) for v in range(len(result.views_))], -1)
            result.deleted_.update(map(int, S))
        if len(T):
            result.deleted_.difference_update(map(int, T))
            for v, cache in enumerate(result.caches_):
                cache.put(T, *_nearest_copy(result.views_[v][T], result.anchors_[v], result.k))
            result._statistics([result._rows(v, T) for v in range(len(result.views_))], 1)
        result.rows_recomputed_ = 0
        result.profile_['row_seconds'] += time.perf_counter() - start
        result.downstream()
        result.dispatcher_path_ = 'incremental'
        result.compacted_views_ = 0
        result.compaction_seconds_ = 0.
        for view, cache in enumerate(result.caches_):
            if cache_depth(cache) > 64:
                result.caches_[view] = RowCache(*cache.gather(np.arange(result.n_original_)))
                result.compacted_views_ += 1
        return result

    def canonical_rows(self, order_positions):
        """Gathered rows (slot indices in released order, weights) for the given positions."""
        out = []
        inverse = None
        for cache, p in zip(self.caches_, self.permutations_):
            o, d = cache.gather(order_positions)
            k = o.shape[1] - 1
            numer = np.maximum(d[:, [k]] - d[:, :k], 0)
            den = numer.sum(1, keepdims=True)
            w = np.divide(numer, den, out=np.full_like(numer, 1 / k), where=den > 1e-24)
            inverse = np.empty(len(p), int)
            inverse[p] = np.arange(len(p))
            out.append((inverse[o[:, :k]], w))
        return out


def _nearest_copy(x, a, k):
    order, distances = nearest(x, a, k)
    return order.copy(), distances


def fixed_graph(ctx, anchors, permutations, views, live=None, cls=FixedGraph):
    """Fit on live rows, then lift to all positions (non-live positions are pending insertions)."""
    n = len(views[0])
    live = np.arange(n) if live is None else np.asarray(live, int)
    graph = cls(ctx['n_clusters'], public_seed(ctx['seed'], 'spectral'), anchors, permutations=permutations,
                dynamic_alignment=False)
    graph.fit([v[live] for v in views])
    if len(live) == n:
        graph.deleted_ = set()
        return graph
    return stable_index_lift(graph, views, set(range(n)) - set(map(int, live)))


class KeyedGraph(FixedGraph):
    """Record anchors chosen as the top-m keyed priorities of retained records; canonical slot order = rank."""
    def setup(self, ids, order, m, costs):
        self.ids_ = np.asarray(ids, np.int64)
        self.order_ = np.asarray(order, int)
        self.rank_of_ = np.empty(len(order), int)
        self.rank_of_[self.order_] = np.arange(len(order))
        self.m_keyed_ = m
        self.costs_ = costs
        self.rent_ms_ = 0.
        self._phys()
        return self

    def _phys(self):
        self.phys_ = np.argsort(self.rank_of_[self.anchor_ids_], kind='stable')
        self.permutations_ = [self.phys_] * len(self.anchors_)

    def depths(self):
        return tuple(layers(cache) for cache in self.caches_)

    def canonical_anchors(self, view):
        return self.anchors_[view][self.phys_]

    def _canonical_nearest(self, view, ids, ranked):
        o, d = nearest(self.views_[view][ids], ranked, self.k)
        return self.phys_[o], d

    def fork_owned(self, deletion_history):
        result = super().fork_owned(deletion_history)
        result.permutations_ = [self.phys_] * len(result.anchors_)
        return result

    def label(self):
        t = time.perf_counter()
        ids = self.active_ids()
        total = None
        for w, cache, p in zip(self.weights_, self.caches_, self.permutations_):
            matrix = rows(*cache.gather(ids), self.n_anchors)[:, p].tocsr()
            matrix.sort_indices()
            term = w * matrix
            total = term if total is None else total + term
        total = total.tocsr()
        total.sort_indices()
        self.u_ = self.vote(total)
        self.labels_ = self.u_.argmax(1)
        self.label_ids_ = ids
        self.profile_['label_seconds'] += time.perf_counter() - t
        return self.labels_

    def released(self):
        result = super().released()
        result.anchors_ = [self.canonical_anchors(v) for v in range(len(self.anchors_))]
        result.permutations_ = [np.arange(self.n_anchors) for _ in self.anchors_]
        return result

    def keyed_rebuild(self):
        """Dispatcher rebuild: cold fit of the live rows with the current anchors in canonical order."""
        retained = self.active_ids()
        anchors = [self.canonical_anchors(v) for v in range(len(self.anchors_))]
        ids = self.anchor_ids_[self.phys_]
        result = KeyedGraph(self.n_clusters, self.seed, anchors, permutations=None, dynamic_alignment=False,
                            anchor_ids=ids, k=self.k)
        result.setup(self.ids_, self.order_, self.m_keyed_, self.costs_)
        result.fit([view[retained] for view in self.views_])
        result = stable_index_lift(result, self.views_, set(self.deleted_))
        result.rows_recomputed_ = len(retained)
        return result

    def update(self, delete=(), insert=(), mode='auto'):
        started = time.perf_counter()
        S, T = np.asarray(delete, int), np.asarray(insert, int)
        if len(np.unique(S)) != len(S) or any(int(i) in self.deleted_ for i in S):
            raise ValueError('Invalid deletion')
        if len(np.unique(T)) != len(T) or any(int(i) not in self.deleted_ for i in T):
            raise ValueError('Invalid insertion')
        estimate_inc = estimate_rebuild = np.nan
        if mode == 'auto':
            if len(T):
                mode = 'incremental'
            else:
                import json
                incremental, rebuild = self.cost_features(len(S))
                dispatcher = json.loads((ROOT / 'results/v6/dispatcher.json').read_text())
                estimate_inc = float(incremental @ dispatcher['incremental'])
                estimate_rebuild = float(rebuild @ dispatcher['rebuild'])
                mode = 'incremental' if estimate_inc <= estimate_rebuild else 'rebuild'
        before = sum(self.depths())
        result = self.fork_owned(set(self.deleted_))
        result.allowed_reads_ = set(map(int, S))
        timing = dict()
        t = time.perf_counter()
        if len(S):
            result._statistics([result._rows(v, S) for v in range(len(result.views_))], -1)
            result.deleted_.update(map(int, S))
        retained = result.active_ids()
        result.deleted_.difference_update(map(int, T))
        live = np.ones(result.n_original_, bool)
        live[list(result.deleted_)] = False
        top = self.order_[live[self.order_]][:self.m_keyed_]
        current = result.anchor_ids_
        changed = np.flatnonzero(~np.isin(current, top))
        timing['delete_rows_seconds'] = time.perf_counter() - t
        union = np.empty(0, int)
        rebuilt = False
        if len(changed):
            t = time.perf_counter()
            entering = top[~np.isin(top, current)]
            result.anchor_ids_ = current.copy()
            for slot, record in zip(changed, entering):
                result.anchor_slots_.pop(int(current[slot]), None)
                result.anchor_ids_[slot] = record
                result.anchor_slots_[int(record)] = int(slot)
                for anchors, view in zip(result.anchors_, result.views_):
                    anchors[slot] = view[record]
            result._phys()
            timing['canonical_order_seconds'] = time.perf_counter() - t
            if mode == 'rebuild':
                result = result.keyed_rebuild()
                rebuilt = True
            else:
                t = time.perf_counter()
                affected = []
                for v, features in enumerate(result.views_):
                    order, distances = result._nearest(v, retained)
                    new = cdist(features[retained], result.anchors_[v][changed], 'sqeuclidean')
                    mask = np.isin(order, changed).any(axis=1) | (new <= distances[:, [-1]]).any(axis=1)
                    affected.append(retained[mask])
                union = np.unique(np.concatenate(affected))
                before_rows = [result._rows(v, union) for v in range(len(result.views_))]
                for v, ids in enumerate(affected):
                    ranked = result.canonical_anchors(v)
                    result.caches_[v].put(ids, *result._canonical_nearest(v, ids, ranked))
                after_rows = [result._rows(v, union) for v in range(len(result.views_))]
                result._statistics(before_rows, -1)
                result._statistics(after_rows, 1)
                timing['affected_rows_seconds'] = time.perf_counter() - t
        if len(T):
            t = time.perf_counter()
            for v, cache in enumerate(result.caches_):
                cache.put(T, *result._canonical_nearest(v, T, result.canonical_anchors(v)))
            result._statistics([result._rows(v, T) for v in range(len(result.views_))], 1)
            timing['insert_rows_seconds'] = time.perf_counter() - t
        if not rebuilt:
            t = time.perf_counter()
            result.downstream()
            timing['psi_seconds'] = time.perf_counter() - t
        result.rows_recomputed_ = len(union)
        result.dispatcher_path_ = 'rebuild' if rebuilt else 'incremental'
        result.compacted_views_ = 0
        result.compaction_seconds_ = 0.
        t = time.perf_counter()
        for view, cache in enumerate(result.caches_):
            if cache_depth(cache) > 64:
                result.caches_[view] = RowCache(*cache.gather(np.arange(result.n_original_)))
                result.compacted_views_ += 1
        # v8.2 rent-or-buy rule, applied after the numerical update.
        if rebuilt or result.compacted_views_:
            result.rent_ms_ = 0.
        elif len(changed):
            gather, c0, c1 = result.costs_
            active = result.n_original_ - len(result.deleted_)
            result.rent_ms_ = self.rent_ms_ + gather * active * before
            price = result.n_original_ * (c0 * len(result.caches_) + c1 * sum(result.depths()))
            if result.rent_ms_ >= price:
                ids = np.arange(result.n_original_)
                result.caches_ = [RowCache(*cache.gather(ids)) for cache in result.caches_]
                result.compacted_views_ = len(result.caches_)
                result.rent_ms_ = 0.
        else:
            result.rent_ms_ = self.rent_ms_
        result.compaction_seconds_ = time.perf_counter() - t if result.compacted_views_ else 0.
        result.anchor_hits_ = int(len(changed))
        result.estimated_incremental_, result.estimated_rebuild_ = estimate_inc, estimate_rebuild
        result.timing_ = timing
        result.actual_update_seconds_ = time.perf_counter() - started
        return result


# --------------------------------------------------------------------------- models
class Model:
    """Common released-state interface. Positions index ``ids_`` (global record ids)."""
    kind = None

    def live_positions(self):
        return self.graph_.active_ids()

    def labels_by_id(self):
        positions = self.graph_.active_ids()
        labels = self.graph_.label()
        order = np.argsort(self.ids_[positions], kind='stable')
        return self.ids_[positions][order], np.asarray(labels)[order]

    def released(self):
        return self.graph_.released()

    def queries(self, train_positions, never_positions):
        """Probe rows in this model's feature space (train positions index ids_, never index never ids)."""
        raise NotImplementedError


class PublicModel(Model):
    kind = 'PUBLIC'

    def __init__(self, ctx, live=None):
        self.ctx, self.ids_ = ctx, np.asarray(ctx['train_ids'], np.int64)
        anchors, perms = public_anchors(ctx)
        self.graph_ = fixed_graph(ctx, anchors, perms, ctx['train'], live)
        self.hit_, self.path_ = False, 'initial'

    def update(self, delete=(), insert=(), mode='auto'):
        start = time.perf_counter()
        result = copy(self)
        if len(insert):
            result.graph_ = self.graph_.rows_update(delete, insert)
        else:
            result.graph_ = self.graph_.own().row_delete_owned(np.asarray(delete, int), mode=mode)
        result.hit_, result.path_ = False, result.graph_.dispatcher_path_
        result.elapsed_ = time.perf_counter() - start
        return result

    def queries(self, train_positions, never_positions):
        return [np.concatenate((t[train_positions], n[never_positions])) for t, n in zip(self.ctx['train'], self.ctx['never'])]


def public_anchors(ctx):
    import pickle
    m = anchor_count(ctx)
    if ctx['dataset'] == YTF:
        return _ytf_public(ctx['seed'], m)
    for version in ('v6', 'v6_1'):
        path = ROOT / 'results' / version / 'jobs' / ctx['identifier'] / f'public_{min(m, len(ctx["public"][0]) // 2)}.pkl'
        if path.is_file():
            with path.open('rb') as stream:
                return pickle.load(stream)
    raise FileNotFoundError(f'frozen public anchors for {ctx["identifier"]}')


@lru_cache(maxsize=4)
def _ytf_public(seed, m):
    from ..v3.anchors import public_anchors as fit_public
    ctx = context(YTF, seed, 'PUBLIC')
    anchors = fit_public(ctx['public'], m, seed, ctx['n_init'])
    return anchors, alignment(ctx['public'], anchors)


class KeyedModel(Model):
    kind = 'KEYED'

    def __init__(self, ctx, key, live=None, views=None, ids=None, m=None):
        self.ctx = ctx
        self.views_ = ctx['train'] if views is None else views
        self.ids_ = np.asarray(ctx['train_ids'] if ids is None else ids, np.int64)
        self.m = anchor_count(ctx) if m is None else m
        n = len(self.ids_)
        live = np.arange(n) if live is None else np.asarray(live, int)
        mask = np.zeros(n, bool)
        mask[live] = True
        order = priority_order(self.ids_, key)
        slots = order[mask[order]][:self.m]
        anchors = [v[slots] for v in self.views_]
        graph = KeyedGraph(ctx['n_clusters'], public_seed(ctx['seed'], 'spectral'), anchors,
                           permutations=None, dynamic_alignment=False, anchor_ids=slots)
        graph.setup(self.ids_, order, self.m, COSTS.get(ctx['dataset'], COSTS['pooled']))
        graph.fit([v[live] for v in self.views_])
        if len(live) != n:
            graph = stable_index_lift(graph, self.views_, set(range(n)) - set(map(int, live)))
        else:
            graph.deleted_ = set()
        self.graph_ = graph
        self.hit_, self.path_ = False, 'initial'

    def update(self, delete=(), insert=(), mode='auto'):
        start = time.perf_counter()
        result = copy(self)
        result.graph_ = self.graph_.update(delete, insert, mode)
        result.hit_ = result.graph_.anchor_hits_ > 0
        result.path_ = result.graph_.dispatcher_path_
        result.elapsed_ = time.perf_counter() - start
        return result

    def anchor_record_ids(self):
        return self.ids_[self.graph_.anchor_ids_[self.graph_.phys_]]

    def queries(self, train_positions, never_positions):
        return [np.concatenate((t[train_positions], n[never_positions])) for t, n in zip(self.views_, self.ctx['never'])]


class ReservoirModel(Model):
    """Keyed reservoir of the r retained records with the largest bank keys; DI or SELF preprocessing."""
    kind = 'RESERVOIR'

    def __init__(self, ctx, prep, multiple, key_bank, live=None, raw=None, ids=None, m=None, never_raw=None):
        self.ctx, self.prep_kind, self.multiple, self.bank = ctx, prep, int(multiple), key_bank
        self.ids_ = np.asarray(ctx['train_ids'] if ids is None else ids, np.int64)
        self.m = anchor_count(ctx) if m is None else m
        self.dataset, self.split_seed = ctx['dataset'], int(ctx['seed'])
        self.text = self.dataset == 'Reuters'
        if prep == 'SELF':
            self.raw_ = raw_rows(self.dataset, self.ids_) if raw is None else raw
            self.never_raw_ = never_raw
        else:
            self.source_ = ctx['train'] if raw is None else raw
        n = len(self.ids_)
        live = np.arange(n) if live is None else np.asarray(live, int)
        self._refit(np.sort(live))
        self.hit_, self.path_ = False, 'initial'

    def _top(self, live):
        chosen = self.bank.top(self.ids_[live], self.multiple * self.m)
        return live[chosen]

    def _refit(self, live):
        n = len(self.ids_)
        timing = {}
        t = time.perf_counter()
        positions = self._top(live)
        timing['select_seconds'] = time.perf_counter() - t
        if self.prep_kind == 'SELF':
            t = time.perf_counter()
            self.prep_ = SelfPrep(self.split_seed, self.text).fit([x[positions] for x in self.raw_])
            timing['prep_fit_seconds'] = time.perf_counter() - t
            t = time.perf_counter()
            transformed = self.prep_.transform([x[live] for x in self.raw_])
            views = []
            for z in transformed:
                full = np.zeros((n, z.shape[1]))
                full[live] = z
                views.append(full)
            timing['transform_seconds'] = time.perf_counter() - t
            self.views_ = views
        else:
            self.prep_ = None
            self.views_ = self.source_
        t = time.perf_counter()
        reservoir = [x[positions] for x in self.views_]
        anchors = []
        for view, x in enumerate(reservoir):
            state = kmeans_fit(x, self.m, v7_seed('reservoir_F', self.ctx['dataset'] if self.dataset != YTF else YTF_NAME,
                                                  self.split_seed, self.m, view), self.ctx['n_init'])
            anchors.append(state['centres'])
        timing['kmeans_seconds'] = time.perf_counter() - t
        t = time.perf_counter()
        permutations = alignment(reservoir, anchors)
        timing['alignment_seconds'] = time.perf_counter() - t
        self.graph_ = fixed_graph(self.ctx, anchors, permutations, self.views_, live)
        timing.update(self.graph_.split_)
        timing['psi_seconds'] = sum(self.graph_.profile_[k] for k in ('fusion_seconds', 'eigen_seconds', 'spectral_kmeans_seconds', 'alignment_seconds'))
        self.reservoir_ = positions
        self.reservoir_set_ = frozenset(map(int, positions))
        self.timing_ = timing

    def update(self, delete=(), insert=(), mode='auto'):
        start = time.perf_counter()
        S, T = np.asarray(delete, int), np.asarray(insert, int)
        result = copy(self)
        deleted = self.graph_.deleted_
        if any(int(i) in deleted for i in S) or any(int(i) not in deleted for i in T):
            raise ValueError('Invalid request')
        live = np.ones(len(self.ids_), bool)
        live[list(deleted)] = False
        live[S] = False
        live[T] = True
        live = np.flatnonzero(live)
        top = self._top(live)
        hit = len(top) != len(self.reservoir_) or not np.array_equal(top, self.reservoir_)
        if hit:
            result._refit(live)
            result.path_ = 'rebuild_reservoir_hit'
        else:
            result.timing_ = {}
            if len(T) and self.prep_kind == 'SELF':
                for full, z in zip(self.views_, self.prep_.transform([x[T] for x in self.raw_])):
                    full[T] = z
            if len(T):
                result.graph_ = self.graph_.rows_update(S, T)
            else:
                result.graph_ = self.graph_.own().row_delete_owned(S, mode=mode)
            result.path_ = result.graph_.dispatcher_path_
        result.hit_ = bool(hit)
        result.elapsed_ = time.perf_counter() - start
        return result

    def queries(self, train_positions, never_positions):
        if self.prep_kind == 'SELF':
            train = [x[train_positions] for x in self.raw_]
            never = raw_rows(self.dataset, self.ctx['never_ids'][never_positions]) if self.never_raw_ is None else [x[never_positions] for x in self.never_raw_]
            return self.prep_.transform([_stack(a, b) for a, b in zip(train, never)])
        return [np.concatenate((t[train_positions], n[never_positions])) for t, n in zip(self.source_, self.ctx['never'])]

    def transform_raw(self, raw_views):
        return self.prep_.transform(raw_views) if self.prep_kind == 'SELF' else raw_views


def _stack(a, b):
    return sparse.vstack([a, b]).tocsr() if sparse.issparse(a) else np.concatenate((a, b))


# --------------------------------------------------------------------------- cold references
def cold_keyed(ctx, retained_views, retained_ids, key):
    """Receives only retained rows, their ids and the secret; rows are sorted by global id first."""
    order = np.argsort(retained_ids, kind='stable')
    return KeyedModel(ctx, key, views=[v[order] for v in retained_views], ids=np.asarray(retained_ids)[order])


def cold_reservoir(ctx, prep, multiple, retained_views, retained_ids, key_bank):
    order = np.argsort(retained_ids, kind='stable')
    views = [v[order] for v in retained_views]
    return ReservoirModel(ctx, prep, multiple, key_bank, raw=views, ids=np.asarray(retained_ids)[order])


def cold_public(ctx, retained_views, retained_ids):
    order = np.argsort(retained_ids, kind='stable')
    result = object.__new__(PublicModel)
    result.ctx, result.ids_ = ctx, np.asarray(retained_ids, np.int64)[order]
    anchors, perms = public_anchors(ctx)
    result.graph_ = fixed_graph(ctx, anchors, perms, [v[order] for v in retained_views])
    result.hit_, result.path_ = False, 'cold'
    return result


def acc(model, ctx, positions_truth=None):
    ids, labels = model.labels_by_id()
    lookup = {int(i): j for j, i in enumerate(ctx['train_ids'])}
    truth = ctx['truth'][[lookup[int(i)] for i in ids]]
    return quality(labels, truth)
