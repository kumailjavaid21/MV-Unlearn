"""Released-state components in canonical order and bitwise comparison (v8 audit semantics)."""
import numpy as np

from ..v8.audit import compare_arrays, limbs
from . import core


def probe_views(model, global_ids):
    """Probe rows in the model's own feature space, looked up by global record id only."""
    ctx = model.ctx
    global_ids = np.asarray(global_ids, int)
    if getattr(model, 'prep_kind', None) == 'SELF':
        return model.prep_.transform(core.raw_rows(ctx['dataset'], global_ids))
    lookup = probe_lookup(ctx)
    views = []
    for train, never in zip(ctx['train'], ctx['never']):
        stacked = np.concatenate((train, never))
        views.append(stacked[[lookup[int(i)] for i in global_ids]])
    return views


_LOOKUPS = {}


def probe_lookup(ctx):
    key = ctx['identifier']
    if key not in _LOOKUPS:
        ids = np.r_[ctx['train_ids'], ctx['never_ids']]
        _LOOKUPS.clear()
        _LOOKUPS[key] = {int(i): j for j, i in enumerate(ids)}
    return _LOOKUPS[key]


def canonical_cross(graph):
    if isinstance(graph, core.KeyedGraph):
        p = graph.phys_
        return [[matrix[np.ix_(p, p)] for matrix in row] for row in graph.cross_]
    return graph.cross_


def components(model, probe_ids, never_ids):
    graph = model.graph_
    released = graph.released()
    if model.kind == 'KEYED':
        yield 'anchor_record_ids', model.anchor_record_ids()
    if model.kind == 'RESERVOIR':
        yield 'reservoir_membership', np.sort(model.ids_[model.reservoir_])
        if model.prep_kind == 'SELF':
            yield from model.prep_.params()
    for view, (anchors, permutation) in enumerate(zip(released.anchors_, released.permutations_)):
        yield f'anchor_coordinates_v{view}', anchors
        yield f'permutation_v{view}', np.asarray(permutation)
    for i, row in enumerate(canonical_cross(graph)):
        for j, matrix in enumerate(row):
            hi, lo = limbs(np.ascontiguousarray(matrix))
            yield f'T_high_v{i}_v{j}', hi
            yield f'T_low_v{i}_v{j}', lo
    yield 'fusion_weights', graph.weights_
    yield 'S0', graph.s0_
    yield 'degree', graph.degree_
    yield 'eigenvalues', graph.spectrum_[0]
    yield 'eigenvectors_raw', graph.spectrum_[1]
    yield 'top_c_embedding', graph.embedding_
    yield 'spectral_kmeans_centres', graph.spectral_centres_
    yield 'spectral_anchor_labels', graph.anchor_labels_
    ids, labels = model.labels_by_id()
    yield 'retained_ids', ids
    yield 'retained_train_labels', labels
    positions = graph.active_ids()
    positions = positions[np.argsort(model.ids_[positions], kind='stable')]
    for view, (rank, weight) in enumerate(graph.canonical_rows(positions)):
        yield f'rows_index_v{view}', rank
        yield f'rows_weight_v{view}', weight
    yield 'never_labels', released.predict_membership(probe_views(model, never_ids)).argmax(axis=1)
    features = released.full_features(probe_views(model, probe_ids))
    yield 'lira_anchor_features', features[:, :1]
    yield 'lira_full_features', features
    yield 'released_constants', np.asarray([graph.n_clusters, graph.n_anchors, graph.seed, graph.k], dtype=np.int64)


def compare(left_model, right_model, probe_ids, never_ids, labels):
    rows = []
    left = components(left_model, probe_ids, never_ids)
    right = components(right_model, probe_ids, never_ids)
    for (key, a), (other, b) in zip(left, right, strict=True):
        if key != other:
            raise AssertionError(f'Component maps differ: {key}, {other}')
        result = compare_arrays(a, b)
        result['max_abs_diff'] = '' if result['max_abs_diff'] is None else result['max_abs_diff']
        rows.append(dict(labels, component=key, **result))
    return rows


def probes(ctx, deleted_ids, retained_ids, seed):
    """v8 E1 probe policy by global id: up to 200 deleted, 200 retained, 200 NEVER, fixed public orders."""
    from ..v3.anchors import public_seed
    n = len(ctx['train_ids'])
    priority = ctx['train_ids'][np.random.default_rng(public_seed(seed, 'v8_E1_train_probes')).permutation(n)]
    never = ctx['never_ids'][np.random.default_rng(public_seed(seed, 'v8_E1_never_probes')).permutation(len(ctx['never_ids']))]
    deleted = set(map(int, deleted_ids))
    retained = set(map(int, retained_ids))
    positive = [i for i in priority if int(i) in deleted][:200]
    kept = [i for i in priority if int(i) in retained][:200]
    return np.asarray(positive + kept + list(never[:200]), int), len(positive)
