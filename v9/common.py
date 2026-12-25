"""Shared factories, cold references and resumable row output for the v9 packages."""
import csv
import json
import sys
import time
import tracemalloc
from copy import copy

import numpy as np
import pandas as pd

from . import core
from ..v3.anchors import public_seed

METHOD_PREP = {'KEYED-RANDOM+DI': 'DI', 'RESERVOIR+DI': 'DI', 'RESERVOIR+SELF': 'DI', 'PUBLIC': 'PUBLIC',
               'RANDOM+DI': 'DI'}


def make(method, dataset, seed, live=None, multiple=5, scope='target'):
    ctx = core.context(dataset, seed, METHOD_PREP[method])
    if method == 'KEYED-RANDOM+DI':
        return core.KeyedModel(ctx, core.secret(dataset, seed, scope), live=live)
    if method == 'RESERVOIR+DI':
        return core.ReservoirModel(ctx, 'DI', multiple, core.bank(dataset, seed, scope), live=live)
    if method == 'RESERVOIR+SELF':
        return core.ReservoirModel(ctx, 'SELF', multiple, core.bank(dataset, seed, scope), live=live)
    if method == 'PUBLIC':
        return core.PublicModel(ctx, live=live)
    raise ValueError(method)


def cold(method, model, scope='target'):
    """Independent cold fit: only the raw retained rows, their ids and the secret or bank."""
    ctx = model.ctx
    retained = model.graph_.active_ids()
    ids = model.ids_[retained]
    dataset, seed = ctx['dataset'], ctx['seed']
    if method == 'KEYED-RANDOM+DI':
        return core.cold_keyed(ctx, [v[retained] for v in ctx['train']], ids, core.secret(dataset, seed, scope))
    if method == 'RESERVOIR+DI':
        return core.cold_reservoir(ctx, 'DI', model.multiple, [v[retained] for v in ctx['train']], ids, core.bank(dataset, seed, scope))
    if method == 'RESERVOIR+SELF':
        return core.cold_reservoir(ctx, 'SELF', model.multiple, core.raw_rows(dataset, ids), ids, core.bank(dataset, seed, scope))
    if method == 'PUBLIC':
        return core.cold_public(ctx, [v[retained] for v in ctx['train']], ids)
    raise ValueError(method)


def append(path, rows):
    """Append finished-cell rows at once (header written for a new file)."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    new = not path.is_file()
    if not new:
        with path.open(newline='', encoding='utf-8') as stream:
            header = next(csv.reader(stream))
        for column in header:
            if column not in frame:
                frame[column] = ''
        extra = [c for c in frame.columns if c not in header]
        if extra:
            raise ValueError(f'{path.name}: new columns {extra}')
        frame = frame[header]
    frame.to_csv(path, mode='a', header=new, index=False)


def done(path, keys):
    if not path.is_file():
        return set()
    frame = pd.read_csv(path, usecols=keys, keep_default_na=False, dtype=str)
    return set(map(tuple, frame[keys].to_numpy()))


def mark(path, record):
    """One JSON line per finished cell (used when a cell produces no table row by itself)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record) + '\n')


def marks(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def timed(call):
    if tracemalloc.is_tracing():
        raise RuntimeError('Timing requires tracemalloc off')
    start = time.perf_counter()
    result = call()
    return result, time.perf_counter() - start


def deletion_order(ctx):
    return np.random.default_rng(public_seed(ctx['seed'], 'deletion')).permutation(len(ctx['train_ids']))


def singles(ctx):
    return np.random.default_rng(public_seed(ctx['seed'], 'v6_main_singles')).choice(len(ctx['train_ids']), 50, replace=False)


def frozen_v8_2():
    """Import the frozen v8.2 fixed RANDOM stream (the module uses script-style imports)."""
    path = str(core.ROOT / 'v8_2')
    if path not in sys.path:
        sys.path.insert(0, path)
    import fix
    return fix


def frozen_random(dataset, seed):
    """Frozen coupled RANDOM+DI as a v8.2 stream model (RentalGraph) from the frozen original."""
    from ..v7.references import Reference
    from ..v8.models import StreamModel
    fix = frozen_v8_2()
    ctx = core.context(dataset, seed, 'DI')
    if dataset == core.YTF:
        from ..v8.large_scale import initial
        original = initial(ctx, 'RANDOM')
    else:
        original = Reference(ctx, 'R-DELETE', 'DI')
    return fix.attach(StreamModel(original, 'RANDOM', ctx), 'RANDOM', ctx), original, ctx


def matched_reference(dataset, seed):
    from ..v7.references import Reference
    ctx = core.context(dataset, seed, 'PUBLIC')
    if dataset == core.YTF:
        from ..v8.large_scale import initial
        return initial(ctx, 'NONPRIVATE'), ctx
    return Reference(ctx, 'MATCHED-RETRAIN'), ctx


def released_hash(model, ctx):
    import hashlib
    graph = model.graph_
    rel = graph.released()
    h = hashlib.sha256()
    for array in [*rel.anchors_, *map(np.asarray, rel.permutations_), graph.weights_, graph.s0_, graph.embedding_,
                  graph.spectral_centres_, graph.anchor_labels_]:
        array = np.ascontiguousarray(array)
        h.update(array.dtype.str.encode() + str(array.shape).encode() + array.tobytes())
    positions = graph.active_ids()
    labels = np.asarray(graph.label())
    ids = np.asarray(ctx['train_ids'])[positions] if not hasattr(model, 'ids_') else model.ids_[positions]
    order = np.argsort(ids, kind='stable')
    for array in (ids[order], labels[order]):
        h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()
