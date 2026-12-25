"""Package C: deletion time. Run in ONE process with single-threaded BLAS/OpenMP and nothing else running."""
import time

import numpy as np
import pandas as pd

from . import core
from .common import append, cold, deletion_order, done, frozen_random, make, matched_reference, singles, timed
from ..v3.anchors import public_seed

OUT = core.OUTPUT
C_DATA = ('Handwritten', 'MNIST-10k', 'Reuters', 'NUS-WIDE-OBJ', core.YTF)
C_METHODS = (('KEYED-RANDOM+DI', 0), ('RESERVOIR+SELF', 5), ('RESERVOIR+SELF', 10), ('PUBLIC', 0),
             ('RANDOM+DI', 0), ('RESERVOIR+DI', 5))
PHASES = ('select_seconds', 'prep_fit_seconds', 'transform_seconds', 'kmeans_seconds', 'alignment_seconds',
          'rows_seconds', 'T_seconds', 'psi_seconds', 'delete_rows_seconds', 'canonical_order_seconds',
          'affected_rows_seconds', 'insert_rows_seconds')


def requests(ctx):
    n = len(ctx['train_ids'])
    out = [('single', j, np.array([int(i)])) for j, i in enumerate(singles(ctx), 1)]
    out.append(('batch_5pct', 1, deletion_order(ctx)[:max(1, round(n * .05))]))
    return out


def refit_due(kind, index):
    return kind != 'single' or index % 5 == 0


def own_refit(method, changed):
    if method == 'RANDOM+DI':
        return timed(changed.graph_.rebuild)[1]
    if method == 'PUBLIC':
        return timed(changed.graph_.rebuild)[1]
    return timed(lambda: cold(method, changed))[1]


def timing_cell(dataset, seed, method, r):
    core.SPECTRUM['on'] = False
    if method == 'RANDOM+DI':
        fix = core_fix()
        (_, original, ctx), fit_seconds = timed(lambda: frozen_random(dataset, seed))
    else:
        model, fit_seconds = timed(lambda: make(method, dataset, seed, multiple=r or 5))
        ctx = model.ctx
    rows, breakdown = [], []
    for kind, index, deleted in requests(ctx):
        if method == 'RANDOM+DI':
            stream = fix.fixed_model(original, 'RANDOM', ctx)
            changed, seconds = timed(lambda: stream.delete(deleted))
            hit, path, timing = bool(changed.hit_), changed.path_, {}
        else:
            changed, seconds = timed(lambda: model.update(deleted))
            hit, path, timing = bool(changed.hit_), changed.path_, getattr(changed, 'timing_', {}) or {}
            if method == 'KEYED-RANDOM+DI':
                timing = getattr(changed.graph_, 'timing_', {})
        own = own_refit(method, changed) if refit_due(kind, index) else np.nan
        row = dict(dataset=dataset, seed=seed, method=method, r_multiple=r, request_type=kind, request=index,
                   n_deleted=len(deleted), n_train=len(ctx['train_ids']), hit=hit, path=path,
                   update_seconds=seconds, own_refit_seconds=own, fit_seconds=fit_seconds)
        rows.append(row)
        if hit and timing:
            breakdown.append(dict(dataset=dataset, seed=seed, method=method, r_multiple=r, request_type=kind,
                                  request=index, update_seconds=seconds, **{p: timing.get(p, np.nan) for p in PHASES}))
    return rows, breakdown


def core_fix():
    from .common import frozen_v8_2
    return frozen_v8_2()


def matched_cell(dataset, seed):
    reference, ctx = matched_reference(dataset, seed)
    rows = []
    for kind, index, deleted in requests(ctx):
        if refit_due(kind, index):
            _, seconds = timed(lambda: reference.delete(deleted))
            rows.append(dict(dataset=dataset, seed=seed, method='NONPRIVATE-MATCHED', r_multiple=0, request_type=kind,
                             request=index, n_deleted=len(deleted), n_train=len(ctx['train_ids']), hit=True,
                             path='matched_retrain', update_seconds=seconds, own_refit_seconds=np.nan, fit_seconds=np.nan))
    return rows


def run_timing(datasets=C_DATA, seeds=range(5), methods=C_METHODS, out=OUT):
    path = out / 'C_timing_requests.csv'
    finished = done(path, ['dataset', 'seed', 'method', 'r_multiple'])
    for dataset in datasets:
        for seed in seeds:
            if (dataset, str(seed), 'NONPRIVATE-MATCHED', '0') not in finished:
                started = time.perf_counter()
                append(path, matched_cell(dataset, seed))
                print(f'C {dataset} seed {seed} NONPRIVATE-MATCHED {time.perf_counter() - started:.1f}s', flush=True)
            for method, r in methods:
                if (dataset, str(seed), method, str(r)) in finished:
                    continue
                started = time.perf_counter()
                rows, breakdown = timing_cell(dataset, seed, method, r)
                append(out / 'C_breakdown.csv', breakdown)
                append(path, rows)
                print(f'C {dataset} seed {seed} {method} r={r}: mean single '
                      f'{np.mean([x["update_seconds"] for x in rows if x["request_type"] == "single"]) * 1e3:.1f} ms, '
                      f'{sum(x["hit"] for x in rows)} hits, cell {time.perf_counter() - started:.1f}s', flush=True)


# --------------------------------------------------------------------------- scaling (YouTubeFace subsets, v8 E4 design)
def scaling_cell(seed, method, size):
    ctx = core.context(core.YTF, seed, 'DI')
    n = len(ctx['train_ids'])
    order = np.random.default_rng(public_seed(seed, 'v5_scaling_nested')).permutation(n)
    size = n if size == 'n' else int(size)
    idx = order[:size]
    sub = dict(ctx, train=[v[idx] for v in ctx['train']], train_ids=ctx['train_ids'][idx], truth=ctx['truth'][idx])
    m = core.anchor_count(ctx)
    if method == 'KEYED-RANDOM+DI':
        model = core.KeyedModel(sub, core.secret(core.YTF, seed, 'target'), m=m)
    else:
        model = core.ReservoirModel(sub, 'SELF', 5, core.bank(core.YTF, seed, 'target'), m=m)
    picks = np.random.default_rng(public_seed(seed, 'v5_scaling_single', size)).choice(size, 50, replace=False)
    rows = []
    for request, index in enumerate(picks):
        changed, seconds = timed(lambda: model.update(np.array([int(index)])))
        rows.append(dict(dataset=core.YTF, seed=seed, method=method, r_multiple=5 if 'RESERVOIR' in method else 0,
                         n_train=size, m=m, request=request, update_seconds=seconds, hit=bool(changed.hit_),
                         r_fraction=5 * m / size if 'RESERVOIR' in method else ''))
    return rows


def run_scaling(seeds=range(3), sizes=(7500, 15000, 30000, 'n'), out=OUT):
    path = out / 'C_scaling_requests.csv'
    finished = done(path, ['seed', 'method', 'n_train'])
    n = len(core.context(core.YTF, 0, 'DI')['train_ids'])
    for seed in seeds:
        for method in ('KEYED-RANDOM+DI', 'RESERVOIR+SELF'):
            for size in sizes:
                if (str(seed), method, str(n if size == 'n' else size)) in finished:
                    continue
                started = time.perf_counter()
                append(path, scaling_cell(seed, method, size))
                print(f'C scaling seed {seed} {method} n={size}: {time.perf_counter() - started:.1f}s', flush=True)


# --------------------------------------------------------------------------- insertion latency
def insertion_cell(dataset, seed, method):
    ctx = core.context(dataset, seed, 'PUBLIC' if method == 'PUBLIC' else 'DI')
    n = len(ctx['train_ids'])
    held = np.sort(np.random.default_rng(public_seed(seed, 'v9_insertion_holdout', dataset)).choice(n, 50, replace=False))
    live = np.setdiff1d(np.arange(n), held)
    model = make(method, dataset, seed, live=live)
    rows = []
    for request, record in enumerate(held, 1):
        changed, seconds = timed(lambda: model.update([], [int(record)]))
        rows.append(dict(dataset=dataset, seed=seed, method=method, request=request, update_seconds=seconds,
                         hit=bool(changed.hit_), path=changed.path_))
    return rows


def run_insertions(datasets=('MNIST-10k', 'NUS-WIDE-OBJ'), seeds=range(5), out=OUT):
    path = out / 'C_insertions.csv'
    finished = done(path, ['dataset', 'seed', 'method'])
    for dataset in datasets:
        for seed in seeds:
            for method in ('PUBLIC', 'KEYED-RANDOM+DI', 'RESERVOIR+SELF'):
                if (dataset, str(seed), method) in finished:
                    continue
                append(path, insertion_cell(dataset, seed, method))
                print(f'C insertions {dataset} seed {seed} {method}', flush=True)
