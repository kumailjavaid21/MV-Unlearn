"""Package A: exactness under adaptive requests and insertions."""
import hashlib
import json
import time

import numpy as np
import pandas as pd

from . import core
from .audit import compare, probes
from .common import append, cold, deletion_order, done, make, mark, marks, released_hash
from ..v3.anchors import public_seed

OUT = core.OUTPUT
A_METHODS = ('KEYED-RANDOM+DI', 'RESERVOIR+DI', 'RESERVOIR+SELF')
A1_PUBLIC = ('Caltech101-7', 'OutdoorScene', 'NUS-WIDE', 'ALOI')
A2_DATA = ('Handwritten', 'MNIST-10k', 'Reuters', 'NUS-WIDE-OBJ')
A2_METHODS = ('KEYED-RANDOM+DI', 'RESERVOIR+SELF')
STRATEGIES = ('TARGET', 'CLUSTER', 'BOUNDARY', 'SPARE')


def audit_rows(method, model, ctx, deleted_global, labels):
    reference = cold(method, model)
    retained_ids = model.ids_[model.graph_.active_ids()]
    probe_ids, n_positive = probes(ctx, deleted_global, retained_ids, ctx['seed'])
    rows = compare(model, reference, probe_ids, ctx['never_ids'], dict(labels, n_deleted_probes=n_positive,
                   n_retained=len(retained_ids), path=model.path_, hit=bool(model.hit_)))
    return rows


def members(method, model):
    if method == 'KEYED-RANDOM+DI':
        return set(map(int, model.graph_.anchor_ids_))
    if method.startswith('RESERVOIR'):
        return set(model.reservoir_set_)
    return set()


# --------------------------------------------------------------------------- A1
def a1_cells(datasets=None):
    datasets = datasets or core.DATASETS
    cells = []
    for dataset in datasets:
        for seed in range(2 if dataset == core.YTF else 3):
            for method in A_METHODS:
                cells.append((dataset, method, seed))
            if dataset in A1_PUBLIC:
                cells.append((dataset, 'PUBLIC', seed))
    return cells


def a1_cell(dataset, method, seed):
    core.SPECTRUM['on'] = True
    model = make(method, dataset, seed)
    ctx = model.ctx
    n = len(ctx['train_ids'])
    order = deletion_order(ctx)
    inside = members(method, model)
    cases = []
    for label, hit in (('single_hit', True), ('single_miss', False)):
        chosen = next((int(i) for i in order if (int(i) in inside) == hit), None)
        if chosen is not None:
            cases.append((label, [chosen]))
    cases += [('batch_1pct', order[:max(1, round(n * .01))]), ('batch_5pct', order[:max(1, round(n * .05))])]
    rows = []
    for case, deleted in cases:
        changed = model.update(deleted)
        rows += audit_rows(method, changed, ctx, ctx['train_ids'][deleted],
                           dict(dataset=dataset, method=method, seed=seed, case=case, n_deleted=len(deleted),
                                r_multiple=getattr(model, 'multiple', '')))
    return rows


# --------------------------------------------------------------------------- A2
def a2_requests(strategy, method, model, ctx, step, target_left, batch):
    graph = model.graph_
    retained = graph.active_ids()
    n = len(ctx['train_ids'])
    count = max(1, round(.01 * n))
    if strategy == 'TARGET':
        if method == 'KEYED-RANDOM+DI':
            return graph.anchor_ids_[graph.phys_][:5]
        released = graph.released()
        x = graph.views_[0][retained]
        chosen = []
        for anchor in released.anchors_[0][np.asarray(released.permutations_[0])]:
            d = ((x - anchor) ** 2).sum(1)
            d[np.isin(retained, chosen)] = np.inf
            ids = model.ids_[retained]
            best = np.lexsort((ids, d))[0]
            chosen.append(int(retained[best]))
            if len(chosen) == 5:
                break
        return np.asarray(chosen)
    labels = np.asarray(graph.label())
    if strategy == 'CLUSTER':
        sizes = np.bincount(labels, minlength=graph.n_clusters)
        largest = int(np.argmax(sizes))
        pool = np.sort(retained[labels == largest])
        rng = np.random.default_rng(public_seed(ctx['seed'], 'v9_A2_cluster', step))
        return rng.permutation(pool)[:count]
    if strategy == 'BOUNDARY':
        u = np.sort(graph.u_, axis=1)
        margin = u[:, -1] - u[:, -2]
        ids = model.ids_[retained]
        return retained[np.lexsort((ids, margin))[:count]]
    if strategy == 'SPARE':
        protected = members(method, model)
        pool = np.sort([i for i in retained if int(i) not in protected])
        rng = np.random.default_rng(public_seed(ctx['seed'], 'v9_A2_spare', step))
        size = min(batch, len(retained) - target_left)
        return rng.permutation(pool)[:size]
    raise ValueError(strategy)


def a2_cell(dataset, method, seed, strategy, steps=10):
    core.SPECTRUM['on'] = True
    model = make(method, dataset, seed)
    ctx = model.ctx
    n = len(ctx['train_ids'])
    target_left = max(2 * model.m, int(np.ceil(.3 * n)))
    batch = int(np.ceil((n - target_left) / steps))
    if strategy == 'SPARE' and method == 'RESERVOIR+SELF' and len(model.reservoir_) > target_left:
        return [], dict(dataset=dataset, method=method, seed=seed, strategy=strategy, skipped=True,
                        reason=f'reservoir r={len(model.reservoir_)} exceeds the SPARE floor {target_left}; non-reservoir deletions cannot reach it')
    rows = []
    deleted_all = []
    for step in range(1, steps + 1):
        request = a2_requests(strategy, method, model, ctx, step, target_left, batch)
        model = model.update(np.asarray(request, int))
        deleted_all.extend(map(int, request))
        rows += audit_rows(method, model, ctx, ctx['train_ids'][deleted_all],
                           dict(dataset=dataset, method=method, seed=seed, strategy=strategy, step=step,
                                n_request=len(request), n_deleted=len(deleted_all)))
    return rows, dict(dataset=dataset, method=method, seed=seed, strategy=strategy, skipped=False)


# --------------------------------------------------------------------------- A3
def a3_cell(dataset, method, seed, operations=400, checkpoints=(50, 100, 200, 400)):
    core.SPECTRUM['on'] = True
    ctx = core.context(dataset, seed, 'PUBLIC' if method == 'PUBLIC' else 'DI')
    n = len(ctx['train_ids'])
    rng = np.random.default_rng(public_seed(seed, 'v9_A3', dataset))
    live = np.sort(rng.permutation(n)[:int(.8 * n)])
    model = make(method, dataset, seed, live=live)
    rows = []
    deleted_ever = []
    inserts = deletes = hits = 0
    for op in range(1, operations + 1):
        live_now = model.graph_.active_ids()
        pending = np.setdiff1d(np.arange(n), live_now)
        insert = rng.random() < .5 and len(pending)
        if insert:
            record = int(rng.choice(pending))
            model = model.update([], [record])
            inserts += 1
        else:
            record = int(rng.choice(live_now))
            model = model.update([record], [])
            deleted_ever.append(record)
            deletes += 1
        hits += bool(model.hit_)
        if op in checkpoints:
            gone = [i for i in deleted_ever if i in model.graph_.deleted_]
            rows += audit_rows(method, model, ctx, ctx['train_ids'][gone],
                               dict(dataset=dataset, method=method, seed=seed, operation=op, inserts=inserts,
                                    deletes=deletes, hits_so_far=hits))
    return rows


# --------------------------------------------------------------------------- A4
def a4_cell(dataset, method, histories=20):
    core.SPECTRUM['on'] = False
    seed = 0
    ctx = core.context(dataset, seed, 'PUBLIC' if method == 'PUBLIC' else 'DI')
    n = len(ctx['train_ids'])
    rng = np.random.default_rng(public_seed(seed, 'v9_A4', dataset))
    pool = rng.permutation(n)
    D, E = np.sort(pool[:100]), np.sort(pool[100:120])
    rows = []
    if method == 'RANDOM+DI':
        from .common import frozen_random
        base, _, rctx = frozen_random(dataset, seed)
    else:
        start_live = np.setdiff1d(np.arange(n), E)
        base = make(method, dataset, seed, live=start_live)
    for h in range(histories):
        hr = np.random.default_rng(public_seed(seed, 'v9_A4_history', dataset, h))
        size = (1, 5, 20, 100)[h % 4]
        detour = method != 'RANDOM+DI' and h >= histories // 2
        order = hr.permutation(D)
        batches = [order[i:i + size] for i in range(0, len(order), size)]
        if method == 'RANDOM+DI':
            model = _fresh_stream(base, dataset, seed)
            for b in batches:
                model.delete(np.asarray(b, int))
            digest = released_hash(model, rctx)
        else:
            model = base
            ops = [('delete', b) for b in batches]
            if detour:
                e = hr.permutation(E)
                ins_at, del_at = sorted(hr.choice(len(ops) + 1, 2, replace=True))
                ops.insert(ins_at, ('insert', e))
                ops.insert(del_at + 1, ('delete', hr.permutation(e)))
            for kind, b in ops:
                model = model.update(b, []) if kind == 'delete' else model.update([], b)
            digest = released_hash(model, ctx)
        rows.append(dict(dataset=dataset, method=method, seed=seed, history=h, batch_size=size, detour=bool(detour),
                         n_final=n - len(D) - (0 if method == 'RANDOM+DI' else len(E)), released_sha256=digest))
    return rows


def _fresh_stream(base, dataset, seed):
    from .common import frozen_random
    model, _, _ = frozen_random(dataset, seed)
    return model


# --------------------------------------------------------------------------- A5
def a5(secrets=200, steps=10):
    ctx = core.context('MNIST-10k', 0, 'DI')
    ids = np.asarray(ctx['train_ids'], np.int64)
    n = len(ids)
    m = core.anchor_count(ctx)
    floor = max(2 * m, int(np.ceil(.3 * n)))
    batch = int(np.ceil((n - floor) / steps))
    rows = []
    for s in range(secrets):
        key = core.secret('A5', s)
        fresh = core.secret('A5_fresh', s)
        order = core.priority_order(ids, key)
        original = order[:m]
        slots = original.copy()
        live = np.ones(n, bool)
        for step in range(1, steps + 1):
            protected = set(map(int, slots))
            pool = np.array([i for i in np.flatnonzero(live) if int(i) not in protected])
            rng = np.random.default_rng(public_seed(0, 'v9_A5_spare', s, step))
            size = min(batch, int(live.sum()) - floor)
            if size <= 0:
                break
            S = rng.permutation(pool)[:size]
            live[S] = False
            top = order[live[order]][:m]                     # incremental slot replacement, as in update()
            changed = np.flatnonzero(~np.isin(slots, top))
            slots[changed] = top[~np.isin(top, slots)]
        retained = np.flatnonzero(live)
        cold_same = retained[core.priority_order(ids[retained], key)[:m]]
        cold_fresh = retained[core.priority_order(ids[retained], fresh)[:m]]
        # Coupled RANDOM: its own uniform anchors; SPARE deletes only its non-anchors, and a replacement
        # is drawn only when an anchor is deleted, so the anchor set is carried through unchanged.
        random_anchors = np.random.default_rng(public_seed(0, 'v9_A5_random', s)).choice(n, m, replace=False)
        current = random_anchors.copy()
        rlive = np.ones(n, bool)
        for step in range(1, steps + 1):
            size = min(batch, int(rlive.sum()) - floor)
            if size <= 0:
                break
            pool = np.setdiff1d(np.flatnonzero(rlive), current)
            S = np.random.default_rng(public_seed(0, 'v9_A5_spare_random', s, step)).permutation(pool)[:size]
            rlive[S] = False
            assert not np.isin(current, S).any()
        survive_random = len(np.intersect1d(current, random_anchors))
        rows.append(dict(secret_index=s, n_train=n, m=m, n_retained=len(retained),
                         survive_keyed_adaptive=len(np.intersect1d(slots, original)),
                         survive_cold_same_secret=len(np.intersect1d(cold_same, original)),
                         survive_cold_fresh_secret=len(np.intersect1d(cold_fresh, original)),
                         survive_coupled_random=survive_random,
                         keyed_equals_cold_same=bool(np.array_equal(np.sort(slots), np.sort(cold_same))),
                         keyed_equals_cold_fresh=bool(np.array_equal(np.sort(slots), np.sort(cold_fresh)))))
    return rows


# --------------------------------------------------------------------------- A6
def a6(draws=200_000, n=60, m=12, replicates=200):
    ids = np.arange(n)
    counts = np.zeros(n, np.int64)
    pair_index = np.full((n, n), -1)
    iu = np.triu_indices(n, 1)
    pair_index[iu] = np.arange(len(iu[0]))
    pairs = np.zeros(len(iu[0]), np.int64)
    started = time.perf_counter()
    for s in range(draws):
        key = core.secret('A6', s)
        chosen = np.sort(core.priority_order(ids, key)[:m])
        counts[chosen] += 1
        a, b = np.triu_indices(m, 1)
        pairs[pair_index[chosen[a], chosen[b]]] += 1
    hmac_seconds = time.perf_counter() - started

    def stats(c, p):
        e1 = draws * m / n
        e2 = draws * m * (m - 1) / (n * (n - 1))
        return float(((c - e1) ** 2 / e1).sum()), float(((p - e2) ** 2 / e2).sum())

    observed = stats(counts, pairs)
    rng = np.random.default_rng(public_seed(0, 'v9_A6_null'))
    null = []
    a, b = np.triu_indices(m, 1)
    for _ in range(replicates):
        c = np.zeros(n, np.int64)
        p = np.zeros(len(iu[0]), np.int64)
        for start in range(0, draws, 50_000):
            size = min(50_000, draws - start)
            chosen = np.sort(np.argpartition(rng.random((size, n)), m, axis=1)[:, :m], axis=1)
            c += np.bincount(chosen.ravel(), minlength=n)
            p += np.bincount(pair_index[chosen[:, a], chosen[:, b]].ravel(), minlength=len(p))
        null.append(stats(c, p))
    null = np.asarray(null)
    pv = [(1 + int((null[:, j] >= observed[j]).sum())) / (replicates + 1) for j in range(2)]
    return dict(n_ids=n, m=m, n_secrets=draws, secret_derivation='HMAC key from the v9-scoped private seed helper, one per draw (values not stored)',
                expected_single=draws * m / n, expected_pair=draws * m * (m - 1) / (n * (n - 1)),
                single_min=int(counts.min()), single_max=int(counts.max()), pair_min=int(pairs.min()), pair_max=int(pairs.max()),
                chi2_single=observed[0], chi2_pair=observed[1], df_single=n - 1, df_pair=len(pairs) - 1,
                null_replicates=replicates, null_generator='numpy default_rng uniform m-subsets (argpartition of uniforms), same draw count',
                null_chi2_single_mean=float(null[:, 0].mean()), null_chi2_single_q95=float(np.quantile(null[:, 0], .95)),
                null_chi2_pair_mean=float(null[:, 1].mean()), null_chi2_pair_q95=float(np.quantile(null[:, 1], .95)),
                p_single_simulated=pv[0], p_pair_simulated=pv[1], pass_single=pv[0] > .05, pass_pair=pv[1] > .05,
                hmac_seconds=hmac_seconds)
