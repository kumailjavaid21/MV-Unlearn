"""Step-2 unit tests. Appends to results/v9/tests.log."""
import sys
import time

import numpy as np

from . import core
from .audit import compare


def log(message):
    with (core.OUTPUT / 'tests.log').open('a', encoding='utf-8') as stream:
        stream.write(message + '\n')
    print(message, flush=True)


def synthetic_ctx(trial, n=600, c=4):
    g = np.random.default_rng(1000 + trial)
    dup = g.integers(0, n // 3, n + 200)
    views = [np.round(g.normal(size=(n + 200, d)), 1)[dup] for d in (3, 8)]
    ids = np.sort(g.choice(10 ** 6, n + 200, replace=False))
    return dict(dataset=f'synthetic{trial}', seed=trial, identifier=f'synthetic_{trial}', n_clusters=c, n_init=3,
                train=[v[:n] for v in views], never=[v[n:] for v in views], train_ids=ids[:n], never_ids=ids[n:],
                truth=g.integers(0, c, n))


def keyed_ties(trials=6, steps=8):
    core.SPECTRUM['on'] = True
    total = equal = hits = rebuilds = 0
    for trial in range(trials):
        ctx = synthetic_ctx(trial)
        g = np.random.default_rng(trial)
        key = bytes([trial]) * 16
        n = len(ctx['train_ids'])
        live = np.flatnonzero(g.random(n) < .8)
        model = core.KeyedModel(ctx, key, live=live)
        for step in range(steps):
            L = model.graph_.active_ids()
            D = np.setdiff1d(np.arange(n), L)
            S = g.choice(L, g.integers(0, 12), replace=False)
            T = g.choice(D, min(len(D), g.integers(0, 12)), replace=False)
            mode = 'rebuild' if step == 3 else 'auto'
            model = model.update(S, T, mode=mode if not len(T) else 'auto')
            hits += model.hit_
            rebuilds += model.path_ == 'rebuild'
            R = model.graph_.active_ids()
            cold = core.cold_keyed(ctx, [v[R] for v in ctx['train']], ctx['train_ids'][R], key)
            rows = compare(model, cold, ctx['train_ids'][:50], ctx['never_ids'], dict(trial=trial, step=step))
            ok = all(r['equal'] for r in rows)
            if not ok:
                log(f'  keyed mismatch trial {trial} step {step}: ' + ', '.join(r['component'] for r in rows if not r['equal']))
            total += 1
            equal += ok
    log(f'KEYED ties/insert/delete (duplicated records): {equal}/{total} states bitwise equal to cold; {hits} anchor-changing updates; {rebuilds} dispatcher rebuilds')
    return equal == total


def transform_independence():
    ok_all = True
    for dataset, fit_rows in (('Handwritten', 400), ('Reuters', 600), ('NUS-WIDE-OBJ', 800)):
        ctx = core.context(dataset, 0, 'PUBLIC')
        ids = ctx['train_ids']
        raw = core.raw_rows(dataset, ids)
        g = np.random.default_rng(7)
        prep = core.SelfPrep(0, dataset == 'Reuters').fit([x[np.sort(g.choice(len(ids), fit_rows, replace=False))] for x in raw])
        full = prep.transform(raw)
        compared = mismatched = 0
        for trial in range(10):
            subset = np.sort(g.choice(len(ids), g.integers(1, len(ids)), replace=False))
            part = prep.transform([x[subset] for x in raw])
            for a, b in zip(full, part):
                compared += len(subset)
                mismatched += int((a[subset].view(np.uint64) != b.view(np.uint64)).any(axis=1).sum())
        single = prep.transform([x[[5]] for x in raw])
        mismatched += sum(int((a[[5]].view(np.uint64) != b.view(np.uint64)).any()) for a, b in zip(full, single))
        log(f'SELF-PREP transform batch independence {dataset}: {mismatched} differing rows of {compared} compared (+1 single-row check)')
        ok_all &= mismatched == 0
    return ok_all


def reservoir_paths():
    core.SPECTRUM['on'] = True
    ok_all = True
    for prep in ('DI', 'SELF'):
        ctx = core.context('MNIST-10k', 0, 'DI' if prep == 'DI' else 'PUBLIC')
        bank = core.bank('MNIST-10k', 0)
        n = len(ctx['train_ids'])
        g = np.random.default_rng(11)
        live = np.sort(g.choice(n, int(.8 * n), replace=False))
        model = core.ReservoirModel(ctx, prep, 5, bank, live=live)
        pending = np.setdiff1d(np.arange(n), live)
        members = model.reservoir_set_
        miss_del = [int(next(i for i in live if int(i) not in members))]
        hit_del = [int(next(i for i in live if int(i) in members))]
        values = bank.values(ctx['train_ids'][pending])
        hit_ins = [int(pending[np.argmax(values)])]
        miss_ins = [int(pending[np.argmin(values)])]
        steps = [('delete_miss', miss_del, []), ('insert_miss', [], miss_ins), ('delete_hit', hit_del, []),
                 ('insert_hit', [], hit_ins), ('mixed', [int(i) for i in live[100:103] if int(i) not in hit_del + miss_del], [int(pending[5])])]
        for label, S, T in steps:
            model = model.update(S, T)
            R = model.graph_.active_ids()
            source = model.raw_ if prep == 'SELF' else ctx['train']
            cold = core.cold_reservoir(ctx, prep, 5, [x[R] for x in source], ctx['train_ids'][R], bank)
            rows = compare(model, cold, ctx['train_ids'][:50], ctx['never_ids'], dict(step=label))
            ok = all(r['equal'] for r in rows)
            ok_all &= ok
            log(f'RESERVOIR+{prep} {label}: hit={model.hit_} path={model.path_}; {sum(r["equal"] for r in rows)}/{len(rows)} components equal'
                + ('' if ok else ' MISMATCH: ' + ', '.join(r['component'] for r in rows if not r['equal'])))
    ctx = core.context('MNIST-10k', 0, 'PUBLIC')
    n = len(ctx['train_ids'])
    live = np.sort(np.random.default_rng(3).choice(n, int(.8 * n), replace=False))
    model = core.PublicModel(ctx, live=live)
    pending = np.setdiff1d(np.arange(n), live)
    for label, S, T in (('insert', [], pending[:3]), ('mixed', live[:4], pending[3:5]), ('delete', live[10:11], [])):
        model = model.update(S, T)
        R = model.graph_.active_ids()
        cold = core.cold_public(ctx, [x[R] for x in ctx['train']], ctx['train_ids'][R])
        rows = compare(model, cold, ctx['train_ids'][:50], ctx['never_ids'], dict(step=label))
        ok = all(r['equal'] for r in rows)
        ok_all &= ok
        log(f'PUBLIC {label}: path={model.path_}; {sum(r["equal"] for r in rows)}/{len(rows)} components equal')
    return ok_all


def main():
    core.warm_graph()
    log(f'--- v9 unit tests {time.strftime("%Y-%m-%d %H:%M:%S")}')
    results = dict(keyed=keyed_ties(), transforms=transform_independence(), reservoir=reservoir_paths())
    log(f'unit test summary: {results}')
    if not all(results.values()):
        sys.exit(1)


if __name__ == '__main__':
    main()
