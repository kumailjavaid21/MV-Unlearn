"""One-process E2 timings with paired v7 splits and deletion requests."""
import json
import time
import tracemalloc

import numpy as np
import pandas as pd

from ..eval.metrics import quality
from ..v3.anchors import public_seed
from ..v6.factory import Spec, build, matched
from ..v6.warm import warm_graph
from ..v7.ginart_adapters import GinartPipeline
from ..v7.references import Reference
from .audit import DATASETS, E1, METHODS, cold_model, compare_arrays, fresh_graph, load_context, original_model, write_json
from .ginart_adapters_fast import adapter_scope
from .ginart_validation import validate
from . import oracle, utility
from .budget import BudgetReached, check
from .protection import OUTPUT


def timed(call):
    check()
    if tracemalloc.is_tracing():
        raise RuntimeError('Scientific timing requires tracemalloc to be disabled')
    start = time.perf_counter()
    result = call()
    return result, time.perf_counter() - start


def requests_for(context, rates=(.05,)):
    seed = context['seed']
    n = len(context['train_ids'])
    single = np.random.default_rng(public_seed(seed, 'v6_main_singles')).choice(n, 50, replace=False)
    batch = np.random.default_rng(public_seed(seed, 'deletion')).permutation(n)
    requests = [('single', index + 1, np.array([request])) for index, request in enumerate(single)]
    requests.extend((f'batch_{round(rate * 100)}pct', 1, batch[:max(1, round(n * rate))]) for rate in rates)
    return requests


def references(dataset, seed, destination):
    path = destination / 'checkpoints' / f'{dataset}_{seed}_own_refit.csv'
    if path.is_file():
        return pd.read_csv(path)
    context = load_context(dataset, seed, 'PUBLIC')
    requests = requests_for(context, rates=(.01, .05, .10))
    matched = Reference(context, 'MATCHED-RETRAIN')
    fresh = Reference(context, 'FRESH-RETRAIN')
    retrain = {}
    for kind, index, deleted in requests:
        if kind != 'single' or index % 5 == 0:
            _, matched_time = timed(lambda: matched.delete(deleted))
            _, fresh_time = timed(lambda: fresh.delete(deleted))
            retrain[(kind, index)] = (matched_time, fresh_time)
    rows = []
    for name, prep, method in METHODS:
        context = load_context(dataset, seed, prep)
        original = original_model(context, name, prep, method)
        array = np.arange(len(context['truth']))
        for kind, index, deleted in requests:
            changed, update_seconds = timed(lambda: original.delete(deleted))
            own_time, matched_time, fresh_time = (np.nan,) * 3
            if (kind, index) in retrain:
                kept = np.setdiff1d(array, deleted)
                _, own_time = timed(lambda: cold_model(name, context, original, changed, kept, deleted))
                matched_time, fresh_time = retrain[(kind, index)]
            rows.append(dict(dataset=dataset, seed=seed, method=name, prep=prep, request_type=kind, request=index,
                             n_deleted=len(deleted), m=original.m, n_train=len(array), hit=changed.hit_,
                             dispatcher_path=changed.path_, update_seconds=update_seconds, own_refit_seconds=own_time,
                             nonprivate_matched_seconds=matched_time, nonprivate_fresh_seconds=fresh_time,
                             S_unlearning=own_time / update_seconds, S_system=matched_time / update_seconds,
                             S_fresh=fresh_time / update_seconds))
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False)
    return frame


def baseline(dataset, seed, prep, name, adapter, reference_times, audited, destination):
    path = destination / 'checkpoints' / f'{dataset}_{seed}_{prep}_{name}_{adapter}.csv'
    rows = []
    if path.is_file():
        existing = pd.read_csv(path)
        if len(existing) == 51:
            return existing
        rows = existing.to_dict('records')
    done = {(row['request_type'], row['request']) for row in rows}
    context = load_context(dataset, seed, prep)
    with adapter_scope(fast=adapter == 'fast'):
        model, train_seconds = timed(lambda: GinartPipeline(context, name))
        model.prep = prep
        model.graph_.spec_ = Spec(name, prep, 20)
        scores = quality(model.label(), context['truth'])
        boundary = oracle.boundary_ties(model.graph_)
        for kind, index, deleted in requests_for(context):
            if (kind, index) in done:
                continue
            changed, update_seconds = timed(lambda: model.delete(deleted))
            (reconstruction, slots, affected), oracle_seconds = timed(lambda: oracle.update(
                model.graph_, changed.graph_.anchors_, changed.graph_.permutations_, deleted, boundary))
            cold_s0 = cold_labels = None
            if index in audited and kind == 'single':
                kept = reconstruction.active_ids()
                cold = fresh_graph(changed.graph_, changed.graph_.anchors_, [view[kept] for view in context['train']])
                cold_s0 = compare_arrays(reconstruction.s0_, cold.s0_)['equal']
                cold_labels = compare_arrays(reconstruction.label(), cold.label())['equal']
            rows.append(dict(dataset=dataset, seed=seed, prep=prep, method=name, adapter=adapter,
                             request_type=kind, request=index, n_deleted=len(deleted), n_train=len(context['truth']),
                             m=model.m, train_seconds=train_seconds, **scores, update_seconds=update_seconds,
                             retrain=changed.hit_, oracle_seconds=oracle_seconds, changed_slots=slots,
                             changed_slot_fraction=slots / model.m, affected_rows=affected,
                             affected_row_fraction=affected / (len(context['truth']) - len(deleted)),
                             public_seconds=reference_times[(kind, index)], cold_s0_equal=cold_s0,
                             cold_labels_equal=cold_labels))
            pd.DataFrame(rows).to_csv(path, index=False)
            if index % 10 == 0:
                print(f'E2 {dataset} seed {seed} {prep} {name} {adapter}: {index} of 50 singles', flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False)
    print(f'E2 {dataset} seed {seed} {prep} {name} {adapter}: {len(frame)} measured requests', flush=True)
    return frame


def information_matched(di_ginart, reference, destination):
    raw = pd.read_csv(destination / 'E2e_nonprivate_di_seeds.csv', float_precision='round_trip')
    reservoir = pd.read_csv(OUTPUT.parent / 'v7/reservoir_utility_seeds.csv', float_precision='round_trip')
    random = pd.read_csv(OUTPUT.parent / 'v6_1/utility_base_fits.csv', float_precision='round_trip')
    sources = []
    for dataset in DATASETS:
        for seed in range(5):
            path = destination / 'checkpoints' / f'{dataset}_{seed}_nonprivate_di_timing.csv'
            rows = pd.read_csv(path).to_dict('records') if path.is_file() else []
            if len(rows) != 51:
                context = load_context(dataset, seed, 'DI')
                original = build(context, context['train'], Spec('NONPRIVATE', 'DI', 20), 'target')
                done = {(row['request_type'], row['request']) for row in rows}
                quality_row = raw.query('dataset == @dataset and seed == @seed').iloc[0]
                for kind, request, deleted in requests_for(context):
                    if (kind, request) in done:
                        continue
                    _, seconds = timed(lambda: matched(context, original, context['train'], deleted, 'v8_DI_reference'))
                    rows.append(dict(dataset=dataset, seed=seed, method='NONPRIVATE-MATCHED', prep='DI',
                        request_type=kind, request=request, n_deleted=len(deleted), update_seconds=seconds,
                        **{metric: quality_row[metric] for metric in ('acc','nmi','ari')}, source='v8 DI matched refit'))
                    pd.DataFrame(rows).to_csv(path, index=False)
            sources.append(pd.DataFrame(rows))
            matching = reference.query('dataset == @dataset and seed == @seed and prep == "DI" and request_type in ["single", "batch_5pct"]')
            for method, utility_rows, prior in [('RANDOM', random.query('prep == "DI" and strategy == "RANDOM" and multiple == 20'), 'v6.1'),
                                                ('RESERVOIR', reservoir.query('prep == "DI" and r_multiple == 5'), 'v7')]:
                scores = utility_rows.query('dataset == @dataset and seed == @seed')
                if scores.empty:
                    context = load_context(dataset, seed, 'DI')
                    model = original_model(context, method, 'DI', 'R-DELETE' if method == 'RANDOM' else None)
                    scores = pd.DataFrame([quality(model.label(), context['truth'])])
                sources.append(matching[matching.method.eq(method)].assign(
                    **{metric: scores.iloc[0][metric] for metric in ('acc','nmi','ari')}, source=f'v8 latencies paired to {prior} fit'))
            print(f'E2c DI information-matched references {dataset} seed {seed}', flush=True)
    sources.append(di_ginart.assign(source='v8 Ginart DI fit and UPDATE'))
    pd.concat(sources, ignore_index=True).to_csv(destination / 'E2c_information_matched.csv', index=False)


def summarize(frame, keys, seconds):
    rows = []
    for values, group in frame.groupby(keys, sort=False):
        latencies = group[seconds]
        answers = dict(zip(keys, values))
        rows.append(dict(**answers, mean_seconds=latencies.mean(), sd_seconds=latencies.std(ddof=1),
                         p50_seconds=latencies.quantile(.50), p95_seconds=latencies.quantile(.95),
                         p99_seconds=latencies.quantile(.99), max_seconds=latencies.max(),
                         n=int(latencies.count()), n_seeds=group.seed.nunique()))
    return pd.DataFrame(rows)


def run():
    status = json.loads((E1 / 'status.json').read_text(encoding='utf-8'))
    if status['status'] != 'pass':
        raise RuntimeError('E2 requires a completed and passing E1 audit')
    destination = OUTPUT / 'E2'
    (destination / 'checkpoints').mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    warm_graph()
    gate = destination / 'E2a_validation.json'
    if gate.is_file():
        fast = json.loads(gate.read_text(encoding='utf-8'))['fast_validated']
    else:
        try:
            fast = validate(destination)
            write_json(gate, dict(fast_validated=fast, reason='Checks ran. See the corrections, toy and sampling files.'))
        except BudgetReached:
            raise
        except Exception as error:
            fast = False
            write_json(gate, dict(fast_validated=False, reason=f'{type(error).__name__}: {error}'))

    reference = pd.concat([references(dataset, seed, destination) for dataset in DATASETS for seed in range(5)], ignore_index=True)
    reference.to_csv(destination / 'E2d_own_refit.csv', index=False)
    results = []
    for dataset in DATASETS:
        for seed in range(5):
            public = reference.query('dataset == @dataset and seed == @seed and method == "PUBLIC"')
            public_times = {(row.request_type, row.request): row.update_seconds for row in public.itertuples()}
            audit_rng = np.random.default_rng(public_seed(seed, 'v8_oracle_random_audits', dataset))
            slots = audit_rng.choice(np.arange(1, 51), 4, replace=False)
            for name in ('Q', 'DC'):
                old_requests = slots[:2] if name == 'Q' else slots[2:]
                results.append(baseline(dataset, seed, 'PUBLIC', name, 'original', public_times, old_requests, destination))
                if fast:
                    results.append(baseline(dataset, seed, 'PUBLIC', name, 'fast', public_times, old_requests, destination))
                results.append(baseline(dataset, seed, 'DI', name, 'fast' if fast else 'original', public_times, old_requests, destination))
    frame = pd.concat(results, ignore_index=True)
    fields = ['dataset', 'method', 'adapter', 'prep', 'request_type']
    public = frame.query('prep == "PUBLIC"')
    summary = summarize(public, fields, 'update_seconds')
    side_by_side = summary.pivot(index=['dataset', 'method', 'prep', 'request_type'], columns='adapter')
    side_by_side.columns = ['_'.join(column) for column in side_by_side.columns]
    side_by_side.reset_index().to_csv(destination / 'E2a_original_vs_fast.csv', index=False)
    frame.to_csv(destination / 'E2b_oracle.csv', index=False)
    frame.query('prep == "DI"').to_csv(destination / 'E2c_di_ginart.csv', index=False)
    failures = frame.loc[frame.cold_s0_equal.eq(False) | frame.cold_labels_equal.eq(False)]
    failures.to_csv(destination / 'E2b_oracle_failures.csv', index=False)
    utility.run(destination)
    information_matched(frame.query('prep == "DI"'), reference, destination)
    write_json(destination / 'status.json', dict(seconds=time.perf_counter() - start, fast_validated=fast,
        oracle_audits=int(frame.cold_s0_equal.count()), oracle_failures=len(failures)))
