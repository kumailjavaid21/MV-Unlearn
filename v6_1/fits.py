from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np
import pandas as pd

from ..eval.metrics import quality
from ..v3.anchors import public_seed
from ..v6.factory import Spec, MAIN_SPECS, build, label, matched, update, anchor_count
from ..v6.protocol import LARGE
from ..v6.warm import warm_graph
from .common import OUTPUT, OLD, prepare, model_for_capacity

CAPACITY_DATA = ['MNIST-10k', 'Reuters', 'OutdoorScene']
CAPACITY_STRATEGIES = [('NONPRIVATE', 'PUBLIC'), ('RANDOM', 'DI'), ('RANDOM', 'PUBLIC')]


def utility_job(task):
    name, seed = task
    for spec in MAIN_SPECS:
        directory = OUTPUT / 'jobs' / f'{name}_{spec.prep}_50_{seed}'
        path = directory / f'utility_{spec.key()}.csv'
        if path.exists():
            continue
        ctx = prepare(name, seed, spec.prep)
        started = time.perf_counter()
        cache_for_b = name in ('MNIST-10k', 'Reuters') and spec.multiple == 20 and spec.strategy != 'PUBLIC'
        if cache_for_b:
            from ..v6.experiment import target
            model = target(ctx, spec)
            update_seconds, label_seconds = model.original_update_seconds_, model.original_label_seconds_
        else:
            model = build(ctx, ctx['train'], spec, 'target')
            update_seconds = time.perf_counter() - started
            label_seconds = label(model)
        row = dict(dataset=name, seed=seed, strategy=spec.strategy, prep=spec.prep,
                   multiple=spec.multiple, n_anchors=model.n_anchors, n_train=len(ctx['train'][0]),
                   m_cap_reason=model.m_cap_reason_, **quality(model.labels_, ctx['truth']),
                   fit_update_seconds=update_seconds, label_seconds=label_seconds,
                   spectral_seed=model.seed, anchor_n_init=ctx['n_init'], source='v6.1 new seed',
                   context_source=ctx['context_source'])
        pd.DataFrame([row]).to_csv(path, index=False)
        del model
        print(f'utility {name} seed={seed} {spec.key()} complete', flush=True)
    return name, seed


def run_utility():
    tasks = [(name, seed) for name in LARGE for seed in range(5, 10)]
    with ProcessPoolExecutor(max_workers=4, initializer=warm_graph) as executor:
        list(executor.map(utility_job, tasks))
    old = pd.read_csv(OLD / 'base_health.csv', float_precision='round_trip')
    old = old[old.study.eq('main')].copy()
    old['fit_update_seconds'] = old.update_seconds
    old['source'] = 'v6 base_health.csv (unchanged)'
    new = pd.concat([pd.read_csv(p, float_precision='round_trip') for p in sorted((OUTPUT / 'jobs').glob('*/utility_*.csv'))], ignore_index=True)
    columns = ['dataset', 'seed', 'strategy', 'prep', 'multiple', 'n_anchors', 'n_train',
               'm_cap_reason', 'acc', 'nmi', 'ari', 'fit_update_seconds', 'label_seconds', 'source']
    frame = pd.concat([old[columns], new[columns]], ignore_index=True)
    keys = ['dataset', 'seed', 'strategy', 'prep', 'multiple']
    assert len(frame) == 640 and not frame.duplicated(keys).any()
    assert frame.groupby(['dataset', 'strategy', 'prep', 'multiple']).seed.nunique().eq(10).all()
    frame.sort_values(keys).to_csv(OUTPUT / 'utility_base_fits.csv', index=False)


def capacity_job(task):
    name, seed, multiple, strategy, prep = task
    spec = Spec(strategy, prep, multiple)
    directory = OUTPUT / 'jobs' / f'{name}_{prep}_50_{seed}'
    done = directory / f'capacity_{spec.key()}.csv'
    if done.exists():
        return str(done)
    ctx = prepare(name, seed, prep)
    started = time.perf_counter()
    original, source = model_for_capacity(ctx, spec)
    metrics = quality(original.labels_, ctx['truth'])
    n = len(ctx['train'][0])
    chosen = np.random.default_rng(public_seed(seed, 'v6_main_singles')).choice(n, 50, replace=False)
    partial = directory / f'capacity_requests_{spec.key()}.csv'
    records = pd.read_csv(partial).to_dict('records') if partial.exists() else []
    completed = {int(row['request']) for row in records}
    method = 'MATCHED-RETRAIN' if strategy == 'NONPRIVATE' else 'R-DELETE'
    for j, index in enumerate(chosen):
        if j in completed:
            continue
        before = time.perf_counter()
        if strategy == 'NONPRIVATE':
            changed = matched(ctx, original, ctx['train'], [int(index)], ('single', j, 'matched'))
        else:
            changed = update(ctx, original, ctx['train'], [int(index)], 'R-DELETE', ('single', j, 'R-DELETE'))
        seconds = time.perf_counter() - before
        records.append(dict(dataset=name, seed=seed, strategy=strategy, prep=prep, multiple=multiple,
                            n_anchors=original.n_anchors, method=method, request=j,
                            update_seconds=seconds, anchor_hit=int(index) in original.anchor_slots_,
                            dispatcher_path=getattr(changed, 'dispatcher_path_', 'matched_retrain')))
        del changed
        if (j + 1) % 10 == 0:
            pd.DataFrame(records).to_csv(partial, index=False)
    requests = pd.DataFrame(records).sort_values('request')
    assert len(requests) == 50 and requests.request.nunique() == 50
    requests.to_csv(partial, index=False)
    row = dict(dataset=name, seed=seed, strategy=strategy, prep=prep, multiple=multiple,
               n_anchors=original.n_anchors, requested_m=multiple * ctx['n_clusters'], n_train=n,
               m_cap_reason=anchor_count(ctx, spec)[1], **metrics, method=method,
               update_mean_seconds=requests.update_seconds.mean(),
               update_median_seconds=requests.update_seconds.median(),
               anchor_hit_fraction=requests.anchor_hit.mean(), expected_anchor_hit_fraction=original.n_anchors / n if strategy == 'RANDOM' else 0.,
               n_requests=50, elapsed_seconds=time.perf_counter() - started, source=source)
    pd.DataFrame([row]).to_csv(done, index=False)
    print(f'capacity {name} seed={seed} {spec.key()} complete ({row["elapsed_seconds"]:.1f}s)', flush=True)
    return str(done)


def run_capacity_wave(multiple):
    tasks = [(name, seed, multiple, strategy, prep) for name in CAPACITY_DATA
             for seed in range(10) for strategy, prep in CAPACITY_STRATEGIES]
    with ProcessPoolExecutor(max_workers=4, initializer=warm_graph) as executor:
        paths = list(executor.map(capacity_job, tasks))
    frame = pd.concat([pd.read_csv(p, float_precision='round_trip') for p in paths], ignore_index=True)
    assert len(frame) == 90
    frame.to_csv(OUTPUT / f'capacity_{multiple}c.csv', index=False)
    return frame
