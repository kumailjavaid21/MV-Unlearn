"""E3f profiles each seed/method/implementation in a fresh interpreter."""
from contextlib import ExitStack
from copy import copy
import json
import os
import subprocess
import sys
from threading import Event, Thread
import time
import tracemalloc
from unittest.mock import patch

import numpy as np
import pandas as pd
import psutil

from ..v3.anchors import public_seed
from ..v6 import factory
from ..v6.warm import warm_graph
from ..v7 import ginart_adapters
from ..v5.graph import RowCache
from ..v7.references import Reference
from .audit import DATASETS, METHODS, load_context, original_model, write_json
from .compact_graph import CompactGraph
from .ginart_adapters_fast import adapter_scope
from .history import fit_stream_start
from .protection import OUTPUT, ROOT


def fit_and_update(dataset, name, implementation, seed, fast_validated, after_fit):
    prep = 'DI' if name in ('RANDOM', 'RESERVOIR') else 'PUBLIC'
    from .large_scale import NAME
    if dataset == NAME:
        return fit_and_update_large(name, implementation, seed, prep, fast_validated, after_fit)
    context = load_context(dataset, seed, prep)
    order = np.random.default_rng(public_seed(seed, 'v5_stream_order')).permutation(len(context['truth']))[:50]
    with ExitStack() as stack:
        if name in ('Q', 'DC'):
            stack.enter_context(adapter_scope(fast=implementation == 'v8' and fast_validated))
            if implementation == 'v8':
                stack.enter_context(patch.object(ginart_adapters, 'GraphModel', CompactGraph))
            model = ginart_adapters.GinartPipeline(context, name)
        elif name == 'NONPRIVATE-MATCHED':
            if implementation == 'v8':
                stack.enter_context(patch.object(factory, 'GraphModel', CompactGraph))
            model = Reference(context, 'MATCHED-RETRAIN')
            fit = copy(model)
            fit.graph_ = factory.build(context, context['train'], model.origin_.spec_, 'target',
                                       fit_seed=model.origin_.fit_seed_, m=model.m)
            model = fit
            del fit
        else:
            method = next(method for key, _, method in METHODS if key == name)
            original = original_model(context, name, prep, method)
            if tracemalloc.is_tracing():
                # fit_stream_start normally times the fit. During diagnostic
                # tracing execute the very same calls without the timing guard.
                def measured(call):
                    return call(), None
                stack.enter_context(patch('mvunlearn.v8.history.timed', measured))
            model, _ = fit_stream_start(context, name, original, implementation)
            del original
        after_fit(model)
        for i in order:
            model = model.delete([int(i)])
    return model


def fit_and_update_large(name, implementation, seed, prep, fast_validated, after_fit):
    from .large_scale import NAME, context_for, initial, validated_data
    from .models import StreamModel
    schema = json.loads((OUTPUT/'E4/verified_mat_schema.json').read_text(encoding='utf-8'))
    features, truth, _ = validated_data(ROOT / schema['path'])
    context = context_for(features, truth, seed, prep)
    order = np.random.default_rng(public_seed(seed, 'v5_stream_order')).permutation(len(context['truth']))[:50]
    with ExitStack() as stack:
        if name in ('Q','DC'):
            stack.enter_context(adapter_scope(fast=implementation=='v8' and fast_validated))
            stack.enter_context(patch.object(ginart_adapters,'SPECS',{**ginart_adapters.SPECS,NAME:(len(truth),)}))
            if implementation == 'v8':
                stack.enter_context(patch.object(ginart_adapters,'GraphModel',CompactGraph))
            model = ginart_adapters.GinartPipeline(context,name)
        else:
            if implementation == 'v8':
                stack.enter_context(patch.object(factory,'GraphModel',CompactGraph))
                stack.enter_context(patch('mvunlearn.v8.large_scale.GraphModel',CompactGraph))
                stack.enter_context(patch('mvunlearn.v7.reservoir.GraphModel',CompactGraph))
            learner = 'NONPRIVATE' if name=='NONPRIVATE-MATCHED' else name
            model = initial(context,learner)
            if implementation == 'v8' and name != 'NONPRIVATE-MATCHED':
                model = StreamModel(model,name,context)
        del features, truth
        after_fit(model)
        for i in order:
            model = model.delete([int(i)])
    return model


def profile_cell(dataset, name, implementation, seed, mode, path):
    process = psutil.Process()
    end = Event()
    warm_graph()
    peak_rss = 0
    output = dict(dataset=dataset, method=name, implementation=implementation, seed=seed, mode=mode)
    result_file = OUTPUT / 'E2/E2a_validation.json'
    fast = json.loads(result_file.read_text(encoding='utf-8'))['fast_validated'] if result_file.is_file() else False

    def sampler():
        nonlocal peak_rss
        while not end.is_set():
            peak_rss = max(peak_rss, process.memory_info().rss)
            end.wait(.01)

    def after_fit(model):
        if mode == 'rss':
            output['rss_after_fit'] = process.memory_info().rss
            output['logical_array_bytes_after_fit'] = logical_bytes(model)

    if mode == 'rss':
        thread = Thread(target=sampler, daemon=True)
        thread.start()
    elif mode == 'tracemalloc':
        tracemalloc.start()
    else:
        raise ValueError(mode)
    started = time.perf_counter()
    try:
        model = fit_and_update(dataset, name, implementation, seed, fast, after_fit)
        if mode == 'rss':
            output['rss_after_50'] = process.memory_info().rss
            output['logical_array_bytes_after_50'] = logical_bytes(model)
        else:
            output['tracemalloc_peak_bytes'] = tracemalloc.get_traced_memory()[1]
    finally:
        if mode == 'rss':
            end.set()
            thread.join()
        else:
            tracemalloc.stop()
    if mode == 'rss':
        output['peak_rss_bytes'] = max(peak_rss, output['rss_after_fit'], output['rss_after_50'])
    output['elapsed_seconds'] = time.perf_counter() - started
    write_json(path, output)


def logical_bytes(model):
    seen = set()

    def measure(value):
        if id(value) in seen:
            return 0
        if isinstance(value, np.ndarray):
            seen.add(id(value))
            return value.nbytes
        if isinstance(value, dict):
            seen.add(id(value))
            return sum(measure(child) for child in value.values())
        if isinstance(value, (list, tuple)):
            seen.add(id(value))
            return sum(measure(child) for child in value)
        if isinstance(value, RowCache):
            seen.add(id(value))
            return measure(value.order) + measure(value.distances) + measure(value.overrides) + measure(value.parent)
        return 0

    def fields(instance):
        return {key: value for key, value in vars(instance).items() if key not in ('ctx_', 'ctx', 'bank')}

    metadata = getattr(model, 'reservoir_state', model)
    entries = [fields(model), fields(model.graph_), fields(metadata)]
    if hasattr(metadata, 'origin_'):
        entries.append(fields(metadata.origin_))
    entries.extend(fields(learner) for learner in getattr(metadata, 'learners_', []))
    return measure(entries)


def run_profiles(deadline, stage, datasets, methods, seeds, label):
    directory = stage / 'memory_checkpoints'
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    finished = True
    start = time.perf_counter()
    for dataset in datasets:
        for name in methods:
            for implementation in ('v7', 'v8'):
                for seed in seeds:
                    for mode in ('rss', 'tracemalloc'):
                        path = directory / f'{dataset}_{name}_{implementation}_{seed}_{mode}.json'
                        if not path.is_file():
                            remaining = deadline - time.monotonic()
                            if remaining <= 120:
                                finished = False
                                continue
                            log = path.with_suffix('.log')
                            try:
                                with log.open('a', encoding='utf-8') as stream:
                                    subprocess.run([sys.executable, '-B', '-u', str(ROOT / 'v8/run.py'), 'memory-cell',
                                        dataset, name, implementation, str(seed), mode, str(path)], cwd=ROOT,
                                        env=dict(os.environ, PYTHONIOENCODING='utf-8'), stdout=stream,
                                        stderr=subprocess.STDOUT, check=True, timeout=remaining - 90)
                            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
                                finished = False
                                write_json(path.with_name(path.stem + '_failure.json'), dict(error=type(error).__name__, log=str(log)))
                                print(f'{label} {path.stem}: {type(error).__name__}', flush=True)
                                continue
                        rows.append(json.loads(path.read_text(encoding='utf-8')))
                        print(f'{label} {path.stem}: recorded', flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(stage / f'{label}_memory_runs.csv', index=False)
    keys = ['dataset', 'method', 'implementation', 'seed']
    if not frame.empty:
        rss = frame.query('mode == "rss"').reindex(columns=keys+['peak_rss_bytes','rss_after_fit','rss_after_50',
                             'logical_array_bytes_after_fit','logical_array_bytes_after_50'])
        trace = frame.query('mode == "tracemalloc"')[keys+['tracemalloc_peak_bytes']]
        rss.merge(trace, on=keys, how='outer', validate='one_to_one').to_csv(stage / f'{label}_memory.csv', index=False)
    write_json(stage / f'{label}_status.json', dict(complete=finished, rows=len(frame), expected_runs=len(datasets)*len(methods)*len(seeds)*4,
                                              elapsed_seconds=time.perf_counter() - start))
    return finished


def run(deadline):
    return run_profiles(deadline, OUTPUT/'E3', DATASETS, ('PUBLIC','RANDOM','RESERVOIR','NONPRIVATE-MATCHED','Q','DC'), range(3), 'E3f')


def run_large(deadline, ginart_enabled):
    from .large_scale import NAME
    methods = ('PUBLIC','RANDOM','RESERVOIR','NONPRIVATE-MATCHED')
    if ginart_enabled:
        methods += ('Q','DC')
    return run_profiles(deadline, OUTPUT/'E4', (NAME,), methods, range(1), 'large')
