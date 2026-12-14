"""Latency decomposition and sequential deletion experiments for E3."""
from itertools import product
import json
import time

import numpy as np
import pandas as pd

from ..v3.anchors import public_seed
from ..v7.references import Reference
from ..v7.baselines import refit_input
from ..v7.reservoir import Reservoir
from .audit import DATASETS, E1, METHODS, compare_arrays, components, load_context, observe_solver, original_model, probes_for_case, write_json
from .compact_graph import CompactGraph
from .efficiency import requests_for, summarize, timed
from .models import StreamModel
from .protection import OUTPUT


def membership(context, name, model):
    if name == 'RESERVOIR':
        state = model.reservoir_state if isinstance(model, StreamModel) else model
        return context['train_ids'][state.reservoir_]
    if name == 'RANDOM':
        return context['train_ids'][model.graph_.anchor_ids_]
    return None


def cases(context, name, original):
    n = len(context['train_ids'])
    seed = context['seed']
    single = np.random.default_rng(public_seed(seed, 'v6_main_singles')).choice(n, 50, replace=False)
    batch = np.random.default_rng(public_seed(seed, 'deletion')).permutation(n)
    if name == 'PUBLIC':
        individual = [('single_1', single[:1]), ('single_2', single[1:2])]
    else:
        members = original.reservoir_set_ if name == 'RESERVOIR' else original.graph_.anchor_slots_
        individual = []
        for label, hit in (('single_hit', True), ('single_miss', False)):
            chosen = next((i for i in batch if (int(i) in members) == hit), None)
            if chosen is not None:
                individual.append((label, np.array([chosen])))
    individual += [(f'batch_{rate}pct', batch[:max(1, round(n * rate / 100))]) for rate in (1, 5)]
    stream = np.random.default_rng(public_seed(seed, 'v5_stream_order')).permutation(n)
    return individual, stream


def equivalence_cell(context, name, original):
    rows = []
    n = len(context['train_ids'])
    seed = context['seed']
    individual, stream = cases(context, name, original)
    priority = np.random.default_rng(public_seed(seed, 'v8_E1_train_probes')).permutation(n)
    never_order = np.random.default_rng(public_seed(seed, 'v8_E1_never_probes')).permutation(len(context['never_ids']))

    def compare(old, new, old_spectrum, new_spectrum, label, deleted):
        kept = np.setdiff1d(np.arange(n), deleted)
        probes, *_ = probes_for_case(context, kept, deleted, priority, never_order, True)
        left = components(old.graph_, old_spectrum, context['never'], probes, membership(context, name, old))
        right = components(new.graph_, new_spectrum, context['never'], probes, membership(context, name, new))
        for (key, a), (other, b) in zip(left, right, strict=True):
            if key != other:
                raise AssertionError('Different audit components')
            rows.append(dict(dataset=context['dataset'], seed=seed, prep=context['prep'], method=name,
                             case=label, n_deleted=len(deleted), component=key,
                             old_path=old.path_, new_path=new.path_, **compare_arrays(b, a)))

    with observe_solver() as solver:
        for label, deleted in individual:
            old = original.delete(deleted)
            old_spectrum = solver[-1]
            new = StreamModel(original, name, context).delete(deleted)
            compare(old, new, old_spectrum, solver[-1], label, deleted)
            if any(not row['equal'] for row in rows):
                return pd.DataFrame(rows)
        old, new = original, StreamModel(original, name, context)
        for position, index in enumerate(stream[:200], 1):
            old = old.delete([int(index)])
            old_spectrum = solver[-1]
            new.delete([int(index)])
            if position in (50, 100, 200):
                compare(old, new, old_spectrum, solver[-1], f'stream_{position}', stream[:position])
                if any(not row['equal'] for row in rows):
                    return pd.DataFrame(rows)
    return pd.DataFrame(rows)


def timing_cell(dataset, seed, context, name, original):
    n = len(context['train_ids'])
    rows = []
    for _, position, deleted in requests_for(context, rates=()):
        label_ids = np.random.default_rng(public_seed(seed, 'v8_label_one', position)).permutation(n)
        for mode in ('auto', 'incremental'):
            model = StreamModel(original, name, context)
            _, update = timed(lambda: model.delete(deleted, mode=mode))
            query = next(index for index in label_ids if index not in model.deleted_)
            single_label, label_one = timed(lambda: model.label_one(query))
            labels, label_all = timed(model.label)
            if single_label != labels[np.searchsorted(model.graph_.label_ids_, query)]:
                raise AssertionError('LABEL-ONE differs from LABEL-ALL')
            graph = model.graph_
            rows.append(dict(dataset=dataset, seed=seed, method=name, prep=context['prep'], request=position,
                mode=mode, path=model.path_, hit=model.hit_, update_seconds=update, label_one_seconds=label_one,
                label_all_seconds=label_all, total_seconds=update + label_all, estimated_incremental=graph.estimated_incremental_,
                estimated_rebuild=graph.estimated_rebuild_, compacted_views=graph.compacted_views_,
                compaction_seconds=graph.compaction_seconds_))
    return pd.DataFrame(rows)


def batch_cell(context, name, original, matched_times):
    n = len(context['train_ids'])
    order = np.random.default_rng(public_seed(context['seed'], 'deletion')).permutation(n)
    rows = []
    sizes = [('fixed', b, b) for b in (1, 10, 100)]
    sizes.extend(('percent', pct, max(1, round(n * pct / 100))) for pct in (1, 5, 10))
    for kind, nominal, size in sizes:
        deleted = order[:size]
        model = StreamModel(original, name, context)
        _, update = timed(lambda: model.delete(deleted))
        graph = model.graph_
        if name == 'RESERVOIR':
            # Same private keys, deterministic cold fit on the retained set.
            _, refit = timed(model.reservoir_rebuild)
        else:
            _, refit = timed(graph.rebuild)
        rows.append(dict(dataset=context['dataset'], seed=context['seed'], method=name, prep=context['prep'],
            size_kind=kind, size_requested=nominal, n_deleted=size, n_train=n, hit=model.hit_,
            affected_rows=graph.rows_recomputed_, path=model.path_, update_seconds=update, own_refit_seconds=refit,
            matched_seconds=matched_times[size], estimated_incremental=graph.estimated_incremental_,
            estimated_rebuild=graph.estimated_rebuild_, compaction_seconds=graph.compaction_seconds_))
    return pd.DataFrame(rows)


def fit_stream_start(context, name, original, implementation):
    graph_type = type(original.graph_) if implementation == 'v7' else CompactGraph
    if name == 'RESERVOIR':
        if implementation == 'v7':
            return timed(original.cold)
        model = StreamModel(original, name, context)
        _, elapsed = timed(model.reservoir_rebuild)
        return model, elapsed
    graph = original.graph_
    fitted, elapsed = timed(lambda: graph_type(graph.n_clusters, graph.seed, graph.anchors_, permutations=graph.permutations_,
                                                dynamic_alignment=graph.dynamic_alignment, anchor_ids=graph.anchor_ids_,
                                                k=graph.k).fit(context['train']))
    for attr in ('spec_', 'anchor_state_', 'fit_seed_', 'm_cap_reason_'):
        setattr(fitted, attr, getattr(graph, attr))
    from copy import copy
    initial = copy(original)
    initial.graph_ = fitted
    if implementation == 'v8':
        initial = StreamModel(initial, name, context)
    return initial, elapsed


def stream_cell(context, name, original, implementation, output):
    n = len(context['train_ids'])
    dataset, seed = context['dataset'], context['seed']
    order = np.random.default_rng(public_seed(seed, 'v5_stream_order')).permutation(n)[:2000]
    model, train_seconds = fit_stream_start(context, name, original, implementation)
    rows = []
    try:
        for position, record in enumerate(order, 1):
            model, update = timed(lambda: model.delete([int(record)]))
            graph = model.graph_
            r = len(model.reservoir_state.reservoir_) if implementation == 'v8' and name == 'RESERVOIR' else len(model.reservoir_) if name == 'RESERVOIR' else None
            rows.append(dict(dataset=dataset, seed=seed, method=name, prep=context['prep'], implementation=implementation,
                position=position, update_ms=update * 1000, hit=model.hit_, path=model.path_, n_retained=n-position,
                r_fraction=r / (n-position) if r is not None else None, r=r, train_seconds=train_seconds,
                estimated_incremental=getattr(graph, 'estimated_incremental_', np.nan),
                estimated_rebuild=getattr(graph, 'estimated_rebuild_', np.nan),
                compaction_seconds=getattr(graph, 'compaction_seconds_', 0.)))
            if position % 100 == 0:
                pd.DataFrame(rows).to_csv(output, index=False)
                print(f'E3c {dataset} {name} {implementation} seed {seed}: {position}/2000', flush=True)
    finally:
        if rows and len(rows) % 100:
            pd.DataFrame(rows).to_csv(output, index=False)
    return pd.DataFrame(rows)


def retrain_checkpoints(dataset, seed):
    context = load_context(dataset, seed, 'PUBLIC')
    n = len(context['train_ids'])
    order = np.random.default_rng(public_seed(seed, 'v5_stream_order')).permutation(n)[:2000]
    rows = []
    for method in ('MATCHED-RETRAIN', 'FRESH-RETRAIN'):
        initial = Reference(context, method)
        for position in (0, 500, 1000, 1500, 2000):
            prior = refit_input(initial, order, max(0, position - 1))
            request = [int(order[position - 1])] if position else []
            _, seconds = timed(lambda: prior.delete(request))
            rows.append(dict(dataset=dataset, seed=seed, method=method, position=position, update_seconds=seconds))
    return pd.DataFrame(rows)


def slopes(stream):
    rows = []
    group_by = ['dataset', 'method', 'implementation', 'hit']
    for keys, group in stream.groupby(group_by):
        parts = [part[['position', 'update_ms']].to_numpy() for _, part in group.groupby('seed')]

        def slope(samples):
            values = np.concatenate(samples)
            return np.polyfit(values[:, 0], values[:, 1], 1)[0] if len(np.unique(values[:, 0])) > 1 else np.nan

        lo = hi = np.nan
        interval = 'unavailable with fewer than three completed seeds'
        if len(parts) == 3:
            estimates = [slope(sample) for sample in product(parts, repeat=len(parts))]
            lo, hi = np.nanquantile(estimates, [.025, .975])
            interval = 'exhaustive seed bootstrap percentile'
        rows.append(dict(zip(group_by, keys), slope_ms_per_request=slope(parts), ci_low=lo, ci_high=hi,
                         ci_method=interval, n_seeds=len(parts), n=len(group)))
    return pd.DataFrame(rows)


def amortize(stream, checkpoints):
    frames = []
    for (dataset, seed, method, implementation), group in stream.groupby(['dataset', 'seed', 'method', 'implementation']):
        group = group.sort_values('position')
        points = group.position.to_numpy()
        cumulative = group.train_seconds.iloc[0] + group.update_ms.cumsum().to_numpy() / 1000
        for refit, reference in checkpoints.query('dataset == @dataset and seed == @seed').groupby('method'):
            reference = reference.sort_values('position')
            retraining = np.interp(points, reference.position, reference.update_seconds).cumsum()
            crossing = points[cumulative <= retraining]
            frames.append(pd.DataFrame(dict(dataset=dataset, seed=seed, method=method,
                implementation=implementation, reference=refit, position=points, cumulative_update_seconds=cumulative,
                cumulative_retrain_seconds=retraining, break_even_request=int(crossing[0]) if len(crossing) else None)))
    return pd.concat(frames, ignore_index=True)


def run():
    if json.loads((E1 / 'status.json').read_text(encoding='utf-8'))['status'] != 'pass':
        raise RuntimeError('E3 requires a passing E1 audit')
    from ..v6.warm import warm_graph
    warm_graph()
    destination = OUTPUT / 'E3'
    saved = destination / 'checkpoints'
    saved.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    audits = []
    for dataset in DATASETS:
        for name, prep, method in METHODS:
            for seed in range(2):
                path = saved / f'equivalence_{dataset}_{name}_{seed}.csv'
                if path.is_file():
                    frame = pd.read_csv(path)
                else:
                    context = load_context(dataset, seed, prep)
                    model = original_model(context, name, prep, method)
                    frame = equivalence_cell(context, name, model)
                    frame.to_csv(path, index=False)
                audits.append(frame)
                mismatches = int((~frame.equal).sum())
                print(f'E3a {dataset} {name} seed {seed}: {mismatches} mismatches', flush=True)
                if mismatches:
                    pd.concat(audits, ignore_index=True).to_csv(destination / 'E3a_equivalence.csv', index=False)
                    write_json(destination / 'status.json', dict(status='stop_E3', mismatches=mismatches,
                        seconds=time.perf_counter() - started))
                    return False
    audited = pd.concat(audits, ignore_index=True)
    audited.to_csv(destination / 'E3a_equivalence.csv', index=False)

    timing_cells = []
    for dataset in DATASETS:
        for name, prep, method in METHODS:
            for seed in range(5):
                path = saved / f'latency_{dataset}_{name}_{seed}.csv'
                if path.is_file():
                    frame = pd.read_csv(path)
                else:
                    context = load_context(dataset, seed, prep)
                    model = original_model(context, name, prep, method)
                    frame = timing_cell(dataset, seed, context, name, model)
                    frame.to_csv(path, index=False)
                timing_cells.append(frame)
                print(f'E3b {dataset} {name} seed {seed}: {len(frame)} mode/request timings', flush=True)
    latency = pd.concat(timing_cells, ignore_index=True)
    latency.to_csv(destination / 'E3b_latency.csv', index=False)
    keys = ['dataset', 'method', 'prep', 'mode']
    rebuilds = latency.assign(rebuilt=latency.path.eq('rebuild'), forced_anchor_rebuild=latency.path.eq('rebuild_reservoir_hit')).groupby(keys)[['rebuilt', 'forced_anchor_rebuild']].mean().reset_index()
    panels = [summarize(latency, keys, metric).assign(metric=metric) for metric in
              ('update_seconds', 'label_one_seconds', 'label_all_seconds', 'total_seconds')]
    pd.concat(panels).merge(rebuilds, on=keys).to_csv(destination / 'E3b_latency_summary.csv', index=False)

    streams = []
    references = []
    for dataset in ('Reuters', 'NUS-WIDE-OBJ'):
        for seed in range(3):
            path = saved / f'checkpoint_retrain_{dataset}_{seed}.csv'
            if not path.is_file():
                retrain_checkpoints(dataset, seed).to_csv(path, index=False)
            references.append(pd.read_csv(path))
            print(f'E3c {dataset} seed {seed}: matched and fresh checkpoint timings recorded', flush=True)
        for name, prep, method in METHODS:
            for seed in range(3):
                context = load_context(dataset, seed, prep)
                model = original_model(context, name, prep, method)
                for implementation in ('v7', 'v8'):
                    path = saved / f'stream_{dataset}_{name}_{seed}_{implementation}.csv'
                    frame = pd.read_csv(path) if path.is_file() else pd.DataFrame()
                    if len(frame) != 2000:
                        if not frame.empty:
                            audit_path = path.with_name(path.stem + f'_interrupted_{time.time_ns()}.csv')
                            path.rename(audit_path)
                        frame = stream_cell(context, name, model, implementation, path)
                    streams.append(frame)
    stream = pd.concat(streams, ignore_index=True)
    stream.to_csv(destination / 'E3c_stream.csv', index=False)
    slopes(stream).to_csv(destination / 'E3c_slopes.csv', index=False)
    refits = pd.concat(references, ignore_index=True)
    refits.to_csv(destination / 'E3c_nonprivate_checkpoints.csv', index=False)

    batches = []
    for dataset in DATASETS:
        for seed in range(5):
            path = saved / f'batch_{dataset}_{seed}.csv'
            if path.is_file():
                batches.append(pd.read_csv(path))
                continue
            context = load_context(dataset, seed, 'PUBLIC')
            n = len(context['truth'])
            order = np.random.default_rng(public_seed(seed, 'deletion')).permutation(n)
            sizes = {1, 10, 100, *(max(1, round(n * rate)) for rate in (.01, .05, .10))}
            match = Reference(context, 'MATCHED-RETRAIN')
            times = {size: timed(lambda: match.delete(order[:size]))[1] for size in sizes}
            parts = []
            for name, prep, method in METHODS:
                context = load_context(dataset, seed, prep)
                model = original_model(context, name, prep, method)
                parts.append(batch_cell(context, name, model, times))
            frame = pd.concat(parts, ignore_index=True)
            frame.to_csv(path, index=False)
            batches.append(frame)
            print(f'E3d {dataset} seed {seed}: {len(frame)} batch timings', flush=True)
    pd.concat(batches, ignore_index=True).to_csv(destination / 'E3d_batch_size.csv', index=False)
    amortize(stream, refits).to_csv(destination / 'E3e_amortized.csv', index=False)
    write_json(destination / 'status.json', dict(status='E3a_to_E3e_complete', seconds=time.perf_counter() - started,
                                                stream_rows=len(stream), latency_rows=len(latency)))
    return True
