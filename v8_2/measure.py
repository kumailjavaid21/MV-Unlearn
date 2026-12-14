"""Use fresh processes for independent E3c replays and checkpoint checks."""
import argparse
from contextlib import nullcontext
import csv
import os
import subprocess
import sys
import time

from diagnose import DATASETS, E3A, METHODS, STREAM, VERSIONS, read
from protection import OUTPUT, ROOT


CHECKPOINTS = OUTPUT / 'checkpoints'
HASH_FIELDS = ('dataset', 'method', 'implementation', 'seed', 'position', 'component', 'sha256', 'dtype', 'shape')


def signature(row):
    return tuple(row[k] for k in ('position', 'component', 'sha256', 'dtype', 'shape'))


def hashes_by_position(rows):
    positions = {}
    for row in rows:
        positions.setdefault(int(row['position']), {})[row['component']] = (row['sha256'], row['dtype'], row['shape'])
    return positions


def stream_id(dataset, method, version, seed):
    return f'{dataset}_{method}_{version}_{seed}'


def child(dataset, method, version, seed, mode, repetition):
    from preflight import (fit_stream_start, load_context, np, observe_solver, original_model, public_seed,
                           state_evidence, warm_graph)

    prep, delete = ('PUBLIC', 'ROW-DELETE') if method == 'PUBLIC' else ('DI', 'R-DELETE')
    context = load_context(dataset, seed, prep)
    context['directory'] = str(OUTPUT / 'work' / context['identifier'])
    source_version = 'v8' if version == 'v8_2' else version
    frozen = {int(r['position']): r for r in read(STREAM) if (r['dataset'], r['method'], r['implementation'], r['seed'])
              == (dataset, method, source_version, str(seed))}
    if sorted(frozen) != list(range(1, 2001)):
        raise AssertionError('Frozen metadata does not cover the full stream')
    archived = {}
    for row in read(E3A):
        if (row['dataset'], row['method'], row['seed']) == (dataset, method, str(seed)) and row['case'].startswith('stream_'):
            side = 'cold' if version == 'v7' else 'unlearned'
            archived.setdefault(int(row['n_deleted']), {})[row['component']] = tuple(
                row[f'{key}_{side}'] for key in ('hash', 'dtype', 'shape'))
    name = stream_id(dataset, method, version, seed)
    reference = {}
    if mode in ('profile', 'fixed'):
        input_file = CHECKPOINTS / f'{stream_id(dataset, method, source_version, seed)}_reference_1.csv'
        reference = hashes_by_position(read(input_file))
        if sorted(reference) != list(range(50, 2001, 50)):
            raise AssertionError('Incomplete replay-reference hashes')
    warm_graph()
    original = original_model(context, method, prep, delete)
    if mode == 'fixed':
        from fix import fit_fixed
        model, train_seconds = fit_fixed(context, method, original)
    else:
        model, train_seconds = fit_stream_start(context, method, original, version)
    n = len(context['train_ids'])
    order = np.random.default_rng(public_seed(seed, 'v5_stream_order')).permutation(n)
    priority = np.random.default_rng(public_seed(seed, 'v8_E1_train_probes')).permutation(n)
    never_order = np.random.default_rng(public_seed(seed, 'v8_E1_never_probes')).permutation(len(context['never_ids']))
    prefix = CHECKPOINTS / f'{name}_{mode}_{repetition}'
    profile = nullcontext(None)
    if mode == 'profile':
        from profile_stream import instrumentation
        profile = instrumentation(dataset, method, version, frozen, prefix)
    timings = []
    started = time.perf_counter()
    with prefix.with_suffix('.csv').open('x', newline='', encoding='utf-8') as stream, observe_solver() as solver, profile as meter:
        writer = csv.writer(stream)
        writer.writerow(HASH_FIELDS)
        for position, index in enumerate(order[:2000], 1):
            if meter is not None:
                model, elapsed = meter.update(model, int(index), position, n)
            else:
                prior_depth = max(model.graph_.depths()) if mode == 'fixed' else None
                t = time.perf_counter()
                model = model.delete([int(index)])
                elapsed = time.perf_counter() - t
            graph = model.graph_
            row = frozen[position]
            if (str(model.hit_) != row['hit'] or model.path_ != row['path']
                    or n-len(graph.deleted_) != int(row['n_retained'])):
                raise AssertionError(f'{name} {mode} metadata mismatch at {position}')
            if mode == 'fixed':
                timings.append(dict(dataset=dataset, seed=seed, method=method, prep=prep, implementation=version,
                    position=position, update_ms=elapsed*1000, hit=model.hit_, path=model.path_, n_retained=n-position,
                    train_seconds=train_seconds, overlay_depth=max(graph.depths()), overlay_depth_before=prior_depth,
                    rows_recomputed=graph.rows_recomputed_, view_rows_recomputed=graph.view_rows_recomputed_,
                    estimated_incremental=graph.estimated_incremental_, estimated_rebuild=graph.estimated_rebuild_,
                    compaction_seconds=graph.compaction_seconds_))
            if position % 50:
                continue
            actual = state_evidence(context, method, model, solver[-1], order, position, priority, never_order)
            for expected in (archived.get(position), reference.get(position)):
                if expected is not None and actual != expected:
                    unequal = sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))
                    raise AssertionError(f'{name} {mode} hash mismatch at {position}: {unequal}')
            writer.writerows((dataset, method, version, seed, position, component, *evidence)
                             for component, evidence in actual.items())
            stream.flush()
            if meter is not None:
                meter.compaction_samples(model, position, n)
            if position % 500 == 0:
                print(f'{name} {mode} {repetition}: {position}/2000', flush=True)
    if timings:
        with prefix.with_name(prefix.name+'_timings.csv').open('x', newline='', encoding='utf-8') as out:
            writer = csv.DictWriter(out, fieldnames=list(timings[0]))
            writer.writeheader()
            writer.writerows(timings)
    with prefix.with_suffix('.ok').open('x', encoding='utf-8') as mark:
        mark.write(f'2000 metadata matches\n40 checkpoints\n{time.perf_counter()-started:.3f} seconds\n')


def run_child(dataset, method, version, seed, mode, repetition, deadline):
    name = stream_id(dataset, method, version, seed)
    prefix = CHECKPOINTS / f'{name}_{mode}_{repetition}'
    if prefix.with_suffix('.ok').is_file():
        return
    remaining = deadline-time.time()
    if remaining <= 0:
        raise TimeoutError('v8.2 deadline reached')
    command = [sys.executable, '-B', '-u', __file__, 'child', dataset, method, version, str(seed), mode, str(repetition)]
    with prefix.with_suffix('.log').open('x', encoding='utf-8') as log:
        subprocess.run(command, cwd=ROOT, env=dict(os.environ, PYTHONIOENCODING='utf-8'),
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=remaining)


def reference_grid(deadline):
    CHECKPOINTS.mkdir(exist_ok=True)
    for dataset in DATASETS:
        for method in METHODS:
            for version in VERSIONS:
                pair(dataset, method, version, 0, deadline)
    publish_references()


def checked_reference(name):
    first, second = (read(CHECKPOINTS/f'{name}_reference_{i}.csv') for i in (1, 2))
    if [signature(r) for r in first] != [signature(r) for r in second] or len(hashes_by_position(first)) != 40:
        raise AssertionError(f'The two independent unprofiled replays differ for {name}')
    return [dict(r, evidence='replay reference', sha256_replay_2=s['sha256']) for r,s in zip(first, second, strict=True)]


def pair(dataset, method, version, seed, deadline):
    for repetition in (1, 2):
        run_child(dataset, method, version, seed, 'reference', repetition, deadline)
    name = stream_id(dataset, method, version, seed)
    count = len(checked_reference(name))
    print(f'{name}: {count} component hashes match across two replays', flush=True)


def publish_references():
    names = sorted(p.stem.removesuffix('_reference_2') for p in CHECKPOINTS.glob('*_reference_2.ok'))
    records = [row for name in names for row in checked_reference(name)]
    with (OUTPUT/'replay_reference_hashes.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('reference', 'profile', 'fixed', 'child'))
    parser.add_argument('args', nargs='*')
    options = parser.parse_args()
    if options.action == 'child':
        dataset, method, version, seed, mode, repetition = options.args
        child(dataset, method, version, int(seed), mode, int(repetition))
    else:
        deadline = float(options.args[0])
        if options.action == 'reference':
            reference_grid(deadline)
        elif options.action == 'profile':
            if not (OUTPUT/'replay_reference_hashes.csv').is_file():
                raise AssertionError('The independent reference gate must pass before profiling')
            for dataset in DATASETS:
                for method in METHODS:
                    for version in VERSIONS:
                        run_child(dataset, method, version, 0, 'profile', 1, deadline)
        else:
            if not (OUTPUT/'equivalence_passed.txt').is_file():
                raise AssertionError('E3a equivalence must pass before final stream timings')
            for dataset in DATASETS:
                for seed in range(3):
                    if seed:
                        pair(dataset, 'RANDOM', 'v8', seed, deadline)
                    run_child(dataset, 'RANDOM', 'v8_2', seed, 'fixed', 1, deadline)
            publish_references()


if __name__ == '__main__':
    main()
