"""Replay the prefixes with frozen E3a hashes, without enabling cProfile."""
import csv
from copy import copy
from hashlib import sha256
import os
import sys

from diagnose import DATASETS, E3A, METHODS, STREAM, VERSIONS, read
from protection import OUTPUT, ROOT


sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT.parent))
from mvunlearn.v8.run import THREADS

for name in THREADS:
    os.environ[name] = '1'

import numpy as np

from mvunlearn.v3.anchors import public_seed
from mvunlearn.v6.warm import warm_graph
from mvunlearn.v8.audit import components, load_context, observe_solver, original_model, probes_for_case
from mvunlearn.v8.history import fit_stream_start, membership


def state_evidence(context, name, model, state, order, position, priority, never_order):
    deleted = order[:position]
    kept = np.setdiff1d(np.arange(len(priority)), deleted)
    probes, *_ = probes_for_case(context, kept, deleted, priority, never_order, True)
    graph = copy(model.graph_)
    graph.profile_ = graph.profile_.copy()
    return {key: (sha256(array.tobytes()).hexdigest(), array.dtype.str, str(array.shape))
            for key, array in components(graph, state, context['never'], probes, membership(context, name, model))}


def replay(dataset, method, version, context, original, hashes, frozen, writer):
    n, seed = len(context['train_ids']), context['seed']
    order = np.random.default_rng(public_seed(seed, 'v5_stream_order')).permutation(n)
    priority = np.random.default_rng(public_seed(seed, 'v8_E1_train_probes')).permutation(n)
    never_order = np.random.default_rng(public_seed(seed, 'v8_E1_never_probes')).permutation(len(context['never_ids']))
    model, _ = fit_stream_start(context, method, original, version)
    with observe_solver() as solver:
        for position, index in enumerate(order[:max(hashes)], 1):
            model = model.delete([int(index)])
            row = frozen[position]
            if (str(model.hit_) != row['hit'] or model.path_ != row['path']
                    or n-len(model.graph_.deleted_) != int(row['n_retained'])):
                raise AssertionError(f'Frozen stream metadata differs at {position}')
            if position not in hashes:
                continue
            actual = state_evidence(context, method, model, solver[-1], order, position, priority, never_order)
            expected = hashes[position]
            if actual.keys() != expected.keys():
                raise AssertionError(f'Frozen component membership differs at {position}')
            passed = sum(actual[k] == expected[k] for k in expected)
            failed = ' '.join(k for k in expected if actual[k] != expected[k])
            writer.writerow(dict(dataset=dataset, method=method, implementation=version, seed=seed, position=position,
                                 components_passed=passed, components_total=len(expected), mismatched_components=failed))
            print(f'{dataset} {method} {version} position {position}: {passed}/{len(expected)}', flush=True)
            if failed:
                raise AssertionError(f'Frozen hash mismatch at {position}: {failed}')


def main():
    frozen = {(r['dataset'], r['method'], r['implementation'], int(r['position'])): r for r in read(STREAM)
              if r['seed']=='0' and r['method'] in METHODS}
    frozen_hashes = [r for r in read(E3A) if r['seed']=='0' and r['case'].startswith('stream_') and r['method'] in METHODS]
    warm_graph()
    fields = ('dataset', 'method', 'implementation', 'seed', 'position', 'components_passed', 'components_total',
              'mismatched_components')
    with (OUTPUT/'short_replay_hash_checks.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for dataset in DATASETS:
            for method in METHODS:
                prep, delete = ('PUBLIC', 'ROW-DELETE') if method == 'PUBLIC' else ('DI', 'R-DELETE')
                context = load_context(dataset, 0, prep)
                context['directory'] = str(OUTPUT / 'work' / context['identifier'])
                original = original_model(context, method, prep, delete)
                for version in VERSIONS:
                    sides = 'cold' if version == 'v7' else 'unlearned'
                    expected = {}
                    for r in frozen_hashes:
                        if r['dataset']==dataset and r['method']==method:
                            checkpoint = int(r['n_deleted'])
                            expected.setdefault(checkpoint, {})[r['component']] = (
                                r[f'hash_{sides}'], r[f'dtype_{sides}'], r[f'shape_{sides}'])
                    if sorted(expected) != [50, 100, 200]:
                        raise AssertionError('Frozen short checkpoints differ from the E3a protocol')
                    rows = {i: frozen[dataset, method, version, i] for i in range(1, max(expected)+1)}
                    replay(dataset, method, version, context, original, expected, rows, writer)
                    stream.flush()


if __name__ == '__main__':
    main()
