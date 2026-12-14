"""Repeat the 24-cell E3a case grid with v8 as the comparison implementation."""
import csv
import sys
import time

from preflight import (components, load_context, membership, np, observe_solver, original_model,
                       probes_for_case, public_seed, warm_graph)
from diagnose import E3A, read
from fix import fixed_model
from protection import OUTPUT
from mvunlearn.v8.audit import DATASETS, METHODS, compare_arrays
from mvunlearn.v8.history import cases
from mvunlearn.v8.models import StreamModel


def evaluate_cell(context, method, original, deadline):
    seed, n = context['seed'], len(context['train_ids'])
    individual, order = cases(context, method, original)
    priority = np.random.default_rng(public_seed(seed, 'v8_E1_train_probes')).permutation(n)
    never_order = np.random.default_rng(public_seed(seed, 'v8_E1_never_probes')).permutation(len(context['never_ids']))
    rows = []

    def compare(left, right, left_solver, right_solver, label, deleted):
        kept = np.setdiff1d(np.arange(n), deleted)
        probes, *_ = probes_for_case(context, kept, deleted, priority, never_order, True)
        old = components(left.graph_, left_solver, context['never'], probes, membership(context, method, left))
        new = components(right.graph_, right_solver, context['never'], probes, membership(context, method, right))
        for (key,a), (other,b) in zip(old, new, strict=True):
            if key != other:
                raise AssertionError('Different E3a component keys')
            rows.append(dict(dataset=context['dataset'], seed=seed, method=method, prep=context['prep'], case=label,
                             n_deleted=len(deleted), component=key, baseline='v8', implementation='v8_2',
                             old_path=left.path_, new_path=right.path_, **compare_arrays(b,a)))

    with observe_solver() as solver:
        for label, deleted in individual:
            left = StreamModel(original, method, context).delete(deleted)
            baseline = solver[-1]
            right = fixed_model(original, method, context).delete(deleted)
            compare(left, right, baseline, solver[-1], label, deleted)
        left, right = StreamModel(original, method, context), fixed_model(original, method, context)
        for position,index in enumerate(order[:200], 1):
            if time.time() >= deadline:
                raise TimeoutError('v8.2 deadline reached during E3a equivalence')
            left.delete([int(index)])
            baseline = solver[-1]
            right.delete([int(index)])
            if position in (50,100,200):
                compare(left, right, baseline, solver[-1], f'stream_{position}', order[:position])
    return rows


def main(deadline):
    expected = read(E3A)
    warm_graph()
    count = 0
    with (OUTPUT/'equivalence.csv').open('x', newline='', encoding='utf-8') as stream:
        out = None
        for dataset in DATASETS:
            for method,prep,delete in METHODS:
                for seed in range(2):
                    context = load_context(dataset, seed, prep)
                    context['directory'] = str(OUTPUT / 'work' / context['identifier'])
                    original = original_model(context, method, prep, delete)
                    rows = evaluate_cell(context, method, original, deadline)
                    if out is None:
                        out = csv.DictWriter(stream, fieldnames=list(rows[0]))
                        out.writeheader()
                    out.writerows(rows)
                    stream.flush()
                    archived = [r for r in expected if (r['dataset'],r['method'],r['seed'])==(dataset,method,str(seed))]
                    archived_components = [(r['case'],r['component'],r['hash_unlearned']) for r in archived]
                    observed_components = [(r['case'],r['component'],r['hash_cold']) for r in rows]
                    if (observed_components != archived_components or any(not r['equal'] or r['old_path']!=r['new_path'] for r in rows)):
                        raise AssertionError(f'E3a equivalence failed for {dataset} {method} {seed}')
                    print(f'{dataset} {method} {seed}: {len(rows)}/{len(archived)} components', flush=True)
                    count += len(rows)
    if count != len(expected):
        raise AssertionError('Equivalence grid coverage differs from E3a')
    (OUTPUT/'equivalence_passed.txt').write_text(f'24 cells\n{count}/{len(expected)} components\n', encoding='utf-8')


if __name__ == '__main__':
    main(float(sys.argv[1]))
