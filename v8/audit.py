"""E1 compares unchanged v7 updates against independent cold constructions."""
from contextlib import contextmanager
import gzip
import hashlib
import json
import os
import pickle
import shutil
import sys
import time

import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_info

from ..eval.metrics import quality
from ..v3.anchors import public_seed
from ..v5 import graph as spectral
from ..v6.factory import Spec, build
from ..v6.graph import GraphModel
from ..v6.warm import warm_graph
from ..v7.common import CACHE, load_model
from ..v7.private import rng
from ..v7.references import Reference, frozen_graph
from .protection import OUTPUT, ROOT, SNAPSHOT


DATASETS = ('Handwritten', 'MNIST-10k', 'Reuters', 'NUS-WIDE-OBJ')
METHODS = (('PUBLIC', 'PUBLIC', 'ROW-DELETE'), ('RANDOM', 'DI', 'R-DELETE'),
           ('RESERVOIR', 'DI', None))
E1 = OUTPUT / 'E1'


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def cpu_model():
    if os.name == 'nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            return winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
    return os.environ.get('PROCESSOR_IDENTIFIER')


def load_context(dataset, seed, prep):
    identifier = f'{dataset}_{prep}_50_{seed}'
    for version in ('v6', 'v6_1'):
        path = ROOT / 'results' / version / 'jobs' / identifier / 'context.pkl'
        if path.is_file():
            with path.open('rb') as stream:
                compressed = stream.read(2) == b'\x1f\x8b'
            with (gzip.open(path, 'rb') if compressed else path.open('rb')) as stream:
                context = pickle.load(stream)
            return dict(context, context_source=path.relative_to(ROOT).as_posix(),
                        directory=str(OUTPUT / 'work' / identifier))
    raise FileNotFoundError(f'No frozen context for {identifier}')


def original_model(context, name, prep, method):
    if name == 'RESERVOIR':
        path = CACHE / 'jobs' / context['identifier'] / 'RESERVOIR_5r_20c.pkl'
        return load_model(path, context['train'])
    return Reference(context, method, prep)


def compare_arrays(left, right):
    left, right = np.asarray(left), np.asarray(right)
    left_hash = hashlib.sha256(left.tobytes()).hexdigest()
    right_hash = hashlib.sha256(right.tobytes()).hexdigest()
    compatible = left.dtype == right.dtype and left.shape == right.shape
    values_equal = compatible and np.array_equal(left, right)
    if not compatible:
        difference = None
    elif values_equal or not left.size:
        difference = 0
    elif left.dtype.kind in 'iu':
        # Python integers prevent signed subtraction overflow and float rounding.
        mask = left != right
        difference = max(abs(int(a) - int(b)) for a, b in zip(left[mask], right[mask]))
    else:
        difference = float(np.max(np.abs(left - right)))
    return dict(equal=bool(values_equal and left_hash == right_hash), values_equal=bool(values_equal),
                max_abs_diff=difference, hash_unlearned=left_hash, hash_cold=right_hash,
                dtype_unlearned=left.dtype.str, dtype_cold=right.dtype.str,
                shape_unlearned=str(left.shape), shape_cold=str(right.shape))


def limbs(matrix):
    """Unpack the v6 graph's exact two's-complement int64 statistic."""
    if matrix.dtype != np.int64:
        raise TypeError('Expected int64 storage for integer statistic')
    return matrix >> 32, matrix & np.int64(0xffffffff)


@contextmanager
def observe_solver():
    """Observe actual v7 eigenvalues and raw vectors without changing Ψ."""
    original = spectral.eigh
    last = []

    def capture(*args, **kwargs):
        values, vectors = original(*args, **kwargs)
        last[:] = [(values.copy(), vectors.copy())]
        return values, vectors

    spectral.eigh = capture
    try:
        yield last
    finally:
        spectral.eigh = original


def fresh_graph(graph, anchors, retained, anchor_ids=None):
    return GraphModel(graph.n_clusters, graph.seed, anchors, permutations=graph.permutations_,
                      dynamic_alignment=graph.dynamic_alignment, anchor_ids=anchor_ids,
                      k=graph.k).fit(retained)


def cold_model(name, context, original, changed, kept, deleted):
    graph = changed.graph_
    if name == 'RESERVOIR':
        cold = changed.cold()
        return cold.graph_, context['train_ids'][cold.reservoir_]
    if name == 'RANDOM':
        slots = graph.anchor_ids_
        if len(np.unique(slots)) != len(slots) or np.intersect1d(slots, deleted).size:
            raise AssertionError('Post-replacement injection has duplicate or deleted records')
        anchors = [view[slots] for view in context['train']]
        injection = context['train_ids'][slots]
    else:
        anchors = original.graph_.anchors_
        injection = None
    return fresh_graph(graph, anchors, [view[kept] for view in context['train']], graph.anchor_ids_), injection


def components(graph, spectrum, never, probes, membership):
    for view, (anchors, permutation) in enumerate(zip(graph.anchors_, graph.permutations_)):
        yield f'anchor_coordinates_v{view}', anchors
        yield f'permutation_v{view}', permutation
    if membership is not None:
        yield 'anchor_record_ids' if graph.anchor_ids_ is not None else 'reservoir_membership', membership
    for i, row in enumerate(graph.cross_):
        for j, matrix in enumerate(row):
            hi, lo = limbs(matrix)
            yield f'T_high_v{i}_v{j}', hi
            yield f'T_low_v{i}_v{j}', lo
    yield 'fusion_weights', graph.weights_
    yield 'S0', graph.s0_
    yield 'degree', graph.degree_
    yield 'eigenvalues', spectrum[0]
    yield 'eigenvectors_raw', spectrum[1]
    yield 'top_c_embedding', graph.embedding_
    yield 'spectral_kmeans_centres', graph.spectral_centres_
    yield 'spectral_anchor_labels', graph.anchor_labels_
    yield 'retained_train_labels', graph.label()
    yield 'never_labels', graph.predict_membership(never).argmax(axis=1)
    features = graph.full_features(probes)
    # v6.attack_scores.evaluate selects column zero for the anchor-only score.
    yield 'lira_anchor_features', features[:, :1]
    yield 'lira_full_features', features
    yield 'released_constants', np.asarray([graph.n_clusters, graph.n_anchors, graph.seed, graph.k], dtype=np.int64)


def probes_for_case(context, kept, deleted, priority, never_order, short_deleted):
    present = np.zeros(len(priority), dtype=bool)
    present[deleted] = True
    if len(deleted) >= 200:
        positive = priority[present[priority]][:200]
    elif short_deleted:
        if len(np.unique(deleted)) != len(deleted):
            raise ValueError('The deleted probe cohort must contain unique records')
        positive = deleted[np.argsort(context['train_ids'][deleted], kind='stable')]
    else:
        positive = np.array([], dtype=int)
    retained = priority[~present[priority]][:200]
    never = never_order[:200]
    if len(retained) != 200 or len(never) != 200 or np.intersect1d(positive, kept).size:
        raise AssertionError('Probe membership or control count is invalid')
    probes = [np.concatenate((train[positive], train[retained], held[never]))
              for train, held in zip(context['train'], context['never'])]
    return probes, len(positive), len(retained), len(never)


def test_case(context, name, original, changed, case, requests, observed, solver, priority, never_order, short_deleted):
    deleted = np.sort(np.asarray(requests, dtype=int))
    kept = np.setdiff1d(np.arange(len(priority)), deleted, assume_unique=True)
    if set(deleted) != changed.graph_.deleted_:
        raise AssertionError('Updated graph deletion history differs from request history')
    if name == 'RESERVOIR':
        membership = context['train_ids'][changed.reservoir_]
    elif name == 'RANDOM':
        membership = context['train_ids'][changed.graph_.anchor_ids_]
    else:
        membership = None
    cold, cold_membership = cold_model(name, context, original, changed, kept, deleted)
    cold_spectrum = solver[-1]
    arrays, n_positive, n_retained, n_never = probes_for_case(context, kept, deleted, priority, never_order, short_deleted)
    left = components(changed.graph_, observed, context['never'], arrays, membership)
    right = components(cold, cold_spectrum, context['never'], arrays, cold_membership)
    rows = []
    for (key, a), (other, b) in zip(left, right, strict=True):
        if key != other:
            raise AssertionError(f'Component maps differ: {key}, {other}')
        compared = compare_arrays(a, b)
        ambiguity = ''
        if not compared['equal'] and key in ('eigenvectors_raw', 'top_c_embedding', 'spectral_kmeans_centres'):
            if a.shape == b.shape and all(np.array_equal(x, y) or np.array_equal(x, -y) for x, y in zip(a.T, b.T)):
                ambiguity = 'column sign or signed zero; reported without changing either path'
        rows.append(dict(dataset=context['dataset'], method=name, prep=context['prep'], seed=context['seed'],
                         case=case, checkpoint=len(deleted) if case == 'stream' else '', component=key,
                         n_deleted=len(deleted), n_deleted_probes=n_positive, n_retained_probes=n_retained,
                         n_never_probes=n_never, probe_policy='full' if n_positive == 200 else 'all_available' if n_positive else 'deleted_cohort_pending',
                         path=changed.path_, ambiguity=ambiguity, **compared))
    return rows


def run_cell(dataset, seed, name, prep, method, short_deleted, only_short=False):
    context = load_context(dataset, seed, prep)
    original = original_model(context, name, prep, method)
    n = len(context['train_ids'])
    single = np.random.default_rng(public_seed(seed, 'v6_main_singles')).choice(n, 50, replace=False)
    batch = np.random.default_rng(public_seed(seed, 'deletion')).permutation(n)
    stream = np.random.default_rng(public_seed(seed, 'v5_stream_order')).permutation(n)[:200]
    priority = np.random.default_rng(public_seed(seed, 'v8_E1_train_probes')).permutation(n)
    never_order = np.random.default_rng(public_seed(seed, 'v8_E1_never_probes')).permutation(len(context['never_ids']))

    if name == 'PUBLIC':
        cases = [('single_1', single[:1]), ('single_2', single[1:2])]
    else:
        members = original.reservoir_set_ if name == 'RESERVOIR' else original.graph_.anchor_slots_
        cases = []
        for label, hit in (('single_hit', True), ('single_miss', False)):
            chosen = next((i for i in batch if (int(i) in members) == hit), None)
            if chosen is not None:
                cases.append((label, [int(chosen)]))
    cases.extend((label, batch[:max(1, round(n * rate))]) for label, rate in [('batch_1pct', .01), ('batch_5pct', .05)])

    rows = []
    with observe_solver() as solver:
        for case, requests in cases:
            if only_short and len(requests) >= 200:
                continue
            changed = original.delete(requests)
            rows.extend(test_case(context, name, original, changed, case, requests, solver[-1], solver,
                                  priority, never_order, short_deleted))
        changed = original
        checkpoints = (50, 100) if only_short else (50, 100, 200)
        for position, request in enumerate(stream[:max(checkpoints)], 1):
            changed = changed.delete([int(request)])
            if position in checkpoints:
                rows.extend(test_case(context, name, original, changed, 'stream', stream[:position], solver[-1], solver,
                                      priority, never_order, short_deleted))
    return rows


def sanity():
    context = load_context('MNIST-10k', 0, 'PUBLIC')
    source = ROOT / 'results/v7/ginart_baselines.csv'
    records = pd.read_csv(source, float_precision='round_trip')
    rows = []
    for strategy, v7_method in [('NONPRIVATE', 'NONPRIVATE-MATCHED'), ('PUBLIC', 'PUBLIC')]:
        if strategy == 'NONPRIVATE':
            graph = build(context, context['train'], Spec(strategy, 'PUBLIC', 20), 'target')
        else:
            frozen, _ = frozen_graph(context, 'PUBLIC', 'PUBLIC')
            graph = fresh_graph(frozen, frozen.anchors_, context['train'])
        measured = quality(graph.label(), context['truth'])['acc']
        expected = records.loc[records.dataset.eq('MNIST-10k') & records.seed.eq(0) & records.method.eq(v7_method), 'acc'].item()
        rows.append(dict(dataset='MNIST-10k', seed=0, strategy=strategy, prep='PUBLIC', acc_v7=expected,
                         acc_reproduced=measured, exact=bool(measured == expected), source=source.relative_to(ROOT).as_posix()))
    result = pd.DataFrame(rows)
    result.to_csv(E1 / 'sanity.csv', index=False)
    print(result.to_string(index=False), flush=True)
    if not result.exact.all():
        raise AssertionError('MNIST seed 0 sanity failed')


def key_counts(destination=E1 / 'key_diagnostics.json', *, include_v8=False):
    new_paths = sorted((OUTPUT / 'private').glob('*.npy')) if include_v8 else []
    if include_v8 and not new_paths:
        write_json(destination, json.loads((E1 / 'key_diagnostics.json').read_text(encoding='utf-8')))
        return
    banks = [np.load(path, mmap_mode='r', allow_pickle=False)
             for path in sorted((CACHE / 'private').glob('*.npy'))]
    added = [np.load(path, mmap_mode='r', allow_pickle=False) for path in new_paths]
    if not banks or any(bank.dtype != np.float64 for bank in banks + added):
        raise AssertionError('Missing key files or unexpected private key dtype')
    # Replay transient distribution-test draws by their exact v7 stream names.
    # The original v7 targets/couplings are reused, so E1 makes no new key draws.
    arms = [rng('distributional', arm).random((200_000, width))
            for arm, width in [('fit_then_delete', 12), ('fresh_remaining', 11)]]
    all_keys = np.concatenate([*banks, *added, *(arm.ravel() for arm in arms)])
    _, repeats = np.unique(all_keys, return_counts=True)
    write_json(destination, dict(dtype='float64', storage_bits=64, uniform_resolution_bits=53,
        tie_break='descending key, then ascending global record ID; selected IDs are sorted ascending before k-means',
        n_v7_persisted_banks=len(banks), n_v7_persisted_keys=sum(len(bank) for bank in banks),
        n_v7_transient_distribution_keys=sum(arm.size for arm in arms), n_v8_new_keys=sum(len(bank) for bank in added),
        ties_within_banks=sum(len(bank) - np.unique(bank).size for bank in banks + added),
        ties_within_distribution_trials=sum(arm.size - sum(len(np.unique(trial)) for trial in arm) for arm in arms),
        global_duplicate_values=int((repeats - 1).sum()), global_exact_tie_pairs=int(((repeats * (repeats - 1)) // 2).sum()),
        explicit_eigensolver_start_vector=False, solver='scipy.linalg.eigh, standard subset driver evr (LAPACK DSYEVR); no v0 argument',
        scope='Persisted priority banks including DC bucket banks, plus transient v7 reservoir experiment draws. Ginart exponential race draws are not reservoir keys.'))


def run(threads, *, sanity_only=False, short_deleted=False):
    if not SNAPSHOT.is_file():
        raise FileNotFoundError('Run the protected snapshot before experiments')
    E1.mkdir(exist_ok=True)
    start = time.perf_counter()
    import scipy
    write_json(OUTPUT / 'environment.json', dict(cpu=cpu_model(), ram_bytes=psutil.virtual_memory().total,
        python=sys.executable, numpy=np.__version__, scipy=scipy.__version__, processes=1,
        thread_environment={key: os.environ[key] for key in threads}, detected_threadpools=threadpool_info()))
    sanity()
    if sanity_only:
        return
    warm_graph()
    key_counts()
    base_status = E1 / 'status.json'
    base_audit = None
    previous_seconds = 0.
    if short_deleted and base_status.is_file():
        status = json.loads(base_status.read_text(encoding='utf-8'))
        if status['status'] == 'stop':
            raise RuntimeError('An E1 mismatch requires review before any continuation')
        if status['status'] == 'pending_probe_policy':
            archive = E1 / 'pre_policy_confirmation'
            archive.mkdir(exist_ok=True)
            for name in ('audit_cases.csv', 'audit_summary.csv', 'audit_mismatches.csv', 'status.json'):
                if not (archive / name).exists():
                    shutil.copyfile(E1 / name, archive / name)
            base_audit = pd.read_csv(archive / 'audit_cases.csv', keep_default_na=False)
            previous_seconds = status['seconds']
    checkpoints = E1 / ('checkpoints_all_available' if short_deleted else 'checkpoints_pending_short_cohorts')
    checkpoints.mkdir(exist_ok=True)
    rows = []
    for dataset in DATASETS:
        for name, prep, method in METHODS:
            for seed in range(5):
                destination = checkpoints / f'{dataset}_{name}_{seed}.csv'
                if destination.is_file():
                    cell = pd.read_csv(destination, keep_default_na=False).to_dict('records')
                else:
                    cell = run_cell(dataset, seed, name, prep, method, short_deleted, only_short=base_audit is not None)
                    pd.DataFrame(cell).to_csv(destination, index=False)
                rows.extend(cell)
                print(f'E1 {dataset} {name} seed {seed}: {sum(not r["equal"] for r in cell)} mismatches in {len(cell)} component comparisons', flush=True)
    frame = pd.DataFrame(rows)
    if base_audit is not None:
        skipped = base_audit.loc[base_audit.probe_policy.ne('deleted_cohort_pending')]
        frame = pd.concat([frame, skipped], ignore_index=True)
        keys = ['dataset','method','prep','seed','case','checkpoint','component']
        if len(frame) != len(base_audit) or frame.duplicated(keys).any():
            raise AssertionError('Resumed E1 audit does not cover the original component grid exactly once')
    frame.to_csv(E1 / 'audit_cases.csv', index=False)
    summarize(frame)
    mismatches = frame.loc[~frame.equal]
    mismatches.to_csv(E1 / 'audit_mismatches.csv', index=False)
    pending_cases = frame.loc[frame.component.eq('lira_full_features') & frame.probe_policy.eq('deleted_cohort_pending')]
    status = 'stop' if not mismatches.empty else 'pending_probe_policy' if len(pending_cases) else 'pass'
    resumed_seconds = time.perf_counter() - start
    write_json(E1 / 'status.json', dict(status=status, seconds=previous_seconds + resumed_seconds,
        component_comparisons=len(frame), mismatches=len(mismatches), pending_short_cohorts=len(pending_cases),
        short_deleted_probes=short_deleted, initial_seconds=previous_seconds, resumed_seconds=resumed_seconds))
    update_readme(frame, status)
    if status == 'stop':
        raise AssertionError('E1 recorded a mismatch. See audit_mismatches.csv before continuing.')


def update_readme(frame, status):
    keys = json.loads((E1 / 'key_diagnostics.json').read_text(encoding='utf-8'))
    probes = frame[frame.component.eq('lira_full_features')]
    short = probes.n_deleted.lt(200)
    vectors = frame[frame.component.eq('eigenvectors_raw')]
    text = f'''# E1 released-state audit

E1 status is **{status}**. The audit contains {len(probes):,} cases and {len(frame):,} component comparisons. Of these, {int(frame.equal.sum()):,} component comparisons matched bitwise. Both `audit_cases.csv` and the per-case `audit_summary.csv` record each case's actual deleted-probe count. `audit_component_summary.csv` groups results by method, component and deleted-probe count for the final tables.

The {int(short.sum())} short cases include each actual deleted record exactly once, sorted by ascending global record ID. There is no duplication, padding, resampling or substitution. The 200 retained and 200 NEVER probes use the same fixed priority orders as before. E1 is an exact bitwise equality check. Probe count changes the coverage of that check. It has no effect on statistical validity because E1 makes no statistical inference.

The private priority keys are `float64` with 64 storage bits and 53 bits of uniform resolution. Ordering uses decreasing key and then increasing global record ID. Selected reservoir members are sorted by ascending record ID before cold fitting. The scan of {keys['n_v7_persisted_keys'] + keys['n_v7_transient_distribution_keys']:,} archived and reconstructed v7 priority draws found **{keys['global_exact_tie_pairs']} exact tie pairs**. E1 reused those keys and made no new key draws.

The v7 solver uses `scipy.linalg.eigh` with the LAPACK `DSYEVR` subset driver. The call does not supply a deterministic start vector. The actual eigensolver outputs were captured without changing the computation. Raw eigenvectors matched bitwise in {int(vectors.equal.sum())} of {len(vectors)} cases. No canonical form was applied.
'''
    (E1 / 'README.md').write_text(text, encoding='utf-8')


def summarize(frame):
    case_keys = ['dataset', 'method', 'prep', 'seed', 'case', 'checkpoint', 'n_deleted',
                 'n_deleted_probes', 'n_retained_probes', 'n_never_probes', 'probe_policy']
    by_case = frame.groupby(case_keys, sort=False, dropna=False).equal.agg(passed='sum', total='size').reset_index()
    by_case.to_csv(E1 / 'audit_summary.csv', index=False)
    by_component = frame.groupby(['method', 'component', 'n_deleted_probes'], sort=False).equal.agg(passed='sum', total='size').reset_index()
    by_component.to_csv(E1 / 'audit_component_summary.csv', index=False)
