"""One-command pilot. Run from project root: python experiments/run_pilot.py."""
import os
# Set before importing NumPy; explicit fixed CPU settings for reproducible timings.
for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
from copy import copy
from datetime import datetime, timezone
import importlib
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

REQUIRED = ['numpy', 'scipy', 'sklearn', 'pandas', 'matplotlib', 'h5py', 'pytest']
for _module in REQUIRED:
    try:
        importlib.import_module(_module)
    except ImportError as exc:
        raise SystemExit(f'Missing required library: {_module}. Nothing installed; stopping.') from exc
import numpy as np
import pandas as pd
from scipy.io import savemat
from mvunlearn.data.fetch_data import ROOT, fetch, sha256
from mvunlearn.data.loaders import available, load_dataset, Preprocessor
from mvunlearn.models.mvfcm import MVFCM
from mvunlearn.models.mvanchor import MVAnchor
from mvunlearn.unlearn.fuzzy import unlearn_fuzzy
from mvunlearn.unlearn.anchor import unlearn_anchor
from mvunlearn.eval.metrics import quality, fidelity
from mvunlearn.eval.mia import membership_attack
from mvunlearn.experiments.reporting import summaries, plots, write_report

def deletion_settings(model, rates, seed, n_views):
    n = len(model.labels_)
    gap = np.diff(np.sort(model.u_, axis=1)[:, -2:], axis=1).ravel()
    ambiguous = np.argsort(gap, kind='stable')
    random_order = np.random.default_rng(seed + 10000).permutation(n)
    for rate in rates:
        count = max(1, int(round(n * rate)))
        for setting, order in [('sample_random', random_order), ('sample_adversarial', ambiguous)]:
            yield setting, rate, -1, np.sort(order[:count])
    for view in range(n_views):
        yield 'view', 0., view, np.array([], dtype=int)

def evaluate(model, reference, truth, original, setting, deleted, train, never, drop_view, seed, fuzzy):
    keep = np.ones(len(train[0]), bool)
    keep[deleted] = False
    aligned = model
    if fuzzy and drop_view >= 0 and len(model.centres_) > len(reference.centres_):
        aligned = copy(model)
        aligned.centres_ = [c for v, c in enumerate(model.centres_) if v != drop_view]
    metrics = {**quality(model.labels_, truth[keep]), **fidelity(aligned, reference, fuzzy)}
    metrics.update(n_iter=getattr(model, 'n_iter_', np.nan),
                   effective_clusters=len(np.unique(model.labels_)), max_membership=float(model.u_.max(1).mean()))
    if setting.startswith('sample'):
        metrics.update(membership_attack(model, [x[deleted] for x in train], never, seed + 20000))
    else:
        metrics.update(mia_auc=np.nan, mia_train_pairs=0, mia_test_pairs=0)
    return metrics

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', default=None)
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(5)))
    parser.add_argument('--rates', nargs='+', type=float, default=[.01, .05, .1])
    parser.add_argument('--models', nargs='+', choices=['MVFCM', 'MVAG'], default=['MVFCM', 'MVAG'])
    parser.add_argument('--output', type=Path, default=ROOT / 'results')
    parser.add_argument('--resume', action='store_true', help='Reuse complete settings from the same recorded configuration')
    parser.add_argument('--stage-b', action='store_true', help='Run optional MATLAB sanity check after Stage A and tests pass')
    args = parser.parse_args(argv)
    if any(not 0 < rate < 1 for rate in args.rates):
        parser.error('Rates must be strictly between zero and one')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / 'splits').mkdir(exist_ok=True)
    start = time.perf_counter()
    checksums = fetch()
    datasets = available()
    datasets = args.datasets or datasets
    if 'Scene15' in datasets:
        checksums['Scene15.mat'] = sha256(ROOT / 'data/raw/Scene15.mat')
    config = dict(datasets=datasets, seeds=args.seeds, rates=args.rates, models=args.models)
    config_path = output / 'configuration.json'
    import json
    if config_path.exists():
        if not args.resume:
            parser.error(f'{output} already has a run; use --resume or a new --output to preserve it')
        if json.loads(config_path.read_text()) != config:
            parser.error('Resume configuration differs from the existing run')
    config_path.write_text(json.dumps(config, indent=2), encoding='utf-8')
    csv_path = output / 'pilot_results.csv'
    rows = pd.read_csv(csv_path).to_dict('records') if args.resume and csv_path.exists() else []
    manifest = dict(status='running', command=subprocess.list2cmdline([sys.executable, *sys.argv]),
                    python=sys.executable, versions={name: importlib.import_module(name).__version__ for name in REQUIRED},
                    threads=1, seeds=args.seeds, started_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=0,
                    datasets=datasets, checksums=checksums, skipped=[])
    if not (ROOT / 'data/raw/Scene15.mat').exists():
        manifest['skipped'].append('Scene15.mat not supplied.')
    if not args.stage_b:
        manifest['skipped'].append('Stage B optional; not requested for this command.')
    print('Running staged test suite before experiments.', flush=True)
    subprocess.run([sys.executable, '-m', 'pytest', '-q'], cwd=ROOT, check=True)
    for dataset in datasets:
        raw, labels = load_dataset(dataset)
        c = len(np.unique(labels))
        for seed in args.seeds:
            order = np.random.default_rng(seed).permutation(len(labels))
            train_ids, never_ids = order[:int(.8 * len(labels))], order[int(.8 * len(labels)):]
            prep = Preprocessor(text=dataset == 'BBCSport').fit([x[train_ids] for x in raw])
            train = prep.transform([x[train_ids] for x in raw])
            never = prep.transform([x[never_ids] for x in raw])
            savemat(output / 'splits' / f'{dataset}_{seed}.mat', {'train_indices': train_ids + 1, 'never_indices': never_ids + 1})
            for model_name in args.models:
                fuzzy = model_name == 'MVFCM'
                now = time.perf_counter()
                original = (MVFCM(c, seed) if fuzzy else MVAnchor(c, seed)).fit(train)
                original_seconds = time.perf_counter() - now
                base = dict(dataset=dataset, model=model_name, seed=seed, n_train=len(train_ids), n_never=len(never_ids))
                if not any(r['dataset'] == dataset and r['model'] == model_name and r['seed'] == seed and r['setting'] == 'baseline' for r in rows):
                    rows.append(dict(**base, setting='baseline', rate=0., drop_view=-1, n_deleted=0, method='ORIGINAL', budget=0,
                                     seconds=original_seconds, speedup=1., **evaluate(original, original, labels[train_ids], original,
                                     'baseline', np.array([], int), train, never, -1, seed, fuzzy)))
                print(f'{dataset} seed={seed} {model_name}: original {original_seconds:.3f}s', flush=True)
                for setting, rate, drop_view, deleted in deletion_settings(original, args.rates, seed, len(train)):
                    existing = [r for r in rows if r['dataset'] == dataset and r['model'] == model_name and r['seed'] == seed
                                and r['setting'] == setting and r['rate'] == rate and r['drop_view'] == drop_view]
                    if len(existing) == (6 if fuzzy else 4):
                        continue
                    if existing:
                        raise RuntimeError('Partial setting in CSV: use a new output directory to preserve all records')
                    methods = [('RETRAIN', 0), ('NO-UNLEARN', 0), ('WARM-START', 0)]
                    methods += [('STAT-DOWNDATE', t) for t in (1, 3, 5)] if fuzzy else [('GRAPH-DOWNDATE', 0)]
                    setting_rows = []
                    reference = None
                    for method, budget in methods:
                        now = time.perf_counter()
                        kwargs = dict(deleted=deleted, drop_view=None if drop_view < 0 else drop_view, method=method)
                        updated = unlearn_fuzzy(original, train, budget=budget or 3, **kwargs) if fuzzy else unlearn_anchor(original, train, **kwargs)
                        seconds = time.perf_counter() - now
                        if method == 'RETRAIN':
                            reference, retrain_seconds = updated, seconds
                        metrics = evaluate(updated, reference, labels[train_ids], original, setting, deleted, train, never, drop_view, seed, fuzzy)
                        setting_rows.append(dict(**base, setting=setting, rate=rate, drop_view=drop_view, n_deleted=len(deleted),
                                                 method=method, budget=budget, seconds=seconds, speedup=retrain_seconds / max(seconds, 1e-12), **metrics))
                    rows.extend(setting_rows)
                    pd.DataFrame(rows).to_csv(csv_path, index=False)
                frame = pd.DataFrame(rows)
                compact = summaries(frame, output)
                manifest['wall_seconds'] = time.perf_counter() - start
                write_report(frame, output, manifest, compact)
                print(f'  completed all settings; {len(rows)} total rows', flush=True)
    frame = pd.DataFrame(rows)
    compact = summaries(frame, output)
    plots(frame, output)
    if (len(args.seeds) == 5 and set(args.rates) == {.01, .05, .1}
            and set(args.models) == {'MVFCM', 'MVAG'}
            and {'Handwritten', 'BBCSport', 'Caltech101-7', 'OutdoorScene'} <= set(datasets)):
        from mvunlearn.experiments.validate_results import validate_results
        validate_results(output)
        manifest['validation'] = f'pytest suite passed; complete {len(frame)}-row experiment grid and cross-row invariants passed'
    manifest['status'] = 'Stage A complete; all tests passed'
    manifest['wall_seconds'] = time.perf_counter() - start
    manifest['stage_a_wall_seconds'] = manifest['wall_seconds']
    write_report(frame, output, manifest, compact)
    if args.stage_b:
        from mvunlearn.experiments.stage_b import run_stage_b
        run_stage_b(output)
        manifest = json.loads((output / 'run_manifest.json').read_text(encoding='utf-8'))
        manifest['wall_seconds'] = time.perf_counter() - start
        write_report(frame, output, manifest, compact)
    print('\nMean results pooled across datasets and deletion settings:', flush=True)
    print(compact.to_string(index=False, float_format=lambda value: f'{value:.4f}'), flush=True)
    return frame

if __name__ == '__main__':
    main()
