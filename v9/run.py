"""Orchestrator for Packages B-F, smoke tests and time estimates.

python -B -m mvunlearn.v9.run <stage> ; stages: smoke, estimate, B, C, D, E, F1, F2, report
Timed stages (C, D-timing, F1) run in this single process; untimed stages may use worker processes."""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from . import core, pkg_b, pkg_c, pkg_d, pkg_e, pkg_f
from .common import append, done, mark, marks, timed

OUT = core.OUTPUT
LOG = OUT / 'compute_log.jsonl'


def log_stage(stage, seconds, **extra):
    mark(LOG, dict(stage=stage, seconds=seconds, finished=time.strftime('%Y-%m-%d %H:%M:%S'), **extra))


# --------------------------------------------------------------------------- D runners
D_DATA_TIMING = pkg_c.C_DATA


def d_utility(workers=6, out=OUT):
    path = out / 'D_sisa_utility.csv'
    finished = done(path, ['dataset', 'seed', 'prep', 's'])
    tasks = [(d, s, p, k) for d in core.STANDARD for s in range(10) for p in ('PUBLIC', 'DI') for k in (5, 10)
             if (d, str(s), p, str(k)) not in finished]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(_d_utility, t) for t in tasks]):
            row = future.result()
            append(path, [row])
            print(f"D utility {row['dataset']} {row['seed']} {row['prep']} s={row['s']}: {row.get('acc', 'infeasible')}", flush=True)


def _d_utility(task):
    core.warm_graph()
    return pkg_d.utility_cell(task)


def _d_audit(task):
    core.warm_graph()
    return task, pkg_d.audit_cell(task)


def d_audit(workers=6, count=20, out=OUT):
    path = out / 'D_sisa_audit.csv'
    finished = {tuple(m['task']) for m in marks(out / 'progress' / 'D_audit.jsonl')}
    tasks = [(d, 0, p, k, count) for d in core.STANDARD for p in ('PUBLIC', 'DI') for k in (5, 10)
             if (d, 0, p, k, count) not in finished]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(_d_audit, t) for t in tasks]):
            task, rows = future.result()
            append(path, rows)
            mark(out / 'progress' / 'D_audit.jsonl', dict(task=list(task), rows=len(rows),
                                                          mismatches=sum(1 for r in rows if r.get('equal') is False)))
            print(f'D audit {task}: {sum(1 for r in rows if r.get("equal") is False)} mismatches in {len(rows)}', flush=True)


def d_timing(datasets=D_DATA_TIMING, seeds=range(5), out=OUT):
    path = out / 'D_sisa_timing.csv'
    finished = done(path, ['dataset', 'seed', 'prep', 's'])
    for dataset in datasets:
        for seed in seeds:
            for prep in ('PUBLIC', 'DI'):
                for s in (5, 10):
                    if (dataset, str(seed), prep, str(s)) in finished:
                        continue
                    started = time.perf_counter()
                    rows = pkg_d.timing_cell(dataset, seed, prep, s)
                    append(path, rows)
                    print(f'D timing {dataset} {seed} {prep} s={s}: {time.perf_counter() - started:.1f}s', flush=True)


# --------------------------------------------------------------------------- E runner
def e_run(workers=4, out=OUT):
    path = out / 'E_privacy_seeds.csv'
    finished = {(d, int(s)) for d, s in done(path, ['dataset', 'seed'])}
    tasks = [(d, s) for d in pkg_e.E_DATA for s in range(10) if (d, s) not in finished]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(pkg_e.job, t): t for t in tasks}
        for future in as_completed(futures):
            rows = future.result()
            append(path, rows)
            print(f'E {futures[future]}: done', flush=True)
    pkg_e.summarise()


# --------------------------------------------------------------------------- smoke
def smoke():
    out = OUT / 'smoke'
    out.mkdir(parents=True, exist_ok=True)
    core.warm_graph()
    report = {}
    t = time.perf_counter()
    rows = [pkg_b.cell(('Handwritten', 0, m, r)) for m, r in (('RESERVOIR+SELF', 5), ('RESERVOIR+SELF', 10), ('KEYED-RANDOM+DI', 0), ('RESERVOIR+DI', 5))]
    pd.DataFrame(rows).to_csv(out / 'B_utility_seeds.csv', index=False)
    report['B'] = dict(seconds=time.perf_counter() - t, acc={f"{r['method']} r={r['r_multiple']}": r['acc'] for r in rows})
    t = time.perf_counter()
    pkg_c.run_timing(datasets=('Handwritten',), seeds=(0,), out=out)
    pkg_c.run_insertions(datasets=('Handwritten',), seeds=(0,), out=out)
    report['C'] = dict(seconds=time.perf_counter() - t)
    t = time.perf_counter()
    rows = [pkg_d.utility_cell(('Handwritten', 0, p, s)) for p in ('PUBLIC', 'DI') for s in (5, 10)]
    pd.DataFrame(rows).to_csv(out / 'D_sisa_utility.csv', index=False)
    audit = pkg_d.audit_cell(('Handwritten', 0, 'PUBLIC', 5, 3))
    pd.DataFrame(audit).to_csv(out / 'D_sisa_audit.csv', index=False)
    timing = pkg_d.timing_cell('Handwritten', 0, 'PUBLIC', 5)
    pd.DataFrame(timing).to_csv(out / 'D_sisa_timing.csv', index=False)
    report['D'] = dict(seconds=time.perf_counter() - t, audit_mismatches=sum(1 for r in audit if r.get('equal') is False),
                       acc={f"{r['prep']} s={r['s']}": r.get('acc') for r in rows})
    t = time.perf_counter()
    e_rows = pkg_e.job(('Handwritten', 0))
    pd.DataFrame(e_rows).to_csv(out / 'E_privacy_seeds.csv', index=False)
    report['E'] = dict(seconds=time.perf_counter() - t, auc={f"{r['rate']} {r['method']}": r['auc'] for r in e_rows})
    t = time.perf_counter()
    saved = pkg_f.CHECKPOINTS
    pkg_f.CHECKPOINTS = (1, 10)
    f1 = pkg_f.f1_cell('MNIST-10k', 0, 'int64') + pkg_f.f1_cell('MNIST-10k', 0, 'float64')
    pkg_f.CHECKPOINTS = saved
    pd.DataFrame(f1).to_csv(out / 'F1_float_ablation.csv', index=False)
    report['F1'] = dict(seconds=time.perf_counter() - t)
    (out / 'smoke_report.json').write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage')
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    started = time.perf_counter()
    core.warm_graph()
    if args.stage == 'smoke':
        smoke()
    elif args.stage == 'B':
        pkg_b.run(args.workers)
        pkg_b.summarize()
    elif args.stage == 'C':
        pkg_c.run_timing()
        pkg_c.run_scaling()
        pkg_c.run_insertions()
    elif args.stage == 'D':
        d_utility(args.workers)
        d_audit(args.workers)
        d_timing()
    elif args.stage == 'E':
        e_run(args.workers)
    elif args.stage == 'F1':
        pkg_f.run_f1()
    else:
        raise SystemExit(f'unknown stage {args.stage}')
    log_stage(args.stage, time.perf_counter() - started)
