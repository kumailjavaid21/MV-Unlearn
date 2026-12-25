"""Run Package A. Untimed: cells run in parallel worker processes; rows are appended per finished cell."""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from . import core, pkg_a
from .common import append, mark, marks

OUT = core.OUTPUT
PROGRESS = OUT / 'progress'


def worker(task):
    kind, args = task
    core.warm_graph()
    started = time.perf_counter()
    if kind == 'A1':
        rows, info = pkg_a.a1_cell(*args), {}
    elif kind == 'A2':
        rows, info = pkg_a.a2_cell(*args)
    elif kind == 'A3':
        rows, info = pkg_a.a3_cell(*args), {}
    elif kind == 'A4':
        rows, info = pkg_a.a4_cell(*args), {}
    else:
        raise ValueError(kind)
    return kind, args, rows, info, time.perf_counter() - started


TABLES = {'A1': 'A1_coverage.csv', 'A2': 'A2_adaptive.csv', 'A3': 'A3_mixed.csv', 'A4': 'A4_history.csv'}


def tasks(datasets=None, seeds=None, only=None):
    out = []
    if not only or 'A1' in only:
        out += [('A1', cell) for cell in pkg_a.a1_cells(datasets)]
    data2 = [d for d in pkg_a.A2_DATA if not datasets or d in datasets]
    for dataset in data2:
        for seed in (seeds or range(3)):
            for method in pkg_a.A2_METHODS:
                if not only or 'A2' in only:
                    out += [('A2', (dataset, method, seed, s)) for s in pkg_a.STRATEGIES]
            for method in (*pkg_a.A2_METHODS, 'PUBLIC'):
                if not only or 'A3' in only:
                    out.append(('A3', (dataset, method, seed)))
        if not only or 'A4' in only:
            out += [('A4', (dataset, method)) for method in ('KEYED-RANDOM+DI', 'RESERVOIR+SELF', 'PUBLIC', 'RANDOM+DI')]
    if seeds is not None:
        out = [t for t in out if t[0] not in ('A1',) or t[1][2] in seeds]
    return out


def run(workers=6, datasets=None, seeds=None, only=None, out=OUT, progress=PROGRESS):
    finished = {(m['kind'], tuple(m['args'])) for m in marks(progress / 'A.jsonl')}
    todo = [t for t in tasks(datasets, seeds, only) if (t[0], tuple(t[1])) not in finished]
    heavy = [t for t in todo if core.YTF in t[1]]
    light = [t for t in todo if core.YTF not in t[1]]
    mismatches = 0

    def record(result):
        nonlocal mismatches
        kind, args, rows, info, seconds = result
        append(out / TABLES[kind], rows)
        bad = sum(1 for r in rows if 'equal' in r and not r['equal'])
        mismatches += bad
        mark(progress / 'A.jsonl', dict(kind=kind, args=list(args), rows=len(rows), mismatches=bad, seconds=seconds, **info))
        print(f'{kind} {args}: {len(rows)} rows, {bad} mismatches, {seconds:.1f}s', flush=True)

    for batch, count in ((light, workers), (heavy, 1)):
        if not batch:
            continue
        with ProcessPoolExecutor(max_workers=count) as pool:
            futures = [pool.submit(worker, t) for t in batch]
            for future in as_completed(futures):
                record(future.result())
    return mismatches


def finish(out=OUT):
    rows = pkg_a.a5()
    pd.DataFrame(rows).to_csv(out / 'A5_reference.csv', index=False)
    result = pkg_a.a6()
    (out / 'A6_uniformity.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--datasets', nargs='*')
    parser.add_argument('--only', nargs='*')
    parser.add_argument('--a56', action='store_true')
    args = parser.parse_args()
    if args.a56:
        finish()
    else:
        bad = run(args.workers, args.datasets, only=args.only)
        print('TOTAL MISMATCHED COMPONENTS', bad)
