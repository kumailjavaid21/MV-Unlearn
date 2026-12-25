"""1.3 Audits: updated model vs cold fit in the same process, every component, free vs pinned.

python -B -m mvunlearn.v9_1.audit_threads <threads> <free|pinned>   (fresh process; thread env set by caller)
"""
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd

from ..v9 import core
from ..v9.common import deletion_order, make
from ..v9.pkg_a import audit_rows
from .pin import Coverage, openmp_threads, pinned

OUT = Path(__file__).resolve().parents[1] / 'results' / 'v9_1'
DATA = ('MNIST-10k', 'Reuters', 'NUS-WIDE-OBJ', 'ALOI')
METHODS = ('PUBLIC', 'KEYED-RANDOM+DI', 'RESERVOIR+SELF')


def main(threads, mode):
    core.warm_graph()
    core.SPECTRUM['on'] = True
    rows, coverage = [], []
    for dataset in DATA:
        for method in METHODS:
            for seed in (0, 1):
                started = time.perf_counter()
                with (pinned() if mode == 'pinned' else nullcontext()), Coverage() as cov:
                    model = make(method, dataset, seed)
                    ctx = model.ctx
                    n = len(ctx['train_ids'])
                    deleted = deletion_order(ctx)[:max(1, round(n * .01))]
                    changed = model.update(deleted)
                    cells = audit_rows(method, changed, ctx, ctx['train_ids'][deleted],
                                       dict(dataset=dataset, method=method, seed=seed, case='batch_1pct',
                                            threads=threads, mode=mode, openmp_threads_outside=openmp_threads()))
                rows += cells
                coverage.append(dict(dataset=dataset, method=method, seed=seed, threads=threads, mode=mode,
                                     kmeans_solves=cov.calls, solves_not_on_one_thread=cov.unpinned))
                bad = sum(1 for r in cells if not r['equal'])
                print(f'{dataset} {method} {seed} t={threads} {mode}: {bad} mismatches of {len(cells)}, '
                      f'{cov.calls} k-means solves, {cov.unpinned} not on one thread, {time.perf_counter() - started:.1f}s', flush=True)
    for name, frame in (('audits.csv', pd.DataFrame(rows)), ('pin_coverage.csv', pd.DataFrame(coverage))):
        path = OUT / name
        frame.to_csv(path, mode='a', header=not path.is_file(), index=False)


if __name__ == '__main__':
    main(int(sys.argv[1]), sys.argv[2])
