"""1.2 Repeatability: distinct k-means results in 12 repeats, free vs pinned, per OpenMP thread count.

python -B -m mvunlearn.v9_1.repeat prepare      # real inputs -> results/v9_1/work/repeat_inputs (not published)
python -B -m mvunlearn.v9_1.repeat run <t>      # in a fresh process with OMP_NUM_THREADS=<t>
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'v9_1'
INPUTS = OUT / 'work' / 'repeat_inputs'


def prepare():
    from ..v9 import core
    from ..v9.common import make
    INPUTS.mkdir(parents=True, exist_ok=True)
    meta = {}
    for dataset in ('MNIST-10k', 'NUS-WIDE-OBJ', 'ALOI'):
        model = make('KEYED-RANDOM+DI', dataset, 0)
        g = model.graph_
        name = f'spectral {dataset} m={g.n_anchors}'
        np.save(INPUTS / f'{len(meta)}.npy', g.embedding_)
        meta[name] = dict(file=f'{len(meta)}.npy', kind='spectral', k=int(g.n_clusters), seed=int(g.seed))
    for dataset in ('MNIST-10k', 'NUS-WIDE-OBJ'):
        model = make('RESERVOIR+SELF', dataset, 0)
        rows = model.views_[0][model.reservoir_]
        name = f'reservoir {dataset} {len(rows)} rows m={model.m}'
        np.save(INPUTS / f'{len(meta)}.npy', rows)
        meta[name] = dict(file=f'{len(meta)}.npy', kind='anchor', k=int(model.m), seed=12345)
    (INPUTS / 'meta.json').write_text(json.dumps(meta, indent=2))


def run(threads):
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits
    from ..v3.anchors import kmeans_fit
    rows = []
    g = np.random.default_rng(0)

    def fit(X, k, pin, seed=1, kind='spectral'):
        if kind == 'anchor':
            f = lambda: kmeans_fit(X, k, seed, 3)['centres'].tobytes()
        else:
            f = lambda: KMeans(k, n_init=3, random_state=seed, max_iter=1000).fit(X).cluster_centers_.tobytes()
        if pin:
            with threadpool_limits(1, user_api='openmp'):
                return f()
        return f()

    def data(n, d, k):
        c = g.normal(size=(k, d))
        X = c[g.integers(0, k, n)] + .6 * g.normal(size=(n, d))
        return X / np.linalg.norm(X, axis=1, keepdims=True)

    for name, n, d, k in [('synthetic spectral m=200', 200, 10, 10), ('synthetic spectral m=620', 620, 31, 31),
                          ('synthetic spectral m=1000', 1000, 100, 100), ('synthetic reservoir 1000 rows', 1000, 30, 200),
                          ('synthetic reservoir 3100 rows', 3100, 50, 620)]:
        X = data(n, d, k)
        for pin in (0, 1):
            rows.append(dict(input=name, source='synthetic (prompt script)', n_rows=n, k=k, threads=threads,
                             mode='pinned' if pin else 'free', repeats=12,
                             distinct=len({fit(X, k, pin) for _ in range(12)})))
    meta = json.loads((INPUTS / 'meta.json').read_text())
    for name, info in meta.items():
        X = np.load(INPUTS / info['file'])
        for pin in (0, 1):
            rows.append(dict(input=name, source='real, seed 0', n_rows=len(X), k=info['k'], threads=threads,
                             mode='pinned' if pin else 'free', repeats=12,
                             distinct=len({fit(X, info['k'], pin, info['seed'], info['kind']) for _ in range(12)})))
    path = OUT / 'repeatability.csv'
    import pandas as pd
    pd.DataFrame(rows).to_csv(path, mode='a', header=not path.is_file(), index=False)
    for r in rows:
        print(r['input'], r['threads'], r['mode'], r['distinct'], flush=True)


if __name__ == '__main__':
    prepare() if sys.argv[1] == 'prepare' else run(int(sys.argv[2]))
