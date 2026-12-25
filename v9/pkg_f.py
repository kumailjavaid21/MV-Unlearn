"""Package F: integer versus float64 statistics (F1) and numerical stacks (F2)."""
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from numba import njit

from . import core
from .common import append, done, timed
from ..v3.anchors import public_seed
from ..v5.graph import RowCache
from ..v6.graph import rows

OUT = core.OUTPUT


@njit(cache=False, fastmath=False)
def _cross_float(li, lp, lv, ri, rp, rv, m):
    out = np.zeros((m, m))
    for row in range(len(lp) - 1):
        for a in range(lp[row], lp[row + 1]):
            for b in range(rp[row], rp[row + 1]):
                out[li[a], ri[b]] += (lv[a] * rv[b]) * 1e13
    return out


def cross_float(left, right):
    return _cross_float(left.indices, left.indptr, left.data, right.indices, right.indptr, right.data, left.shape[1])


class FloatGraph(core.FixedGraph):
    """Identical pipeline; blocks are float64 sums of the unquantised scaled products."""
    def fit(self, views):
        self.views_, self.n_original_ = views, len(views[0])
        self.caches_ = [RowCache(*core._nearest_copy(x, a, self.k)) for x, a in zip(views, self.anchors_)]
        matrices = [rows(c.order, c.distances, self.n_anchors) for c in self.caches_]
        V = len(views)
        self.cross_ = [[None] * V for _ in views]
        for i in range(V):
            for j in range(i, V):
                matrix = cross_float(matrices[i], matrices[j])
                self.cross_[i][j] = matrix
                self.cross_[j][i] = matrix.T
        self.overlap_ = []
        self.split_ = {}
        return self.downstream()

    def _statistics(self, bs, sign):
        for i in range(len(bs)):
            for j in range(i, len(bs)):
                self.cross_[i][j] += sign * cross_float(bs[i], bs[j])


F1_DATA = ('MNIST-10k', 'Reuters', 'NUS-WIDE-OBJ')
CHECKPOINTS = (1, 10, 100, 1000)


def f1_cell(dataset, seed, version):
    ctx = core.context(dataset, seed, 'PUBLIC')
    anchors, perms = core.public_anchors(ctx)
    cls = FloatGraph if version == 'float64' else core.FixedGraph
    graph = core.fixed_graph(ctx, anchors, perms, ctx['train'], cls=cls)
    n = len(ctx['train_ids'])
    order = np.random.default_rng(public_seed(seed, 'v5_stream_order')).permutation(n)[:max(CHECKPOINTS)]
    out = []
    elapsed = []
    previous = 0
    for position, record in enumerate(order, 1):
        graph, seconds = timed(lambda: graph.rows_update([int(record)]))
        elapsed.append(seconds)
        if position in CHECKPOINTS:
            kept = graph.active_ids()
            reference = core.fixed_graph(ctx, anchors, perms, [v[kept] for v in ctx['train']], cls=cls)
            T_equal = all(np.array_equal(graph.cross_[i][j], reference.cross_[i][j])
                          for i in range(len(anchors)) for j in range(i, len(anchors)))
            T_diff = max(float(np.max(np.abs(np.asarray(graph.cross_[i][j], float) - np.asarray(reference.cross_[i][j], float))))
                         for i in range(len(anchors)) for j in range(i, len(anchors)))
            a, b = np.asarray(graph.label()), np.asarray(reference.label())
            s0_equal = np.array_equal(graph.s0_, reference.s0_)
            out.append(dict(dataset=dataset, seed=seed, version=version, deletions=position, T_bitwise_equal=T_equal,
                            T_max_abs_diff_scaled=T_diff, S0_bitwise_equal=bool(s0_equal),
                            S0_max_abs_diff=float(np.max(np.abs(graph.s0_ - reference.s0_))),
                            weights_bitwise_equal=bool(np.array_equal(graph.weights_, reference.weights_)),
                            labels_changed=int((a != b).sum()), n_retained=len(kept),
                            all_released_bitwise_equal=bool(s0_equal and np.array_equal(graph.weights_, reference.weights_)
                                                            and np.array_equal(graph.anchor_labels_, reference.anchor_labels_)
                                                            and np.array_equal(a, b)),
                            mean_ms_per_deletion=1e3 * float(np.mean(elapsed)),
                            mean_ms_since_previous_checkpoint=1e3 * float(np.mean(elapsed[previous:]))))
            previous = position
    return out


def run_f1(seeds=range(5), datasets=F1_DATA, out=OUT):
    path = out / 'F1_float_ablation.csv'
    finished = done(path, ['dataset', 'seed', 'version'])
    for dataset in datasets:
        for seed in seeds:
            for version in ('int64', 'float64'):
                if (dataset, str(seed), version) in finished:
                    continue
                started = time.perf_counter()
                append(path, f1_cell(dataset, seed, version))
                print(f'F1 {dataset} seed {seed} {version}: {time.perf_counter() - started:.1f}s', flush=True)


# --------------------------------------------------------------------------- F2
F2_CASES = [(d, m, s) for d in ('MNIST-10k', 'Reuters') for m in ('PUBLIC', 'KEYED-RANDOM+DI', 'RESERVOIR+SELF') for s in (0, 1)]
F2_INPUT = core.PRIVATE / 'F2_inputs'
F2_WORK = OUT / 'work' / 'F2'


def export_inputs():
    """Plain .npy inputs for fresh processes and the second environment (secrets stay in results/v9/private)."""
    from scipy import sparse
    for dataset in ('MNIST-10k', 'Reuters'):
        for seed in (0, 1):
            d = F2_INPUT / f'{dataset}_{seed}'
            d.mkdir(parents=True, exist_ok=True)
            pub, di = core.context(dataset, seed, 'PUBLIC'), core.context(dataset, seed, 'DI')
            np.save(d / 'train_ids.npy', np.asarray(di['train_ids']))
            np.save(d / 'never_ids.npy', np.asarray(di['never_ids']))
            np.save(d / 'meta.npy', np.array([di['n_clusters'], di['n_init'], seed], np.int64))
            for v, (a, b) in enumerate(zip(pub['train'], di['train'])):
                np.save(d / f'public_train_v{v}.npy', a)
                np.save(d / f'di_train_v{v}.npy', b)
            anchors, perms = core.public_anchors(pub)
            for v, (a, p) in enumerate(zip(anchors, perms)):
                np.save(d / f'public_anchor_v{v}.npy', a)
                np.save(d / f'public_perm_v{v}.npy', np.asarray(p))
            raw = core.raw_rows(dataset, di['train_ids'])
            for v, x in enumerate(raw):
                if sparse.issparse(x):
                    x = sparse.csr_matrix(x)
                    np.save(d / f'raw_v{v}_data.npy', x.data)
                    np.save(d / f'raw_v{v}_indices.npy', x.indices)
                    np.save(d / f'raw_v{v}_indptr.npy', x.indptr)
                    np.save(d / f'raw_v{v}_shape.npy', np.array(x.shape))
                else:
                    np.save(d / f'raw_v{v}.npy', x)
            bank = core.bank(dataset, seed)
            np.save(d / 'bank_values.npy', bank.values(di['train_ids']))
            (d / 'keyed_key.bin').write_bytes(core.secret(dataset, seed, 'target'))
            (d / 'reservoir_seeds.json').write_text(json.dumps([core.v7_seed('reservoir_F', dataset, seed, core.anchor_count(di), v)
                                                                 for v in range(len(di['train']))]))


def run_f2(stacks):
    """stacks: list of (name, python executable, threads)."""
    rows = []
    for name, python, threads in stacks:
        env = dict(os.environ)
        for key in core.THREADS:
            env[key] = str(threads)
        env['PYTHONPATH'] = str(core.ROOT.parent)
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        for dataset, method, seed in F2_CASES:
            target = F2_WORK / name / f'{dataset}_{method}_{seed}'
            if (target / 'done.json').is_file():
                continue
            target.mkdir(parents=True, exist_ok=True)
            result = subprocess.run([python, '-B', '-m', 'mvunlearn.v9.f2_worker', dataset, method, str(seed), str(target)],
                                    env=env, capture_output=True, text=True, cwd=str(core.ROOT.parent))
            (target / 'stdout.txt').write_text(result.stdout + '\n' + result.stderr)
            if result.returncode:
                print(f'F2 {name} {dataset} {method} {seed}: FAILED (see {target / "stdout.txt"})', flush=True)
            else:
                print(f'F2 {name} {dataset} {method} {seed}: ok', flush=True)


def compare_f2(stacks, reference='threads1'):
    out = []
    for name, _, threads in stacks:
        for dataset, method, seed in F2_CASES:
            base = F2_WORK / name / f'{dataset}_{method}_{seed}'
            ref = F2_WORK / reference / f'{dataset}_{method}_{seed}'
            row = dict(stack=name, threads=threads, dataset=dataset, method=method, seed=seed, case='batch_1pct')
            if not (base / 'done.json').is_file():
                out.append(dict(row, completed=False, note=(base / 'stdout.txt').read_text()[-300:] if (base / 'stdout.txt').is_file() else 'not run'))
                continue
            info = json.loads((base / 'done.json').read_text())
            row.update(completed=True, versions=info['versions'], within_stack_all_equal=info['all_equal'],
                       within_stack_components=info['n_components'], within_stack_equal=info['n_equal'],
                       within_stack_mismatches=';'.join(info['mismatches']))
            if (ref / 'done.json').is_file():
                names = sorted(p.name for p in base.glob('unlearned__*.npy'))
                t_equal, s0, prep, agree, total = True, 0., 0., 0, 0
                for fname in names:
                    a, b = np.load(base / fname), np.load(ref / fname)
                    key = fname[len('unlearned__'):-4]
                    if key.startswith('T_'):
                        t_equal &= bool(a.shape == b.shape and np.array_equal(a, b))
                    elif key == 'S0':
                        s0 = float(np.max(np.abs(a - b)))
                    elif key.startswith('prep_') and a.shape == b.shape:
                        prep = max(prep, float(np.max(np.abs(a - b))) if a.size else 0.)
                    elif key == 'labels':
                        agree, total = int((a == b).sum()), len(a)
                row.update(vs_reference=reference, T_equal_to_reference=t_equal, S0_max_abs_diff_vs_reference=s0,
                           prep_max_abs_diff_vs_reference=prep, labels_agree_vs_reference=agree, labels_total=total)
            out.append(row)
    pd.DataFrame(out).to_csv(OUT / 'F2_stacks.csv', index=False)
    return out
