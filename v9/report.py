"""Summaries, regime guide, environment, manifest, package and secret scan for v9."""
import hashlib
import itertools
import json
import os
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import core

OUT = core.OUTPUT


def read(name):
    path = OUT / name
    return pd.read_csv(path, float_precision='round_trip', keep_default_na=True) if path.is_file() else pd.DataFrame()


# --------------------------------------------------------------------------- C
def c_summaries():
    req = read('C_timing_requests.csv').drop_duplicates(['dataset', 'seed', 'method', 'r_multiple', 'request_type', 'request'], keep='last')
    matched = req[req.method.eq('NONPRIVATE-MATCHED')].set_index(['dataset', 'seed', 'request_type', 'request']).update_seconds
    rows = []
    for (dataset, method, r, kind), g in req[~req.method.eq('NONPRIVATE-MATCHED')].groupby(['dataset', 'method', 'r_multiple', 'request_type']):
        ms = g.update_seconds * 1e3
        keys = list(zip(g.dataset, g.seed, g.request_type, g.request))
        m = np.array([matched.get(k, np.nan) for k in keys])
        own = g.own_refit_seconds.to_numpy()
        due = np.isfinite(own)
        rows.append(dict(dataset=dataset, method=method, r_multiple=r, request_type=kind, n=len(g), n_seeds=g.seed.nunique(),
                         mean_ms=ms.mean(), sd_ms=ms.std(ddof=1) if len(ms) > 1 else np.nan, p50_ms=ms.quantile(.5),
                         p95_ms=ms.quantile(.95), max_ms=ms.max(), hit_fraction=g.hit.astype(bool).mean(),
                         mean_own_refit_ms=1e3 * np.nanmean(own) if due.any() else np.nan,
                         mean_matched_retrain_ms=1e3 * np.nanmean(m) if np.isfinite(m).any() else np.nan,
                         speedup_vs_own_refit=np.nanmean(own) / g.update_seconds.mean() if due.any() else np.nan,
                         speedup_vs_matched_retrain=np.nanmean(m) / g.update_seconds.mean() if np.isfinite(m).any() else np.nan,
                         speedup_vs_own_refit_paired_median=float(np.median(own[due] / g.update_seconds.to_numpy()[due])) if due.any() else np.nan,
                         speedup_vs_matched_paired_median=float(np.nanmedian(m[due] / g.update_seconds.to_numpy()[due])) if due.any() and np.isfinite(m[due]).any() else np.nan))
        if method in ('KEYED-RANDOM+DI', 'RANDOM+DI') and kind == 'single':
            for hit in (True, False):
                part = g[g.hit.astype(bool) == hit]
                rows.append(dict(dataset=dataset, method=method, r_multiple=r, request_type=f'single_{"hit" if hit else "miss"}',
                                 n=len(part), n_seeds=part.seed.nunique(), mean_ms=1e3 * part.update_seconds.mean(),
                                 p50_ms=1e3 * part.update_seconds.median()))
    mrows = req[req.method.eq('NONPRIVATE-MATCHED')]
    for (dataset, kind), g in mrows.groupby(['dataset', 'request_type']):
        rows.append(dict(dataset=dataset, method='NONPRIVATE-MATCHED', r_multiple=0, request_type=kind, n=len(g),
                         n_seeds=g.seed.nunique(), mean_ms=1e3 * g.update_seconds.mean(), p50_ms=1e3 * g.update_seconds.median()))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / 'C_timing_summary.csv', index=False)

    cost = []
    public = req[req.method.eq('PUBLIC') & req.request_type.eq('single')].groupby(['dataset', 'seed']).update_seconds.mean()
    for (dataset, seed, method, r), g in req[~req.method.isin(['NONPRIVATE-MATCHED', 'PUBLIC'])].groupby(['dataset', 'seed', 'method', 'r_multiple']):
        s = g[g.request_type.eq('single')]
        b = g[g.request_type.eq('batch_5pct')]
        if not len(s) or not len(b) or (dataset, seed) not in public:
            continue
        h = s.hit.astype(bool).mean()
        t_hit, t_miss = float(b.update_seconds.iloc[0]), float(public[(dataset, seed)])
        predicted = h * t_hit + (1 - h) * t_miss
        observed = float(s.update_seconds.mean())
        cost.append(dict(dataset=dataset, seed=seed, method=method, r_multiple=r, hit_fraction=h, T_hit_batch5_ms=1e3 * t_hit,
                         T_miss_public_ms=1e3 * t_miss, predicted_mean_ms=1e3 * predicted, observed_mean_ms=1e3 * observed,
                         relative_error=(predicted - observed) / observed))
    cost = pd.DataFrame(cost)
    cost.to_csv(OUT / 'C_cost_model.csv', index=False)

    scaling = read('C_scaling_requests.csv')
    out = []
    if len(scaling):
        for method, g in scaling.groupby('method'):
            per = g.groupby(['seed', 'n_train']).agg(mean_s=('update_seconds', 'mean'), hit=('hit', 'mean')).reset_index()
            seeds = sorted(per.seed.unique())

            def slope(seed_list):
                part = pd.concat([per[per.seed.eq(s)] for s in seed_list])
                return np.polyfit(np.log(part.n_train), np.log(part.mean_s), 1)[0]
            point = slope(seeds)
            boots = [slope(list(c)) for c in itertools.product(seeds, repeat=len(seeds))]
            lo, hi = np.quantile(boots, [.025, .975])
            for size, part in per.groupby('n_train'):
                out.append(dict(dataset=core.YTF, method=method, n_train=size, n_seeds=part.seed.nunique(),
                                mean_ms=1e3 * part.mean_s.mean(), hit_fraction=float(g[g.n_train.eq(size)].hit.astype(bool).mean()),
                                r_fraction=g[g.n_train.eq(size)].r_fraction.iloc[0] if 'r_fraction' in g else '',
                                loglog_slope=point, slope_ci_low=lo, slope_ci_high=hi,
                                slope_ci_method=f'exhaustive seed bootstrap ({len(boots)} resamples), percentile'))
    pd.DataFrame(out).to_csv(OUT / 'C_scaling.csv', index=False)
    return summary, cost


# --------------------------------------------------------------------------- regime guide
def regime_guide():
    from .pkg_b import combined
    data = combined()
    base = data[data.method.eq('NONPRIVATE+PUBLIC-PREP')].groupby('dataset').acc.mean()
    timing = read('C_timing_summary.csv')
    sisa = read('D_sisa_utility.csv')
    sisa_t = read('D_sisa_timing.csv')
    regimes = [('NONPRIVATE+PUBLIC-PREP', 0, 'yes (PUBLIC split for preprocessing)', 'retraining reference'),
               ('PUBLIC', 0, 'yes', 'bitwise, any request sequence'),
               ('RANDOM+DI', 0, 'no', 'in distribution, oblivious requests only'),
               ('KEYED-RANDOM+DI', 0, 'no', 'bitwise equal to retraining with the same key, any request sequence'),
               ('RESERVOIR+DI', 5, 'no', 'bitwise equal to retraining with the same key bank, any request sequence'),
               ('RESERVOIR+DI', 10, 'no', 'bitwise equal to retraining with the same key bank, any request sequence'),
               ('RESERVOIR+SELF', 5, 'no', 'bitwise equal to retraining with the same key bank, any request sequence'),
               ('RESERVOIR+SELF', 10, 'no', 'bitwise equal to retraining with the same key bank, any request sequence')]
    rows = []
    for dataset in core.DATASETS:
        for method, r, public, guarantee in regimes:
            part = data[data.dataset.eq(dataset) & data.method.eq(method) & data.r_multiple.eq(r)]
            row = dict(dataset=dataset, regime=method + (f' r={r}m' if r else ''), acc_mean=part.acc.mean() if len(part) else np.nan,
                       n_seeds=part.seed.nunique(), gap_to_nonprivate_public_prep=(part.acc.mean() - base.get(dataset, np.nan)) if len(part) else np.nan,
                       r_over_n_train=float(part.r_over_n.mean()) if r and 'r_over_n' in part and part.r_over_n.notna().any() else (np.nan if r else ''),
                       public_data_needed=public, guarantee=guarantee)
            t = timing[timing.dataset.eq(dataset) & timing.method.eq(method) & timing.r_multiple.eq(r) & timing.request_type.eq('single')] if len(timing) else timing
            if len(t):
                t = t.iloc[0]
                row.update(hit_fraction=t.hit_fraction, mean_single_ms=t.mean_ms, speedup_vs_own_refit=t.speedup_vs_own_refit,
                           speedup_vs_matched_retrain=t.speedup_vs_matched_retrain)
            rows.append(row)
        for prep in ('PUBLIC', 'DI'):
            for s in (5, 10):
                part = sisa[sisa.dataset.eq(dataset) & sisa.prep.eq(prep) & sisa.s.eq(s)] if len(sisa) else sisa
                feasible = part[part.feasible.astype(bool)] if len(part) else part
                row = dict(dataset=dataset, regime=f'SISA s={s} {prep}-PREP', acc_mean=feasible.acc.mean() if len(feasible) else np.nan,
                           n_seeds=len(feasible), gap_to_nonprivate_public_prep=(feasible.acc.mean() - base.get(dataset, np.nan)) if len(feasible) else np.nan,
                           r_over_n_train='', public_data_needed='yes' if prep == 'PUBLIC' else 'no',
                           guarantee='bitwise equal to retraining with the same shard key (shard retraining)')
                t = sisa_t[sisa_t.dataset.eq(dataset) & sisa_t.prep.eq(prep) & sisa_t.s.eq(s) & sisa_t.request_type.eq('single')] if len(sisa_t) else sisa_t
                if len(t):
                    row.update(mean_single_ms=1e3 * t.update_seconds_with_relabel.mean(),
                               mean_single_ms_without_relabel=1e3 * t.update_seconds_without_relabel.mean())
                    m = timing[timing.dataset.eq(dataset) & timing.method.eq('NONPRIVATE-MATCHED') & timing.request_type.eq('single')]
                    if len(m):
                        row['speedup_vs_matched_retrain'] = m.mean_ms.iloc[0] / (1e3 * t.update_seconds_with_relabel.mean())
                rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / 'regime_guide.csv', index=False)


# --------------------------------------------------------------------------- environment / manifest / package
def environment():
    import platform
    import scipy
    import sklearn
    from threadpoolctl import threadpool_info
    from ..v8.audit import cpu_model
    import psutil
    record = dict(cpu=cpu_model(), ram_bytes=psutil.virtual_memory().total, python=sys.executable, python_version=platform.python_version(),
                  numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                  thread_environment={k: os.environ.get(k) for k in core.THREADS}, detected_threadpools=threadpool_info(),
                  timing_protocol='single process, single-threaded BLAS/OpenMP, untraced; timed stages run alone',
                  bytecode='all v9 runs use python -B (no __pycache__ writes)')
    (OUT / 'environment.json').write_text(json.dumps(record, indent=2, default=str))


PACKAGE_EXCLUDE_DIRS = {'private', 'work', '__pycache__'}


def package_files():
    files = []
    for path in sorted(OUT.rglob('*')):
        rel = path.relative_to(OUT)
        if not path.is_file() or set(rel.parts) & PACKAGE_EXCLUDE_DIRS:
            continue
        if path.suffix in ('.pkl', '.pickle', '.npy', '.npz', '.zip') or path.stat().st_size > 50 * 1024 * 1024:
            continue
        if rel.parts[0] == 'smoke' and path.suffix not in ('.csv', '.json', '.log'):
            continue
        if path.name.startswith('protected_after_') or path.name == 'protected_before.csv':
            continue
        files.append(path)
    return files


def manifest():
    rows = []
    for path in package_files():
        if path.name == 'MANIFEST.csv':
            continue
        rows.append(dict(path=path.relative_to(core.ROOT).as_posix(), bytes=path.stat().st_size,
                         sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    for path in sorted((core.ROOT / 'v9').glob('*.py')):
        rows.append(dict(path=path.relative_to(core.ROOT).as_posix(), bytes=path.stat().st_size,
                         sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    pd.DataFrame(rows).to_csv(OUT / 'MANIFEST.csv', index=False)


def build_zip():
    target = core.ROOT / 'results' / 'MVUnlearn_v9_package.zip'
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in package_files():
            archive.write(path, path.relative_to(core.ROOT).as_posix())
        for path in sorted((core.ROOT / 'v9').glob('*.py')):
            archive.write(path, path.relative_to(core.ROOT).as_posix())
    return target


def secret_values():
    """Every secret v9 derived (recomputed on the fly, never written out)."""
    from ..v3.protocol import OUTPUT as MASTER
    values = [(MASTER / 'private' / 'master_seed.bin').read_bytes()]
    for dataset in core.DATASETS:
        for seed in range(10):
            values.append(core.secret(dataset, seed, 'target'))
            for s in (5, 10):
                values.append(core.secret('sisa', dataset, seed, s))
    for s in range(200):
        values += [core.secret('A5', s), core.secret('A5_fresh', s)]
    return values


def scan(target, a6_draws=200_000):
    values = secret_values()
    a6 = {core.secret('A6', s) for s in range(a6_draws)}
    patterns = set(values) | a6
    hexes = {v.hex() for v in patterns}
    found = 0
    with zipfile.ZipFile(target) as archive:
        for name in archive.namelist():
            data = archive.read(name)
            if any(v in data for v in values):
                found += 1
                continue
            if any(data[i:i + 16] in a6 for i in range(0, max(0, len(data) - 15))) if len(data) < 2_000_000 else False:
                found += 1
                continue
            text = data.decode('latin-1').lower()
            tokens = re.findall(r'[0-9a-f]{32,}', text)
            if any(t[i:i + 32] in hexes for t in tokens for i in range(len(t) - 31)):
                found += 1
    return found
