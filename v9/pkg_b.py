"""Package B: utility of SELF-PREP, missing RESERVOIR+DI cells and KEYED-RANDOM+DI."""
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from . import core
from .common import append, done, make
from ..v6_1.statistics import exact_wilcoxon, hodges_lehmann, holm

OUT = core.OUTPUT
SEEDS_FILE = OUT / 'B_utility_seeds.csv'
DI_MISSING = ('Caltech101-7', 'NUS-WIDE', 'ALOI', 'NUS-WIDE-OBJ')


def cells(datasets=None, seeds=None):
    out = []
    for dataset in datasets or core.DATASETS:
        for seed in seeds if seeds is not None else range(core.n_seeds(dataset)):
            for r in (5, 10):
                out.append((dataset, seed, 'RESERVOIR+SELF', r))
                if dataset in DI_MISSING or (dataset == core.YTF and r == 10):
                    out.append((dataset, seed, 'RESERVOIR+DI', r))
            out.append((dataset, seed, 'KEYED-RANDOM+DI', 0))
    return out


def cell(task):
    dataset, seed, method, r = task
    core.warm_graph()
    started = time.perf_counter()
    model = make(method, dataset, seed, multiple=r or 5)
    fit_seconds = time.perf_counter() - started
    ctx = model.ctx
    n_train = len(ctx['train_ids'])
    size = len(model.reservoir_) if r else model.m
    scores = core.acc(model, ctx)
    return dict(dataset=dataset, seed=seed, method=method, prep='SELF' if 'SELF' in method else 'DI', r_multiple=r,
                m=model.m, r=size if r else '', n_train=n_train, r_over_n=size / n_train if r else '',
                near_full=bool(r and size / n_train > .5), acc=scores['acc'], nmi=scores['nmi'], ari=scores['ari'],
                fit_seconds_untimed_parallel=fit_seconds,
                key_source=getattr(getattr(model, 'bank', None), 'source', 'v9 HMAC secret'),
                source='v9')


def run(workers=6, datasets=None, seeds=None, out=SEEDS_FILE):
    finished = done(out, ['dataset', 'seed', 'method', 'r_multiple'])
    todo = [t for t in cells(datasets, seeds) if (t[0], str(t[1]), t[2], str(t[3])) not in finished]
    light = [t for t in todo if t[0] != core.YTF]
    heavy = [t for t in todo if t[0] == core.YTF]
    for batch, count in ((light, workers), (heavy, 2)):
        if not batch:
            continue
        with ProcessPoolExecutor(max_workers=count) as pool:
            for future in as_completed([pool.submit(cell, t) for t in batch]):
                row = future.result()
                append(out, [row])
                print(f"B {row['dataset']} seed {row['seed']} {row['method']} r={row['r_multiple']}: acc {row['acc']:.4f}", flush=True)


# --------------------------------------------------------------------------- frozen cells
def frozen():
    rows = []
    base = pd.read_csv(core.ROOT / 'results/v6_1/utility_base_fits.csv', float_precision='round_trip')
    base = base[base.multiple.eq(20)]
    for (strategy, prep), name in {('NONPRIVATE', 'PUBLIC'): 'NONPRIVATE+PUBLIC-PREP', ('PUBLIC', 'PUBLIC'): 'PUBLIC',
                                   ('RANDOM', 'DI'): 'RANDOM+DI'}.items():
        part = base[base.strategy.eq(strategy) & base.prep.eq(prep)]
        for row in part.itertuples():
            rows.append(dict(dataset=row.dataset, seed=row.seed, method=name, r_multiple=0, acc=row.acc, nmi=row.nmi,
                             ari=row.ari, n_train=row.n_train, source='results/v6_1/utility_base_fits.csv'))
    reservoir = pd.read_csv(core.ROOT / 'results/v7/reservoir_utility_seeds.csv', float_precision='round_trip')
    for row in reservoir[reservoir.prep.eq('DI') & reservoir.r_multiple.isin([5, 10])].itertuples():
        rows.append(dict(dataset=row.dataset, seed=row.seed, method='RESERVOIR+DI', r_multiple=row.r_multiple, acc=row.acc,
                         nmi=row.nmi, ari=row.ari, n_train=row.n_train, r=row.r, source='results/v7/reservoir_utility_seeds.csv'))
    e4 = pd.read_csv(core.ROOT / 'results/v8/E4/utility_seeds.csv', float_precision='round_trip')
    names = {('NONPRIVATE', 'PUBLIC'): ('NONPRIVATE+PUBLIC-PREP', 0), ('PUBLIC', 'PUBLIC'): ('PUBLIC', 0),
             ('RANDOM', 'DI'): ('RANDOM+DI', 0), ('RESERVOIR', 'DI'): ('RESERVOIR+DI', 5)}
    for row in e4.itertuples():
        if (row.method, row.prep) in names:
            name, r = names[(row.method, row.prep)]
            rows.append(dict(dataset=core.YTF, seed=row.seed, method=name, r_multiple=r, acc=row.acc, nmi=row.nmi,
                             ari=row.ari, n_train=row.n_train, source='results/v8/E4/utility_seeds.csv'))
    return pd.DataFrame(rows)


def combined():
    new = pd.read_csv(SEEDS_FILE, float_precision='round_trip')
    new = new.drop_duplicates(['dataset', 'seed', 'method', 'r_multiple'], keep='last')
    old = frozen()
    return pd.concat([new.assign(source='v9'), old], ignore_index=True)


def summarize(out=OUT):
    data = combined()
    near = data[data.method.eq('RESERVOIR+SELF')].groupby(['dataset', 'r_multiple']).r_over_n.mean()
    near_full = {key: bool(value > .5) for key, value in near.items()}
    summary = []
    for (dataset, method, r), group in data.groupby(['dataset', 'method', 'r_multiple']):
        row = dict(dataset=dataset, method=method, r_multiple=r, n_seeds=group.seed.nunique(),
                   source=';'.join(sorted(group.source.unique())))
        if r:
            ratio = group.r_over_n.dropna()
            row['r_over_n'] = float(ratio.mean()) if len(ratio) else float(near.get((dataset, r), np.nan))
            row['near_full'] = near_full.get((dataset, r), bool(row['r_over_n'] > .5))
        for metric in ('acc', 'nmi', 'ari'):
            row[f'{metric}_mean'] = group[metric].mean()
            row[f'{metric}_sd'] = group[metric].std(ddof=1)
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(out / 'B_utility_summary.csv', index=False)

    def paired(a, b, dataset, metric, ra, rb):
        x = data[data.dataset.eq(dataset) & data.method.eq(a) & data.r_multiple.eq(ra)].set_index('seed')[metric]
        y = data[data.dataset.eq(dataset) & data.method.eq(b) & data.r_multiple.eq(rb)].set_index('seed')[metric]
        common = x.index.intersection(y.index)
        return (x[common] - y[common]).sort_index()

    contrasts = []
    plan = [('RESERVOIR+SELF', 'NONPRIVATE+PUBLIC-PREP', 'same', 0), ('RESERVOIR+SELF', 'PUBLIC', 'same', 0),
            ('RESERVOIR+SELF', 'RESERVOIR+DI', 'same', 'same'), ('KEYED-RANDOM+DI', 'RANDOM+DI', 0, 0)]
    for a, b, ra_rule, rb_rule in plan:
        for r in ((5, 10) if ra_rule == 'same' else (0,)):
            for metric in ('acc', 'nmi', 'ari'):
                block = []
                for dataset in core.DATASETS:
                    rb = r if rb_rule == 'same' else rb_rule
                    d = paired(a, b, dataset, metric, r, rb)
                    if not len(d):
                        continue
                    hl = hodges_lehmann(d.to_numpy())
                    test = exact_wilcoxon(d.to_numpy())
                    block.append(dict(contrast=f'{a} - {b}', method=a, reference=b, r_multiple=r, metric=metric,
                                      dataset=dataset, standard=dataset in core.STANDARD, n_pairs=len(d),
                                      mean_difference=float(d.mean()), sd_difference=float(d.std(ddof=1)),
                                      near_full=near_full.get((dataset, r), False) if r else False,
                                      wilcoxon_p=test['pvalue'], **hl))
                standard = [row for row in block if row['standard']]
                adjusted = holm([row['wilcoxon_p'] for row in standard])
                for row, p in zip(standard, adjusted):
                    row['holm_p'] = p
                for row in block:
                    if not row['standard']:
                        row['holm_p'] = ''
                        row['inference'] = 'descriptive (YouTubeFace, n=5)'
                    else:
                        row['inference'] = 'exact Wilcoxon, Holm over the eight standard datasets'
                contrasts += block
    contrasts = pd.DataFrame(contrasts)
    contrasts.to_csv(out / 'B_contrasts.csv', index=False)

    targets = {}
    for r in (5, 10):
        gap = contrasts[contrasts.contrast.eq('RESERVOIR+SELF - NONPRIVATE+PUBLIC-PREP') & contrasts.r_multiple.eq(r)
                        & contrasts.metric.eq('acc') & contrasts.standard]
        not_full = gap[~gap.near_full.astype(bool)]
        dirs = contrasts[contrasts.contrast.eq('RESERVOIR+SELF - RESERVOIR+DI') & contrasts.r_multiple.eq(r)
                         & contrasts.metric.eq('acc') & contrasts.dataset.isin(['Reuters', 'NUS-WIDE-OBJ', core.YTF])]
        targets[f'r={r}m'] = {
            'B-T1': dict(rule='macro mean ACC gap of RESERVOIR+SELF to NONPRIVATE+PUBLIC-PREP over the 8 standard datasets >= -0.02',
                         all_datasets=float(gap.mean_difference.mean()), all_pass=bool(gap.mean_difference.mean() >= -.02),
                         not_near_full=float(not_full.mean_difference.mean()) if len(not_full) else None,
                         not_near_full_pass=bool(not_full.mean_difference.mean() >= -.02) if len(not_full) else None,
                         not_near_full_datasets=sorted(not_full.dataset)),
            'B-T2': dict(rule='no standard dataset loses more than 0.05 ACC (mean over seeds)',
                         worst_dataset=gap.loc[gap.mean_difference.idxmin(), 'dataset'], worst_gap=float(gap.mean_difference.min()),
                         all_pass=bool(gap.mean_difference.min() >= -.05),
                         failing=sorted(gap.loc[gap.mean_difference < -.05, 'dataset']),
                         not_near_full_pass=bool(not_full.mean_difference.min() >= -.05) if len(not_full) else None),
            'B-T3': dict(rule='mean over Reuters, NUS-WIDE-OBJ and YouTubeFace of the mean ACC difference RESERVOIR+SELF - RESERVOIR+DI > 0 (pre-registered at r=5m)',
                         per_dataset={row.dataset: float(row.mean_difference) for row in dirs.itertuples()},
                         pooled=float(dirs.mean_difference.mean()) if len(dirs) == 3 else None,
                         passed=bool(dirs.mean_difference.mean() > 0) if len(dirs) == 3 else None,
                         preregistered=r == 5)}
    (out / 'B_targets.json').write_text(json.dumps(targets, indent=2))
    return targets
