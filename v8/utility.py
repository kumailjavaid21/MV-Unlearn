"""New NONPRIVATE+DI fits and paired utility decomposition for E2e."""
import time

import pandas as pd

from ..eval.metrics import quality
from ..v6.factory import Spec, build
from ..v6_1.statistics import exact_wilcoxon, hodges_lehmann, holm
from .audit import load_context
from .budget import check
from .protection import ROOT


def read(path):
    return pd.read_csv(path, float_precision='round_trip')


def pair(source, reference, relation):
    matched = source.merge(reference, on=['dataset', 'seed'], suffixes=('_source', '_reference'), validate='one_to_one')
    if len(matched) != len(source):
        raise AssertionError('Missing paired reference seed')
    rows = []
    for dataset, group in matched.groupby('dataset'):
        if len(group) != 10:
            raise AssertionError(f'{dataset} lacks the ten matched seeds for {relation}')
        for metric in ('acc', 'nmi', 'ari'):
            source_value = group[f'{metric}_source']
            reference_value = group[f'{metric}_reference']
            difference = (source_value - reference_value).to_numpy()
            test = exact_wilcoxon(difference)
            rows.append(dict(dataset=dataset, comparison=relation, metric=metric, n=len(difference),
                             mean=source_value.mean(), sd=source_value.std(ddof=1), reference_mean=reference_value.mean(),
                             reference_sd=reference_value.std(ddof=1), mean_difference=difference.mean(),
                             sd_difference=difference.std(ddof=1), **test, **hodges_lehmann(difference)))
    return pd.DataFrame(rows)


def run(destination):
    previous = read(ROOT / 'results/v6_1/utility_base_fits.csv').query('multiple == 20')
    reservoir = read(ROOT / 'results/v7/reservoir_utility_seeds.csv').query('prep == "DI"')
    checkpoint = destination / 'E2e_nonprivate_di_seeds.csv'
    rows = read(checkpoint).to_dict('records') if checkpoint.is_file() else []
    completed = {(row['dataset'], row['seed']) for row in rows}
    for name in sorted(previous.dataset.unique()):
        for seed in range(10):
            if (name, seed) in completed:
                continue
            check()
            context = load_context(name, seed, 'DI')
            start = time.perf_counter()
            model = build(context, context['train'], Spec('NONPRIVATE', 'DI', 20), 'target')
            fit_seconds = time.perf_counter() - start
            rows.append(dict(dataset=name, seed=seed, strategy='NONPRIVATE', prep='DI', m=model.n_anchors,
                             n_train=len(context['truth']), fit_seconds=fit_seconds,
                             context_source=context['context_source'], **quality(model.label(), context['truth'])))
            pd.DataFrame(rows).to_csv(checkpoint, index=False)
            print(f'E2e NONPRIVATE+DI {name} seed {seed} fitted in {fit_seconds:.2f} s', flush=True)
    nonprivate_di = pd.DataFrame(rows)
    nonprivate = previous.query('strategy == "NONPRIVATE" and prep == "PUBLIC"')
    random_di = previous.query('strategy == "RANDOM" and prep == "DI"')
    frames = [pair(random_di, nonprivate_di, 'RANDOM+DI minus NONPRIVATE+DI'),
              pair(nonprivate_di, nonprivate, 'NONPRIVATE+DI minus NONPRIVATE+PUBLIC'),
              pair(random_di, nonprivate, 'RANDOM+DI minus NONPRIVATE+PUBLIC')]
    for multiple in (5, 10):
        sample = reservoir[reservoir.r_multiple.eq(multiple)]
        frames.extend([pair(sample, nonprivate_di, f'RESERVOIR+DI {multiple}m minus NONPRIVATE+DI'),
                       pair(sample, nonprivate, f'RESERVOIR+DI {multiple}m minus NONPRIVATE+PUBLIC')])
    comparisons = pd.concat(frames, ignore_index=True)
    for _, indices in comparisons.groupby(['comparison', 'metric']).groups.items():
        comparisons.loc[indices, 'holm_p'] = holm(comparisons.loc[indices, 'pvalue'])
    comparisons['holm_significant_loss'] = comparisons.holm_p.lt(.05) & comparisons.hl_difference.lt(0.)
    comparisons.to_csv(destination / 'E2e_utility_decomposition.csv', index=False)
