"""Two distinct cost models and dispatcher diagnostics from frozen measurements."""
import numpy as np
import pandas as pd
from scipy.stats import t

from . import reporting


THEOREM_SOURCE = 'v7/timing_summary.csv'
DISPATCH_SOURCE = 'v6/dispatcher_calibration.csv'
DATASETS = ('Handwritten', 'MNIST-10k', 'OutdoorScene', 'Reuters')
PAIRS = ['dataset','prep','r_multiple']


def theorem5():
    raw = reporting.read(THEOREM_SOURCE)
    reservoir = raw.loc[raw.dataset.isin(DATASETS) & raw.prep.isin(['DI','PUBLIC'])
                        & raw.r_multiple.isin([1,2,5,10]) & raw.strategy.eq('RESERVOIR')
                        & raw.method.eq('R-DELETE')]
    singles = reservoir.loc[reservoir.request_type.eq('single'),
                            PAIRS+['n_anchors','hit_fraction','mean_update_ms','seed_mean_sd_ms','n_seeds','n_requests']]
    batches = reservoir.loc[reservoir.request_type.eq('batch_5pct'), PAIRS+['mean_update_ms']]
    public = raw.loc[raw.strategy.eq('PUBLIC') & raw.method.eq('ROW-DELETE') & raw.request_type.eq('single'),
                     ['dataset','mean_update_ms']]
    cells = singles.rename(columns={'mean_update_ms':'measured_ms'}).merge(
        batches.rename(columns={'mean_update_ms':'refit_ms'}), on=PAIRS, validate='one_to_one')
    cells = cells.merge(public.rename(columns={'mean_update_ms':'row_ms'}), on='dataset', validate='many_to_one')
    if len(cells) != 32 or not np.isfinite(cells[['measured_ms','refit_ms','row_ms','hit_fraction']]).all().all():
        raise AssertionError('Expected 32 finite Theorem-5 reservoir cells')
    cells['predicted_ms'] = cells.hit_fraction*cells.refit_ms + (1-cells.hit_fraction)*cells.row_ms
    cells['relative_error'] = (cells.predicted_ms-cells.measured_ms).abs()/cells.measured_ms
    cells = cells.assign(model='theorem5_reservoir', mean=cells.measured_ms, sd=cells.seed_mean_sd_ms, n=cells.n_seeds)
    width = t.ppf(.975, cells.n-1)*cells.sd/np.sqrt(cells.n)
    cells = cells.assign(ci_low=cells['mean']-width, ci_high=cells['mean']+width,
                         ci_method='95% Student t interval over measured seed means')
    return reporting.source(cells, THEOREM_SOURCE, 'single reservoir mean with 5% reservoir refit and PUBLIC single row cost')


def dispatcher(measured):
    rows = measured.copy()
    both = rows.measured_incremental.notna() & rows.measured_rebuild.notna()
    fastest = rows[['measured_incremental','measured_rebuild']].min(axis=1, skipna=False)
    path = np.where(rows.measured_incremental.le(rows.measured_rebuild), 'incremental','rebuild')
    rows['model'] = 'v6_dispatcher'
    rows['decision_correct'] = pd.Series(rows.predicted_path.eq(path), dtype='boolean').where(both)
    rows['regret'] = rows.measured_seconds.div(fastest)-1
    rows['absolute_time_lost_ms'] = (rows.measured_seconds-fastest)*1000
    return rows


def summarize_dispatcher(rows):
    evaluated = []
    for scope, keys in [('overall', []), ('dataset',['dataset']), ('strategy',['strategy']),
                        ('batch_size',['b']), ('batch_rate',['rate']), ('dataset_strategy_rate',['dataset','strategy','rate'])]:
        groups = rows.groupby(keys, sort=True) if keys else [((),rows)]
        for values, group in groups:
            values = values if isinstance(values, tuple) else (values,)
            lost = group.absolute_time_lost_ms
            evaluated.append(dict(scope=scope, **dict(zip(keys,values)), n_rows=len(group),
                                  n_decisions=int(group.decision_correct.count()),
                                  decision_accuracy=group.decision_correct.mean(), mean_regret=group.regret.mean(),
                                  median_regret=group.regret.median(), p95_regret=group.regret.quantile(.95),
                                  max_regret=group.regret.max(), total_time_lost_ms=lost.sum(min_count=1),
                                  mean_time_lost_ms=lost.mean(), median_prediction_error_pct=100*group.relative_error.median(),
                                  max_prediction_error_pct=100*group.relative_error.max()))
    return reporting.source(pd.DataFrame(evaluated), DISPATCH_SOURCE, 'regret against the faster measured path')


def latency_pairs():
    path = 'v8/E3/E3b_latency.csv'
    raw = reporting.read(path)
    keys = ['dataset','method','prep','seed','request']
    auto = raw.loc[raw['mode'].eq('auto'), keys+['path','update_seconds']]
    forced = raw.loc[raw['mode'].eq('incremental'), keys+['update_seconds']]
    pairs = auto.merge(forced, on=keys, suffixes=('_auto','_forced'), validate='one_to_one')
    if len(pairs) != len(auto) or len(pairs) != len(forced):
        raise AssertionError('E3b dispatcher measurements are not fully paired')
    pairs = pairs.assign(rebuild=pairs.path.eq('rebuild'), mandatory=pairs.path.eq('rebuild_reservoir_hit'),
                         auto_ms=pairs.update_seconds_auto*1000, forced_ms=pairs.update_seconds_forced*1000)
    rows = []
    group_keys = keys[:3]
    for name, group in pairs.groupby(group_keys):
        delta = group.auto_ms-group.forced_ms
        rows.append(dict(zip(group_keys,name), n_paired=len(group),
                         dispatcher_rebuild_fraction=group.rebuild.mean(), mandatory_reservoir_rebuild_fraction=group.mandatory.mean(),
                         mean_dispatcher_ms=group.auto_ms.mean(), mean_incremental_only_ms=group.forced_ms.mean(),
                         paired_mean_difference_ms=delta.mean(), p99_dispatcher_ms=group.auto_ms.quantile(.99),
                         p99_incremental_only_ms=group.forced_ms.quantile(.99),
                         paired_p99_difference_ms=group.auto_ms.quantile(.99)-group.forced_ms.quantile(.99),
                         p99_of_paired_differences_ms=delta.quantile(.99)))
    return reporting.source(pd.DataFrame(rows), path, 'pairs matched on dataset method prep seed and request')


def stream_decisions():
    path = 'v8/E3/E3c_stream.csv'
    raw = reporting.read(path)
    raw['rebuild'] = raw.path.eq('rebuild')
    raw['mandatory'] = raw.path.eq('rebuild_reservoir_hit')
    keys = ['dataset','method','prep','implementation']
    rows = []
    for key, group in raw.groupby(keys):
        logged = group.dropna(subset=['estimated_incremental','estimated_rebuild']).copy()
        expected = np.where(logged.estimated_incremental.le(logged.estimated_rebuild),'incremental','rebuild')
        matches = logged.path.eq(expected)
        own_estimate = np.where(logged.path.eq('rebuild'),logged.estimated_rebuild,logged.estimated_incremental)*1000
        rows.append(dict(zip(keys,key),n_requests=len(group),n_estimated=len(logged),
                         dispatcher_rebuild_fraction=group.rebuild.mean(), mandatory_reservoir_rebuild_fraction=group.mandatory.mean(),
                         estimated_path_matches=int(matches.sum()), estimated_path_agreement=matches.mean(),
                         mean_estimated_incremental_ms=1000*logged.estimated_incremental.mean(),
                         mean_estimated_rebuild_ms=1000*logged.estimated_rebuild.mean(),
                         mean_estimated_selected_ms=own_estimate.mean() if len(logged) else np.nan,
                         mean_measured_selected_ms=logged.update_ms.mean()))
    return reporting.source(pd.DataFrame(rows), path, 'recorded estimates and executed UPDATE for the selected path')
