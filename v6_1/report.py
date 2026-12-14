import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..v6.paper import tex, PALETTE
from .common import OUTPUT, OLD
from .statistics import exact_wilcoxon, hodges_lehmann, holm

STRATEGIES = [('NONPRIVATE', 'PUBLIC'), ('PUBLIC', 'PUBLIC'), ('RANDOM', 'DI'), ('RANDOM', 'PUBLIC')]


def table(name, frame, display=None):
    frame.to_csv(OUTPUT / f'{name}.csv', index=False)
    shown = frame if display is None else display
    lines = [r'\begin{tabular}{' + 'l' * len(shown.columns) + '}', r'\toprule',
             ' & '.join(map(tex, shown.columns)) + r' \\', r'\midrule']
    lines += [' & '.join(tex(value) for value in row) + r' \\' for row in shown.itertuples(index=False, name=None)]
    lines += [r'\bottomrule', r'\end{tabular}']
    (OUTPUT / f'{name}.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    def console(value):
        if not isinstance(value, str):
            return value
        if value.startswith(r'\textbf{\boldmath '):
            value = '*' + value[len(r'\textbf{\boldmath '):-1] + '*'
        return value.replace('$', '').replace(r'\pm', ' ± ').replace(r'^{\dagger}', '†')
    print('\n' + name + '\n' + shown.map(console).to_string(index=False), flush=True)


def utility_statistics():
    frame = pd.read_csv(OUTPUT / 'utility_base_fits.csv', float_precision='round_trip')
    keys = ['dataset', 'strategy', 'prep', 'multiple', 'n_anchors']
    summary = frame.groupby(keys).agg(**{metric + '_' + stat: (metric, stat) for metric in ('acc', 'nmi', 'ari') for stat in ('mean', 'std')}, n_seeds=('seed', 'nunique')).reset_index()
    summary.to_csv(OUTPUT / 'utility_summary.csv', index=False)
    rows = []
    for (name, multiple), group in frame.groupby(['dataset', 'multiple']):
        reference = group[group.strategy.eq('NONPRIVATE')].set_index('seed')
        for strategy, prep in STRATEGIES[1:]:
            candidate = group[group.strategy.eq(strategy) & group.prep.eq(prep)].set_index('seed')
            assert set(reference.index) == set(candidate.index) == set(range(10))
            for metric in ('acc', 'nmi', 'ari'):
                paired = candidate[metric].sort_index() - reference[metric].sort_index()
                test = exact_wilcoxon(paired.to_numpy())
                interval = hodges_lehmann(paired.to_numpy())
                rows.append(dict(dataset=name, multiple=multiple, strategy=strategy, prep=prep, metric=metric,
                                 n_pairs=10, n_nonzero=test['n_nonzero'], reference_mean=reference[metric].mean(),
                                 reference_std=reference[metric].std(), candidate_mean=candidate[metric].mean(),
                                 candidate_std=candidate[metric].std(), mean_paired_difference=paired.mean(),
                                 wilcoxon_statistic=test['statistic'], wilcoxon_p=test['pvalue'], **interval))
    tests = pd.DataFrame(rows)
    tests['holm_p'] = np.nan
    for _, group in tests.groupby(['multiple', 'strategy', 'prep', 'metric']):
        assert len(group) == 8
        tests.loc[group.index, 'holm_p'] = holm(group.wilcoxon_p.to_numpy())
    tests['significant'] = tests.holm_p.lt(.05)
    tests['significant_loss_over_5points'] = tests.significant & tests.metric.eq('acc') & tests.mean_paired_difference.lt(-.05)
    tests.to_csv(OUTPUT / 'utility_10seeds.csv', index=False)
    for multiple, name in [(20, 'T2_utility_20c'), (5, 'T2b_utility_5c')]:
        rows, shown = [], []
        for dataset, group in summary[summary.multiple.eq(multiple)].groupby('dataset'):
            row, display = dict(dataset=dataset), dict(dataset=dataset)
            for strategy, prep in STRATEGIES:
                result = group[group.strategy.eq(strategy) & group.prep.eq(prep)].iloc[0]
                for metric in ('acc', 'nmi', 'ari'):
                    key = strategy + '+' + prep + ' ' + metric.upper()
                    mean, std = result[metric + '_mean'], result[metric + '_std']
                    row[key + '_mean'], row[key + '_std'] = mean, std
                    mark = ''
                    if strategy != 'NONPRIVATE':
                        test = tests[tests.dataset.eq(dataset) & tests.multiple.eq(multiple) & tests.strategy.eq(strategy) & tests.prep.eq(prep) & tests.metric.eq(metric)].iloc[0]
                        row[key + '_holm_p'] = test.holm_p
                        mark = r'^{\dagger}' if test.significant else ''
                    value = f'${mean:.3f}\\pm{std:.3f}{mark}$'
                    display[key] = r'\textbf{\boldmath ' + value + '}' if mean == group[metric + '_mean'].max() else value
            rows.append(row)
            shown.append(display)
        table(name, pd.DataFrame(rows), pd.DataFrame(shown))
    display = tests.copy()
    display['HL difference [95% CI]'] = [f'{r.hl_difference:+.4f} [{r.hl_ci_low:+.4f}, {r.hl_ci_high:+.4f}]' for r in tests.itertuples()]
    table('utility_inference', tests, display[['dataset', 'multiple', 'strategy', 'prep', 'metric', 'n_pairs', 'n_nonzero', 'wilcoxon_p', 'holm_p', 'HL difference [95% CI]']])
    return summary, tests


def capacity_summary():
    raw = pd.read_csv(OUTPUT / 'random_capacity.csv', float_precision='round_trip')
    keys = ['dataset', 'seed', 'multiple', 'n_anchors']
    reference = raw[raw.strategy.eq('NONPRIVATE')][keys + ['update_mean_seconds', 'acc']].rename(columns={'update_mean_seconds': 'matched_retrain_seconds', 'acc': 'nonprivate_acc'})
    raw = raw.drop(columns=['matched_retrain_seconds', 'nonprivate_acc', 'speedup_vs_matched', 'acc_gap_vs_nonprivate'], errors='ignore').merge(reference, on=keys, validate='many_to_one')
    raw['speedup_vs_matched'] = raw.matched_retrain_seconds / raw.update_mean_seconds
    raw['acc_gap_vs_nonprivate'] = raw.acc - raw.nonprivate_acc
    raw.to_csv(OUTPUT / 'random_capacity.csv', index=False)
    metrics = ['acc', 'nmi', 'ari', 'update_mean_seconds', 'anchor_hit_fraction', 'matched_retrain_seconds', 'speedup_vs_matched', 'acc_gap_vs_nonprivate']
    summary = raw.groupby(['dataset', 'strategy', 'prep', 'multiple', 'requested_m', 'n_anchors']).agg(**{metric + '_' + stat: (metric, stat) for metric in metrics for stat in ('mean', 'std')}, n_seeds=('seed', 'nunique'), n_requests=('n_requests', 'sum')).reset_index()
    shown = []
    for row in summary.itertuples():
        result = dict(dataset=row.dataset, strategy=row.strategy + '+' + row.prep, capacity=str(row.multiple) + 'c', m=row.n_anchors)
        for metric in ('acc', 'nmi', 'ari'):
            value = f'${getattr(row, metric+"_mean"):.3f}\\pm{getattr(row, metric+"_std"):.3f}$'
            comparable = summary[summary.dataset.eq(row.dataset) & summary.multiple.eq(row.multiple)]
            result[metric.upper()] = r'\textbf{\boldmath ' + value + '}' if getattr(row, metric + '_mean') == comparable[metric + '_mean'].max() else value
        result['UPDATE (ms)'] = f'${1000*row.update_mean_seconds_mean:.2f}\\pm{1000*row.update_mean_seconds_std:.2f}$'
        result['anchor-hit fraction'] = f'${row.anchor_hit_fraction_mean:.3f}\\pm{row.anchor_hit_fraction_std:.3f}$' if row.strategy == 'RANDOM' else '--'
        result['matched UPDATE (ms)'] = f'${1000*row.matched_retrain_seconds_mean:.2f}\\pm{1000*row.matched_retrain_seconds_std:.2f}$'
        result['ACC gap vs NONPRIVATE (points)'] = f'{100*row.acc_gap_vs_nonprivate_mean:+.2f}'
        shown.append(result)
    table('random_capacity_summary', summary, pd.DataFrame(shown))
    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5))
    fig.suptitle('Base-fit utility and single-request UPDATE cost')
    styles = {('NONPRIVATE', 'PUBLIC'): (PALETTE[0], 's--', 'NONPRIVATE (MATCHED timing)'),
              ('RANDOM', 'DI'): (PALETTE[2], 'o-', 'RANDOM+DI (R-DELETE timing)'),
              ('RANDOM', 'PUBLIC'): (PALETTE[3], '^-', 'RANDOM+PUBLIC (R-DELETE timing)')}
    for column, dataset in enumerate(['MNIST-10k', 'Reuters', 'OutdoorScene']):
        for key, (colour, fmt, name) in styles.items():
            group = summary[summary.dataset.eq(dataset) & summary.strategy.eq(key[0]) & summary.prep.eq(key[1])].sort_values('multiple')
            axes[0, column].errorbar(group.n_anchors, group.acc_mean, yerr=group.acc_std, color=colour, fmt=fmt, label=name, capsize=2, lw=1)
            axes[1, column].errorbar(group.n_anchors, 1000*group.update_mean_seconds_mean, yerr=1000*group.update_mean_seconds_std, color=colour, fmt=fmt, label=name, capsize=2, lw=1)
        capped = summary[summary.dataset.eq(dataset) & summary.requested_m.gt(summary.n_anchors)]
        title = dataset if capped.empty else dataset + f'\n{int(capped.multiple.max())}c capped at m={int(capped.n_anchors.max())}'
        axes[0, column].set(title=title, xlabel='Actual anchor count m (anchors)', ylabel='ACC (fraction)')
        axes[1, column].set(xlabel='Actual anchor count m (anchors)', ylabel='Single-request UPDATE (ms)', yscale='log')
        for axis in axes[:, column]:
            axis.grid(alpha=.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, -.045), ncol=3, fontsize=8)
    fig.tight_layout()
    for extension in ('png', 'pdf'):
        fig.savefig(OUTPUT / f'random_capacity.{extension}', dpi=220, bbox_inches='tight')
    plt.close(fig)
    return summary


def task_c():
    summaries = []
    def emit(name, frame, source, printed=None):
        frame.to_csv(OUTPUT / f'taskC_{name}.csv', index=False)
        view = frame if printed is None else printed
        text = '\n' + name + ' (source: ' + source + '; no new fits)\n' + view.to_string(index=False)
        print(text, flush=True)
        summaries.append(text)
    sensitivity = pd.read_csv(OLD / 'sensitivity.csv')
    sensitivity['single_update_ms'] = 1000*sensitivity.single_update_mean_seconds
    sens = sensitivity.groupby(['dataset', 'strategy', 'prep', 'multiple', 'n_anchors', 'k', 'dim']).agg(acc_mean=('acc', 'mean'), acc_std=('acc', 'std'), nmi_mean=('nmi', 'mean'), ari_mean=('ari', 'mean'), single_update_mean_ms=('single_update_ms', 'mean'), n_seeds=('seed', 'nunique')).reset_index()
    emit('sensitivity', sens, 'results/v6/sensitivity.csv')
    streams = pd.read_csv(OLD / 'stream_v6.csv')
    cumulative = streams.groupby(['dataset', 'seed', 'method']).agg(measured_requests=('request', 'size'), measured_total_seconds=('update_seconds', 'sum')).reset_index()
    emit('stream_cumulative_by_seed', cumulative, 'results/v6/stream_v6.csv')
    records = []
    for (dataset, method), group in streams.groupby(['dataset', 'method']):
        totals = cumulative[cumulative.dataset.eq(dataset) & cumulative.method.eq(method)].measured_total_seconds
        requests = np.sort(group.request.unique())
        records.append(dict(dataset=dataset, method=method, n_seeds=group.seed.nunique(), measured_requests_per_seed=len(requests), timing_stride=int(np.gcd.reduce(np.diff(requests))), mean_update_ms=1000*group.update_seconds.mean(), **{f'p{q}_update_ms': 1000*group.update_seconds.quantile(q/100) for q in (50,90,95,99)}, cumulative_measured_mean_seconds=totals.mean(), cumulative_measured_std_seconds=totals.std()))
    emit('stream_latency', pd.DataFrame(records), 'results/v6/stream_v6.csv; MATCHED is measured every 10th request, without extrapolation')
    exact = pd.read_csv(OLD / 'exactness.csv')
    audits = exact[exact.study.eq('stream')].copy()
    audits.to_csv(OUTPUT / 'taskC_stream_audits_by_seed.csv', index=False)
    checkpoints = audits.groupby(['dataset', 'strategy', 'prep', 'request']).agg(n_audits=('passed', 'size'), passed=('passed', 'sum'), max_abs_diff=('max_abs_diff', 'max'), labels_identical=('labels_identical', 'all')).reset_index()
    emit('stream_checkpoints', checkpoints, 'results/v6/exactness.csv')
    scaling = pd.read_csv(OLD / 'scaling_v6.csv')
    rows = []
    for key, group in scaling.groupby(['dataset', 'strategy', 'method', 'request_type']):
        for mode, column in [('UPDATE', 'update_seconds'), ('UPDATE+LABEL', 'seconds')]:
            means = group.groupby('n_train')[column].mean()
            medians = group.groupby(['n_train', 'seed'])[column].median().groupby('n_train').median()
            rows.append(dict(zip(['dataset', 'strategy', 'method', 'request_type'], key)) | dict(timing_mode=mode, mean_slope=np.polyfit(np.log(means.index), np.log(means.values), 1)[0], median_slope=np.polyfit(np.log(medians.index), np.log(medians.values), 1)[0]))
    slopes = pd.DataFrame(rows)
    original = pd.read_csv(OLD / 'scaling_slopes.csv')
    keys = ['dataset', 'strategy', 'method', 'request_type', 'timing_mode']
    check = slopes.merge(original, on=keys, validate='one_to_one', suffixes=('', '_v6'))
    assert len(check) == len(slopes) == len(original)
    np.testing.assert_allclose(check.mean_slope, check.mean_slope_v6, atol=1e-10, rtol=0)
    np.testing.assert_allclose(check.median_slope, check.median_slope_v6, atol=1e-10, rtol=0)
    printed = slopes[slopes.timing_mode.eq('UPDATE') & slopes.request_type.isin(['single', 'batch_5pct'])]
    emit('scaling_slopes', slopes, 'results/v6/scaling_v6.csv; all slopes in CSV, single/5% UPDATE below', printed)
    correlation = pd.read_csv(OLD / 'capacity_law_correlation.csv')
    emit('capacity_law', correlation, 'results/v6/capacity_law_correlation.csv')
    (OUTPUT / 'taskC_summaries.txt').write_text('\n'.join(summaries) + '\n', encoding='utf-8')


def run_report(manifest):
    summary, tests = utility_statistics()
    capacity = capacity_summary()
    task_c()
    headline = tests[tests.multiple.eq(20) & tests.metric.eq('acc')]
    findings = []
    for (strategy, prep), group in headline.groupby(['strategy', 'prep']):
        losses = group[group.significant_loss_over_5points].dataset.tolist()
        findings.append(f'{strategy}+{prep}: macro ACC paired difference {100*group.mean_paired_difference.mean():+.3f} points; significant losses exceeding five points on {len(losses)}/8 datasets ({", ".join(losses) or "none"}).')
    readme = f'''# mvunlearn v6.1 utility and capacity top-up

Task A uses ten paired seeds (0-9) on all eight datasets. The 480 existing v6 base fits are reused unchanged; 160 fits add seeds 5-9 on the four large datasets. No attacks, shadows, MATLAB runs, installs or network access. All fitting, preprocessing, anchor caps, fixed spectral comparison seeds and the private RANDOM selection/replacement services use unchanged v6 code. Large datasets retain anchor n_init=3 despite the increased seed count; small datasets retain n_init=10. MVAG spectral n_init=3, k=5, DI dimension cap=50. PUBLIC anchors/alignment stay frozen within each dataset/seed/capacity. New output destinations do not enter the private stream identifier. Master SHA-256 only: `{manifest['master_seed_sha256']}`.

The original v1-v6 files are protected by preservation.json. New caches live under ignored jobs/. Existing v6 contexts/models are read only. The reproduction test reruns Handwritten seed 0 for all four strategies and both capacities, requiring identical labels and bit-identical recomputed ACC/NMI/ARI. Aggregate CSV serialization can differ by a final floating-point digit; inference rounds paired metric differences to 12 decimals before ranking.

Utility: [T2 20c](T2_utility_20c.csv), [T2b 5c](T2b_utility_5c.csv), matching booktabs .tex files, [all contrasts](utility_10seeds.csv), and [640 base-fit rows](utility_base_fits.csv). Means and sample standard deviations use ten seeds. Dagger marks two-sided exact Wilcoxon Holm p<.05 versus NONPRIVATE; bold marks the best mean for that metric/dataset. Three contrasts are reported for each of ACC/NMI/ARI and each capacity. Holm families contain the eight datasets, separately for contrast, metric and capacity.

Inference exhaustively enumerates all sign assignments of nonzero paired differences (Wilcox zero convention), using average ranks for ties. It does not use SciPy's no-ties exact shortcut when ties are present. The Hodges-Lehmann estimate is the median of all n(n+1)/2 Walsh averages, including diagonal pairs. Its two-sided 95% interval is the closed hull of the full exact signed-rank test acceptance set, evaluated at every Walsh breakpoint and intervening interval. These are unadjusted 95% location intervals, conservative for discrete tests; the p-values receive Holm correction. Signed-rank location interpretation assumes independent seed pairs and a symmetric paired-difference distribution. SciPy has no one-sample HL interval API here: unit tests compare the Walsh median to scipy.stats.scoreatpercentile and independently invert scipy.stats.wilcoxon with exhaustive PermutationMethod, including ties/zeros.

Task B: [per-seed capacity results](random_capacity.csv), [summary](random_capacity_summary.csv), booktabs table, and [figure PDF](random_capacity.pdf)/[PNG](random_capacity.png). All cells use ten seeds and independent requests, with 50 single requests per seed using the unchanged v6_main_singles public request stream. RANDOM uses R-DELETE; NONPRIVATE uses the unchanged matched-retrain initialisation at the same actual capacity. The private replacement scope matches v6 single requests. UPDATE excludes LABEL, preprocessing, cache restoration, attacks and audits; Numba is warmed outside timers. Latency is the mean of 50 requests per seed, then mean/sample SD across seeds. Anchor-hit fractions use those independent requests; exact indices/private seeds are not released. Error bars in both figure panels are seed SD, not confidence intervals. The x-axis is actual capped m. Nominal 20c/40c/80c can approach or coincide under caps; requested and actual capacities are recorded. Anchor draws are not nested across capacities: they retain v6's capacity-keyed private streams. Matched latency and paired ACC gaps are included on every per-seed row.

At 20c, the updated ACC contrasts are:

{chr(10).join('- '+finding for finding in findings)}

Budget reductions: {manifest.get('reductions', [])}. The optional 80c forecast uses measured 20c/40c cell costs, capacity-adjusted log-scaling exponents clipped to [1,3], a 30% margin and a ten-minute final-check reserve. Budget accounting includes a conservative ten-minute preflight allowance before the preservation snapshot directory was created; measured runner stage durations are in run_manifest.json.

Task C contains no new fits. [Readable summaries](taskC_summaries.txt) re-emit the existing v6 sensitivity grid (its two-dataset budget reduction retained), stream latency quantiles and per-seed cumulative measured time, every stream checkpoint audit, scaling exponents and capacity-law correlation. Stream MATCHED timings cover every tenth request and are never extrapolated. Scaling slopes are recomputed from scaling_v6.csv and checked against its saved slope table. All Task C CSVs identify their source in the printed summaries.
'''
    (OUTPUT / 'README.md').write_text(readme, encoding='utf-8')
