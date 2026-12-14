"""Recompute the frozen depth fit and summarize the new diagnosis and timing rows."""
import argparse
import sys

from protection import OUTPUT, ROOT

if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import linregress, spearmanr

from measure import CHECKPOINTS
from mvunlearn.v8.history import slopes


STREAM = ROOT/'results/v8/E3/E3c_stream.csv'
GROUP = ['dataset','method','implementation','hit']


def gather(pattern, directory=CHECKPOINTS):
    return pd.concat([pd.read_csv(path) for path in sorted(directory.glob(pattern))], ignore_index=True)


def write(frame, filename):
    frame.to_csv(OUTPUT/filename, index=False)


def frozen_depth(raw):
    rows = []
    compactions = []
    for (dataset, version, seed), group in raw.query('method == "RANDOM"').groupby(['dataset','implementation','seed']):
        depth = 0
        for row in group.sort_values('position').itertuples():
            if row.hit:
                rows.append(dict(dataset=dataset, implementation=version, seed=seed, position=row.position,
                                 n_retained=row.n_retained, hits_since_compaction=depth, update_ms=row.update_ms))
                depth += 1
            if row.compaction_seconds > 0:
                compactions.append(dict(dataset=dataset, implementation=version, seed=seed, position=row.position,
                                        hits_since_compaction=depth, compaction_ms=1000*row.compaction_seconds))
                depth = 0
    hits = pd.DataFrame(rows)
    fits = []
    for (dataset, version), group in hits.groupby(['dataset','implementation']):
        depth = linregress(group.hits_since_compaction, group.update_ms)
        position = linregress(group.position, group.update_ms)
        fits.append(dict(dataset=dataset, implementation=version, n_hits=len(group), intercept_ms=depth.intercept,
                         ms_per_level=depth.slope, r2_depth=depth.rvalue**2, r2_position=position.rvalue**2))
    return hits, pd.DataFrame(fits), pd.DataFrame(compactions)


def calibration(fits, costs):
    views_and_n = costs.groupby('dataset')[['n_views','base_rows_per_view']].first()
    rows = []
    for dataset, cell in costs.query('implementation == "v8"').groupby('dataset'):
        n, views = views_and_n.loc[dataset,['base_rows_per_view','n_views']]
        sizes = cell.rows.to_numpy()*cell.n_views.to_numpy()
        matrix = np.column_stack((sizes, sizes*cell.patch_depth))
        coef, _ = nnls(matrix, cell.compaction_ms.to_numpy())
        fit = fits.query('dataset == @dataset and implementation == "v8"').iloc[0]
        residual = cell.compaction_ms - matrix @ coef
        r2 = 1-(residual**2).sum()/((cell.compaction_ms-cell.compaction_ms.mean())**2).sum()
        rows.append(dict(dataset=dataset, extra_gather_ms_per_retained_row_view_level=fit.ms_per_level/(n*views),
                         compact_ms_per_original_row_view=coef[0], compact_ms_per_original_row_view_level=coef[1],
                         compaction_ms_at_zero_depth=n*views*coef[0], compaction_ms_per_level=n*views*coef[1],
                         compaction_fit_r2=r2, n_compaction_benchmarks=len(cell), n_original=n, n_views=views))
    frame = pd.DataFrame(rows)
    names = ['extra_gather_ms_per_retained_row_view_level','compact_ms_per_original_row_view',
             'compact_ms_per_original_row_view_level']
    return pd.concat([frame, pd.DataFrame([dict(dataset='pooled', **frame[names].mean().to_dict())])], ignore_index=True)


def summarize_profile():
    files = list(CHECKPOINTS.glob('*_profile_1.ok'))
    if len(files) != 8:
        raise AssertionError('Expected 8 validated profile runs')
    raw = pd.read_csv(STREAM)
    hits, fits, compactions = frozen_depth(raw)
    write(hits, 'frozen_hit_depth.csv')
    write(fits, 'frozen_depth_fit.csv')
    write(compactions, 'frozen_depth_compactions.csv')
    write(gather('*_profile_1_profile.csv'), 'profile_tables.csv')
    write(gather('*_profile_1_containers.csv'), 'container_sizes.csv')
    if any(CHECKPOINTS.glob('*_profile_1_ambient.csv')):
        write(gather('*_profile_1_ambient.csv'), 'public_ambient_probes.csv')
    requests = gather('*_profile_1_requests.csv')
    if len(requests) != 16000:
        raise AssertionError('Unexpected profile request count')
    write(requests, 'profile_requests.csv')
    costs = gather('*_profile_1_compactions.csv')
    write(costs, 'compaction_costs.csv')
    write(calibration(fits,costs), 'rental_calibration.csv')

    measured = requests.query('method == "RANDOM" and hit')
    hit_records = []
    for (dataset,version), cell in measured.groupby(['dataset','implementation']):
        interiors = cell[cell.profile_window.isna()]
        for label in ('first_10_hits','last_10_hits'):
            window = cell.loc[cell.profile_window.eq(label)]
            if len(window) != 10:
                raise AssertionError('A hit profile window lacks 10 requests')
            hit_records.append(dict(dataset=dataset, implementation=version, window=label, n=len(window),
                                    **window[['overlay_depth_before','patch_depth_before','gather_ms','gather_rows',
                                              'update_ms','affected_rows','view_rows_recomputed','sampler_draws',
                                              'sampler_ms','n_retained']].mean().to_dict()))
        trend = spearmanr(cell.position,cell.affected_rows)
        normalized = spearmanr(cell.position,cell.affected_rows/cell.n_retained)
        gather_fit = linregress(interiors.patch_depth_before, interiors.gather_ms)
        hit_records.append(dict(dataset=dataset, implementation=version, window='all_hits', n=len(cell),
                                affected_rows_position_spearman_r=trend.statistic, affected_rows_position_p=trend.pvalue,
                                affected_fraction_position_spearman_r=normalized.statistic, affected_fraction_position_p=normalized.pvalue,
                                gather_fit_n=len(interiors), gather_ms_per_level=gather_fit.slope,
                                gather_fit_r2=gather_fit.rvalue**2))
    write(pd.DataFrame(hit_records), 'random_hit_windows.csv')
    request_key = ['dataset','method','implementation','seed','position']
    frozen_times = raw[request_key+['update_ms']].rename(columns={'update_ms':'frozen_update_ms'})
    public_all = requests.loc[requests.method.eq('PUBLIC')].merge(frozen_times, on=request_key, validate='one_to_one')
    fields = ['fusion_iterations','eigen_calls','lloyd_iterations_all_starts']
    paired = public_all.pivot(index=['dataset','position'], columns='implementation', values=fields)
    counts_equal = pd.DataFrame({name:paired[name]['v7']==paired[name]['v8'] for name in fields}).groupby('dataset').agg(['sum','size'])
    counts_equal.columns = ['_'.join(column) for column in counts_equal.columns]
    write(counts_equal.reset_index(), 'public_operation_counts.csv')
    public = public_all.loc[public_all.profile_window.notna()]
    keys = ['dataset','implementation','profile_window']
    means = ['update_ms','frozen_update_ms','cpu_ms','gather_ms','fork_ms','dispatcher_features_ms',
             'dispatcher_file_read_ms','dispatcher_file_reads','compaction_check_ms','fusion_ms',
             'fusion_iterations','spectral_kmeans_ms','spectral_kmeans_iterations','lloyd_iterations_total',
             'eigen_ms','gc_ms', 'eigen_calls']
    result = public.groupby(keys)[means].mean().reset_index()
    counts = public.groupby(keys).agg(n=('position','size'), gc_gen0=('gc_collections_gen0','sum'),
                                     gc_gen1=('gc_collections_gen1','sum'),gc_gen2=('gc_collections_gen2','sum')).reset_index()
    write(result.merge(counts, on=keys, validate='one_to_one'), 'public_miss_windows.csv')


def summarize_fixed():
    fixed = gather('*_fixed_1_timings.csv')
    if len(fixed) != 12000 or len(fixed.groupby(['dataset','method','seed'])) != 6:
        raise AssertionError('Unexpected fixed stream coverage')
    write(fixed, 'stream_v8_2.csv')
    raw = pd.read_csv(STREAM).query('method in ["PUBLIC","RANDOM"]')
    combined = pd.concat([raw,fixed], ignore_index=True)
    history = slopes(combined)
    quartiles = []
    for keys, group in combined.groupby(GROUP):
        early = group.loc[group.position.le(500),'update_ms']
        late = group.loc[group.position.gt(1500),'update_ms']
        quartiles.append(dict(zip(GROUP,keys), first_quartile_n=len(early), last_quartile_n=len(late),
                              first_quartile_ms=early.mean(),last_quartile_ms=late.mean(),
                              quartile_drift_pct=100*(late.mean()/early.mean()-1),
                              mean_active_depth=group.overlay_depth.mean(),median_active_depth=group.overlay_depth.median(),
                              p95_active_depth=group.overlay_depth.quantile(.95), max_active_depth=group.overlay_depth.max(),
                              median_pre_update_depth=group.overlay_depth_before.median(),
                              p95_pre_update_depth=group.overlay_depth_before.quantile(.95),
                              compaction_events=int(group.compaction_seconds.gt(0).sum()),
                              compaction_total_ms=1000*group.compaction_seconds.sum()))
    write(history.merge(pd.DataFrame(quartiles), on=GROUP,validate='one_to_one'), 'history_v8_2.csv')
    code = ROOT/'v8_2/fix.py'
    diff = ['diff --git a/v8_2/fix.py b/v8_2/fix.py', 'new file mode 100644', '--- /dev/null', '+++ b/v8_2/fix.py']
    lines = code.read_text(encoding='utf-8').splitlines()
    diff.append(f'@@ -0,0 +1,{len(lines)} @@')
    diff.extend('+'+line for line in lines)
    (OUTPUT/'fix.diff').write_text('\n'.join(diff)+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('profile','fix'))
    args = parser.parse_args()
    (summarize_profile if args.phase=='profile' else summarize_fixed)()
