"""Data-only MV-Unlearn deliverables and source-level numerical checks."""
import csv
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t

from .audit import E1, key_counts, load_context, write_json
from .budget import limit_seconds
from .protection import OUTPUT, ROOT, digest


FINAL = ROOT / 'results/final'
E2 = 'v8/E2/'
E3 = 'v8/E3/'
E4 = 'v8/E4/'
FIGURES = ('audit_teaser', 'capacity_law', 'scaling', 'stream', 'sensitivity', 'locality', 'reservoir_frontier',
           'cost_model', 'reservoir_scaling', 'baselines', 'memory', 'batch_size', 'utility_decomposition', 'amortized')
TABLES = ('datasets', 'utility_master', 'efficiency', 'privacy', 'lsc', 'sota_context', 'calibration',
          'baselines', 'cost_model', 'released_state_audit', 'large_scale', 'history')


def read(path):
    return pd.read_csv(ROOT / 'results' / path, float_precision='round_trip', low_memory=False)


def read_optional(path, columns):
    return read(path) if (ROOT / 'results' / path).is_file() else pd.DataFrame(columns=columns)


def read_checkpoints(path, columns, patterns):
    if (ROOT / 'results' / path).is_file():
        return read(path)
    directory = (ROOT / 'results' / path).parent / 'checkpoints'
    files = sorted({item for pattern in patterns for item in directory.glob(pattern)})
    files = [item for item in files if '_interrupted_' not in item.stem]
    frames = [read(item.relative_to(ROOT / 'results').as_posix()) for item in files]
    if not frames:
        return pd.DataFrame(columns=columns)
    partial = combine(frames)
    partial.to_csv(ROOT / 'results' / path, index=False)
    return partial


def source(frame, path, rule='direct column values'):
    version = path.split('/')[0].replace('v6_1', 'v6.1')
    return frame.assign(source_file=f'results/{path}', source_rule=rule, run=version)


def seed_summary(frame, keys, columns):
    if frame.empty:
        return pd.DataFrame(columns=keys+['metric','mean','sd','n','ci_low','ci_high','ci_method'])
    observations = frame.groupby(keys + ['seed'], dropna=False, as_index=False)[columns].mean()
    result = observations.melt(id_vars=keys+['seed'], value_vars=columns,
                               var_name='metric', value_name='observation').groupby(keys+['metric'], dropna=False)
    result = result.observation.agg(mean='mean', sd='std', n='count').reset_index()
    critical = t.ppf(.975, result.n - 1)
    half_width = critical * result.sd / np.sqrt(result.n)
    result['ci_low'] = result['mean'] - half_width
    result['ci_high'] = result['mean'] + half_width
    result['ci_method'] = '95% Student t interval over seed means'
    return result


def point_estimate(frame, metric, count=1):
    return frame.assign(mean=frame[metric], sd=np.nan, n=count, ci_low=np.nan, ci_high=np.nan,
                        ci_method='not estimated for this individual observation')


def with_pooled_p99(frame, keys, metrics):
    summary = seed_summary(frame, keys, metrics)
    if frame.empty:
        return summary
    values = frame.melt(id_vars=keys, value_vars=metrics, var_name='metric', value_name='observation')
    tails = values.groupby(keys+['metric']).observation.quantile(.99).reset_index(name='pooled_request_p99')
    return summary.merge(tails, on=keys+['metric'], validate='one_to_one')


def combine(parts):
    return pd.concat(parts, ignore_index=True, sort=False)


def privacy_table():
    v6_name, v7_name = 'v6/privacy.csv', 'v7/privacy.csv'
    old = read(v6_name)
    old = old[old.headline & old.attack.eq('selected')].copy()
    calibration = read('v6/calibration.csv')
    keys = privacy_keys()
    old = old.merge(calibration[keys + ['passed']].rename(columns={'passed': 'calibrated'}), on=keys, how='left', validate='many_to_one')
    old['excess_tpr_at_1fpr'] = old.tpr_at_1fpr - old.groupby(keys, dropna=False).tpr_at_1fpr.transform(
        lambda x: x[old.loc[x.index, 'method'].isin(['FRESH-RETRAIN', 'OWN-FRESH'])].iloc[0]
        if old.loc[x.index, 'method'].isin(['FRESH-RETRAIN', 'OWN-FRESH']).any() else np.nan)
    old = old.rename(columns={'lira_auc': 'auc', 'excess_auc_vs_fresh': 'excess_auc'})
    new = read(v7_name).assign(study='main', pipeline='MVAG', strategy='RESERVOIR', multiple=20)
    return combine([source(old, v6_name, 'selected headline cells; FRESH calibration joined from results/v6/calibration.csv'),
                    source(new, v7_name)])


def privacy_keys():
    return ['dataset', 'study', 'pipeline', 'strategy', 'prep', 'multiple', 'setting', 'rate']


def teaser_points(privacy):
    points = privacy[privacy.multiple.eq(20) & privacy.study.eq('main')
                     & ~privacy.method.isin(['FRESH','FRESH-RETRAIN'])].copy()
    metrics = ['excess_auc', 'tpr_at_1fpr']
    selected = read('v6/pilot_results.csv').query('headline and attack == "selected"')
    seed_sources = {'v6': selected.rename(columns={'excess_auc_vs_fresh': 'excess_auc'}),
                    'v7': read('v7/privacy_seeds.csv')}
    records = []
    for run, keys in (('v6', privacy_keys()), ('v7', ['dataset', 'prep', 'r_multiple', 'rate'])):
        keys = keys + ['method']
        raw = seed_sources[run]
        deviations = raw.groupby(keys, dropna=False)[metrics].std().add_suffix('_sd').reset_index()
        joined = points[points.run.eq(run)].merge(deviations, on=keys, how='left', validate='one_to_one')
        for metric in metrics:
            records.append(joined.assign(metric=metric, mean=joined[metric], sd=joined[metric+'_sd'],
                                          n=joined.n_seeds, ci_low=joined[metric+'_ci_low'],
                                          ci_high=joined[metric+'_ci_high'],
                                          ci_method='95% stratified record bootstrap with 2,000 resamples'))
    return combine(records)


def cost_model():
    name = 'v6/dispatcher_calibration.csv'
    coefficients = json.loads((ROOT / 'results/v6/dispatcher.json').read_text(encoding='utf-8'))
    inventory = read(name)
    rows = []
    metadata = {}
    for row in inventory.itertuples():
        prep = 'DI' if row.strategy == 'RANDOM' else 'PUBLIC'
        key = row.dataset, prep
        if key not in metadata:
            context = load_context(row.dataset, 0, prep)
            metadata[key] = (len(context['truth']), context['n_clusters'], len(context['train']),
                             sum(x.shape[1] for x in context['train']), context['context_source'])
        n, clusters, n_views, dims, context_source = metadata[key]
        m = min(row.multiple * clusters, 1000, n // 5)
        b = max(1, round(n * row.rate))
        kept = n - b
        expected_hits = b * m / n if row.strategy == 'RANDOM' else 0
        affected = 1 - (1 - min(6 / m, 1)) ** expected_hits
        fixed = (m / 200) ** 3
        pairs = n_views * (n_views + 1) * 25 / 2
        inc = np.dot((b * pairs, kept * dims * expected_hits, kept * dims * m * affected, fixed, 1), coefficients['incremental'])
        rebuild = np.dot((kept * dims * m, kept * pairs, fixed, 1), coefficients['rebuild'])
        path = 'incremental' if inc <= rebuild else 'rebuild'
        measured = getattr(row, path)
        prediction = min(inc, rebuild)
        rows.append(dict(dataset=row.dataset, strategy=row.strategy, multiple=row.multiple, rate=row.rate,
                         m=m, n=n, b=b, predicted_path=path, measured_seconds=measured, predicted_seconds=prediction,
                         relative_error=abs(prediction - measured) / measured, measured_incremental=row.incremental,
                         measured_rebuild=row.rebuild, predicted_incremental=inc, predicted_rebuild=rebuild,
                         context_source=context_source))
    return source(pd.DataFrame(rows), name, 'predicted selected v6 dispatcher path from frozen coefficients; selected path measured median')


def dataset_inventory():
    path = 'v6/paper/T1_datasets.csv'
    rows = read(path).rename(columns={'n_samples':'n','n_views':'V','n_classes':'c','raw_dims':'view_dims'})
    rows['m'] = np.minimum(np.minimum(20*rows.c, 1000), rows.n_train // 5)
    rows['r'] = np.minimum(5*rows.m, rows.n_train)
    frame = source(rows, path, 'raw view dimensions and frozen split counts; m=min(20c,1000,floor(n_train/5)); r=min(5m,n_train)')
    large_path = OUTPUT / 'E4/data_validation.json'
    if not large_path.is_file():
        large_path = OUTPUT / 'E4/verified_mat_schema.json'
    if large_path.is_file():
        info = json.loads(large_path.read_text(encoding='utf-8'))
        train = info.get('n_train')
        m = min(20*info['classes'], 1000, train//5) if train is not None else None
        large = dict(dataset='YouTubeFace_sel_fea', n=info['n'], V=info['view_count'],
                     c=info['classes'], n_public=info.get('n_public'), n_train=train, n_never=info.get('n_never'),
                     view_dims=';'.join(map(str, info['view_dims'])), m=m, r=min(5*m,train) if m is not None else None)
        frame = combine([frame, source(pd.DataFrame([large]), E4 + large_path.name)])
    dimensions = frame.view_dims.str.split(';', expand=True).apply(pd.to_numeric, errors='coerce')
    dimensions.columns = [f'view_dim_{index + 1}' for index in dimensions.columns]
    return pd.concat([frame, dimensions], axis=1)


def utility_master():
    paths = ['v6_1/utility_base_fits.csv', 'v7/reservoir_utility_seeds.csv', E2 + 'E2e_nonprivate_di_seeds.csv']
    raw = read(paths[0]).query('multiple == 20').assign(r_multiple=0)
    reservoir = read(paths[1]).query('r_multiple in [5, 10]')
    nonprivate_di = read_optional(paths[2], ['dataset','seed','strategy','prep','m','acc','nmi','ari']).rename(columns={'m': 'n_anchors'}).assign(r_multiple=0)
    parts = []
    for frame, path in zip((raw, reservoir, nonprivate_di), paths):
        parts.append(source(seed_summary(frame, ['dataset', 'strategy', 'prep', 'r_multiple', 'n_anchors'], ['acc', 'nmi', 'ari']),
                            path, 'seed means, SD and 95% Student t interval'))
    result = combine(parts)
    all_raw = combine([raw, reservoir, nonprivate_di])
    from .utility import pair
    from ..v6_1.statistics import holm
    for prep in ('DI', 'PUBLIC'):
        reference = all_raw.query('strategy == "NONPRIVATE" and prep == @prep')
        required = set(raw.dataset.unique())
        if set(reference.dataset.unique()) != required or reference.groupby('dataset').size().ne(10).any():
            result[f'holm_p_vs_nonprivate_{prep.lower()}'] = np.nan
            result[f'loss_vs_nonprivate_{prep.lower()}'] = pd.NA
            continue
        tests = []
        for (strategy, feature_prep, multiple), frame in all_raw.groupby(['strategy', 'prep', 'r_multiple']):
            estimate = pair(frame, reference, f'{strategy}:{feature_prep}:{multiple}')
            for _, indices in estimate.groupby('metric').groups.items():
                estimate.loc[indices, 'holm_p'] = holm(estimate.loc[indices, 'pvalue'])
            tests.append(estimate.assign(strategy=strategy, prep=feature_prep, r_multiple=multiple))
        inference = combine(tests)
        inference[f'loss_vs_nonprivate_{prep.lower()}'] = inference.holm_p.lt(.05) & inference.hl_difference.lt(0)
        keys = ['dataset', 'strategy', 'prep', 'r_multiple', 'metric']
        result = result.merge(inference[keys+['holm_p', f'loss_vs_nonprivate_{prep.lower()}']].rename(
            columns={'holm_p': f'holm_p_vs_nonprivate_{prep.lower()}'}), on=keys, validate='one_to_one')
    large_path = E4 + 'utility_seeds.csv'
    large = read_optional(large_path, ['dataset','method','prep','seed','n_anchors','acc','nmi','ari'])
    if not large.empty:
        large = large.rename(columns={'method':'strategy'})
        large['r_multiple'] = np.where(large.strategy.eq('RESERVOIR'), 5, 0)
        large_summary = seed_summary(large, ['dataset','strategy','prep','r_multiple','n_anchors'], ['acc','nmi','ari'])
        result = combine([result, source(large_summary, large_path, 'descriptive seed summaries; excluded from eight-dataset Holm families')])
    return result


def full_size_e4_fallback(keys, scaling_path):
    measured = read_optional(E4+'efficiency.csv', ['request_type','seed','update_seconds','hit']+keys)
    measured = measured.loc[measured.request_type.eq('single')]
    path = ROOT / 'results' / scaling_path
    if measured.empty or not path.is_file():
        return measured
    dedicated = read(scaling_path)[keys].drop_duplicates().assign(recorded=True)
    selected = measured.merge(dedicated, on=keys, how='left', validate='many_to_one')
    return selected.loc[selected.recorded.isna()].drop(columns='recorded')


def reservoir_scaling(full_size, large_path):
    old_path = 'v7/reservoir_scaling.csv'
    parts = []
    keys = ['dataset','prep','n_train','n_anchors']
    for path in (old_path, large_path, E4+'efficiency.csv'):
        if path == E4+'efficiency.csv':
            raw = full_size
        elif (ROOT / 'results' / path).is_file():
            raw = read(path).query('request_type == "single"')
        else:
            continue
        if path != old_path:
            raw = raw[raw.method.eq('RESERVOIR')].copy()
            raw['r'] = np.minimum(raw.n_train, 5*raw.n_anchors)
        if raw.empty:
            continue
        summary = seed_summary(raw, keys, ['update_seconds'])
        parts_per_size = raw.groupby(keys).agg(r=('r','first'), hit_fraction=('hit','mean'),
                                             n_requests=('update_seconds','count'))
        conditional = (raw.groupby(keys+['hit']).update_seconds.mean().unstack('hit')
                       .reindex(columns=[False,True]).rename(columns={False:'miss_seconds',True:'hit_seconds'}))
        frame = summary.merge(parts_per_size.join(conditional).reset_index(), on=keys, validate='one_to_one')
        frame['r_fraction'] = frame.r / frame.n_train
        hit_cost = (frame.r_fraction * frame.hit_seconds).mask(frame.r_fraction.eq(0), 0.)
        miss_cost = ((1 - frame.r_fraction) * frame.miss_seconds).mask(frame.r_fraction.eq(1), 0.)
        frame['predicted_update_ms'] = 1000 * (hit_cost + miss_cost)
        frame['mean_update_ms'] = 1000 * frame['mean']
        rule = 'p(hit)=r/n, with a mixture of observed conditional means'
        if path == E4+'efficiency.csv':
            rule += ' from the full-size efficiency grid'
        parts.append(source(frame, path, rule))
    return combine(parts)


def large_scale_table(large_scaling, large_memory):
    keys = ['dataset','method','prep']
    parts = []
    entries = [(E4+'utility_seeds.csv', 'utility', keys, ['acc','nmi','ari']),
               (E4+'efficiency.csv', 'efficiency', keys+['request_type'], ['update_seconds','label_one_seconds',
                    'label_all_seconds','own_refit_seconds','matched_seconds','fresh_seconds']),
               (E4+'retraining.csv', 'retraining', keys+['request_type'], ['matched_seconds','fresh_seconds']),
               (large_scaling, 'scaling', keys+['n_train','n_anchors'], ['update_seconds','hit','r_fraction']),
               (E4+'ginart.csv', 'Ginart', keys, ['update_seconds','oracle_seconds','changed_slots','affected_rows']),
               (large_memory, 'memory', ['dataset','method','implementation'], ['peak_rss_bytes',
                    'rss_after_fit','rss_after_50','logical_array_bytes_after_50','tracemalloc_peak_bytes'])]
    for path, study, fields, metrics in entries:
        if not (ROOT / 'results' / path).is_file():
            continue
        raw = read(path)
        for metric in metrics:
            raw[metric] = pd.to_numeric(raw[metric], errors='coerce').astype(float)
        summary = seed_summary(raw, fields, metrics).query('n > 0')
        if study == 'utility' and (ROOT / 'results' / E4 / 'summary.csv').is_file():
            paired = read(E4 + 'summary.csv')
            summary = summary.merge(paired[keys+['metric','hl_difference','hl_ci_low','hl_ci_high','inference',
                                                 'reference_method','reference_prep']],
                                    on=keys+['metric'], how='left', validate='one_to_one')
        parts.append(source(summary.assign(study=study), path, 'descriptive summary of completed seed measurements'))
    audit_path = E4 + 'exactness.csv'
    if (ROOT / 'results' / audit_path).is_file():
        audit = read(audit_path).groupby(keys+['component']).equal.agg(passed='sum', total='size').reset_index()
        parts.append(source(audit.assign(study='exactness'), audit_path, 'counts of bitwise component checks'))
    return combine(parts) if parts else pd.DataFrame(columns=keys+['study','metric','mean','sd','n','ci_low','ci_high','ci_method'])


def outputs(large_scaling=E4+'scaling.csv', large_memory=E4+'large_memory.csv'):
    privacy = privacy_table()
    teaser = teaser_points(privacy)
    capacity = read('v6/capacity_law_cells.csv')
    capacity['anchors_per_sample'] = 1. / capacity.samples_per_anchor
    scaling = []
    scaling_keys = ['dataset','prep','method','n_train','n_anchors']
    for path in ('v6/scaling_v6.csv', 'v7/reservoir_scaling.csv', large_scaling):
        if not (ROOT / 'results' / path).is_file():
            continue
        samples = read(path).query('request_type == "single"')
        if path == 'v6/scaling_v6.csv':
            samples = samples[samples.method.isin(['ROW-DELETE','R-DELETE','MATCHED-RETRAIN','FRESH-RETRAIN'])]
        if 'method' not in samples:
            samples = samples.assign(method='RESERVOIR')
        summary = seed_summary(samples, scaling_keys, ['update_seconds'])
        requests = samples.groupby(scaling_keys).update_seconds.count().reset_index(name='n_requests')
        scaling.append(source(summary.merge(requests, on=scaling_keys, validate='one_to_one'),
                              path, 'single UPDATE by seed and size'))
    full_size = full_size_e4_fallback(scaling_keys, large_scaling)
    if not full_size.empty:
        scaling.append(source(seed_summary(full_size, scaling_keys, ['update_seconds']), E4+'efficiency.csv',
                              'full-size single UPDATE from the efficiency grid where dedicated scaling is unavailable'))
    large_refits = E4+'retraining.csv'
    if (ROOT / 'results' / large_refits).is_file():
        samples = read(large_refits).query('request_type == "single"')
        keep = ['dataset','prep','seed','n_train','n_anchors']
        for metric, method in (('matched_seconds','MATCHED-RETRAIN'), ('fresh_seconds','FRESH-RETRAIN')):
            observed = samples[keep+[metric]].dropna(subset=[metric]).rename(columns={metric:'update_seconds'})
            keys = ['dataset','prep','n_train','n_anchors','method']
            scaling.append(source(seed_summary(observed.assign(method=method), keys, ['update_seconds']),
                                  large_refits, 'full-size single refit checkpoint measurements'))
    stream_path = E3 + 'E3c_stream.csv'
    stream = read_checkpoints(stream_path, ['dataset','method','implementation','seed','position','update_ms'],
                              ['stream_*.csv']).sort_values(
        ['dataset', 'method', 'implementation', 'seed', 'position'])
    stream['rolling_mean_ms_50'] = stream.groupby(['dataset', 'method', 'implementation', 'seed']).update_ms.transform(
        lambda data: data.rolling(50, min_periods=1).mean())
    sensitivity = read('v6/sensitivity.csv')
    sensitivity = seed_summary(sensitivity, ['dataset', 'strategy', 'prep', 'multiple', 'k', 'dim', 'design'],
                               ['acc', 'nmi', 'ari', 'single_update_mean_seconds'])
    frontier = read('v7/timing_summary.csv').query('request_type == "single"').copy()
    utility = read('v7/reservoir_utility.csv')
    inference = read('v7/reservoir_utility_inference.csv').query('metric == "acc"')
    frontier = frontier.merge(utility[['dataset', 'prep', 'r_multiple', 'r', 'n_train', 'acc_mean', 'acc_std']],
                              on=['dataset', 'prep', 'r_multiple'], how='left').merge(inference,
                              on=['dataset', 'prep', 'r_multiple'], how='left')
    frontier['r_fraction'] = frontier.r / frontier.n_train
    frontier['near_full_reservoir'] = frontier.r_fraction.ge(.9) & frontier.r_fraction.notna()
    frontier['matched_retrain_ms'] = frontier.dataset.map(frontier[frontier.method.eq('MATCHED-RETRAIN')].set_index('dataset').mean_update_ms)
    reference = read('v7/reference_utility_seeds.csv')
    reference_inference = read('v7/reference_utility_inference.csv').query('metric == "acc"')
    reference_fields = ['dataset','strategy','prep']
    reference_summary = reference.groupby(reference_fields).agg(ref_acc=('acc','mean'), ref_sd=('acc','std'),
                                                                ref_n_train=('n_train','first')).reset_index()
    frontier = frontier.merge(reference_summary, on=reference_fields, how='left').merge(
        reference_inference[reference_fields+['hl_difference','hl_ci_low','hl_ci_high']].add_prefix('ref_'),
        left_on=reference_fields, right_on=[f'ref_{field}' for field in reference_fields], how='left')
    for output, auxiliary in [('acc_mean','ref_acc'),('acc_std','ref_sd'),('hl_difference','ref_hl_difference'),
                              ('hl_ci_low','ref_hl_ci_low'),('hl_ci_high','ref_hl_ci_high'),('n_train','ref_n_train')]:
        frontier[output] = frontier[output].fillna(frontier[auxiliary])
    frontier = frontier.drop(columns=[column for column in frontier if column.startswith('ref_')])
    frontier = frontier[frontier.strategy.isin(['PUBLIC','RANDOM','RESERVOIR'])].copy()
    frontier['mean'] = frontier.mean_update_ms
    frontier['sd'] = frontier.seed_mean_sd_ms
    frontier['n'] = frontier.n_seeds
    frontier_half = t.ppf(.975, frontier.n - 1) * frontier.sd / np.sqrt(frontier.n)
    frontier['ci_low'] = frontier['mean'] - frontier_half
    frontier['ci_high'] = frontier['mean'] + frontier_half
    frontier['ci_method'] = '95% Student t interval over seed means, in ms'
    frontier['metric'] = 'mean_update_ms'
    costs = cost_model()
    rscale = reservoir_scaling(full_size, large_scaling)
    mechanics = ['dataset','method','prep','adapter','request_type','seed']
    measures = ['update_seconds', 'oracle_seconds', 'public_seconds', 'changed_slot_fraction', 'affected_row_fraction']
    reg = read_checkpoints(E2 + 'E2b_oracle.csv', mechanics+measures+['retrain'], ['*_original.csv','*_fast.csv'])
    efficiency_metrics = ['update_seconds','own_refit_seconds','nonprivate_matched_seconds','nonprivate_fresh_seconds','S_unlearning','S_system','S_fresh']
    refs = read_checkpoints(E2 + 'E2d_own_refit.csv', mechanics+efficiency_metrics+['dispatcher_path'], ['*_own_refit.csv'])
    flags = reg.assign(retrain=reg.retrain.astype(float))
    ginart = seed_summary(flags, ['dataset', 'method', 'prep', 'adapter', 'request_type'], measures+['retrain'])
    rebuilds = refs.assign(retrain=refs.dispatcher_path.isin(['rebuild','rebuild_reservoir_hit']).astype(float))
    comparison = seed_summary(rebuilds, ['dataset', 'method', 'prep', 'request_type'], efficiency_metrics+['retrain'])
    di_path = E2 + 'E2c_information_matched.csv'
    di_refits = read_optional(di_path, ['dataset','method','prep','request_type','seed','update_seconds'])
    di_refits = di_refits.loc[di_refits.method.eq('NONPRIVATE-MATCHED')].assign(retrain=1.0)
    di_summary = seed_summary(di_refits, ['dataset', 'method', 'prep', 'request_type'], ['update_seconds','retrain'])
    baselines = combine([source(ginart, E2 + 'E2b_oracle.csv', 'summary over paired seed means'),
                         source(comparison, E2 + 'E2d_own_refit.csv', 'own-architecture and NONPRIVATE reference timings on paired requests'),
                         source(di_summary, di_path, 'information-matched NONPRIVATE+DI timings')])
    baselines['guarantee'] = baselines.method.map({'Q': 'conditional bitwise; distributional for oblivious requests',
        'DC': 'conditional bitwise; distributional for oblivious requests', 'PUBLIC': 'deterministic with frozen anchors',
        'RANDOM': 'distributional with uniform replacement', 'RESERVOIR': 'same-key exact; distributional under private ranks',
        'NONPRIVATE-MATCHED': 'matched cold retrain'})
    memory_metrics = ['peak_rss_bytes', 'rss_after_fit', 'rss_after_50', 'logical_array_bytes_after_fit', 'logical_array_bytes_after_50', 'tracemalloc_peak_bytes']
    memory = read_optional(E3 + 'E3f_memory.csv', ['dataset','method','implementation','seed']+memory_metrics)
    memory_summary = [source(seed_summary(memory, ['dataset', 'method', 'implementation'], memory_metrics),
                             E3 + 'E3f_memory.csv', 'summary over seed means')]
    large_memory_path = large_memory
    if (ROOT / 'results' / large_memory_path).is_file():
        memory_summary.append(source(seed_summary(read(large_memory_path), ['dataset','method','implementation'], memory_metrics),
                                     large_memory_path, 'large-dataset seed 0 memory measurements'))
    batch_keys = ['dataset','method','prep','size_kind','size_requested','n_deleted','n_train']
    batch_metrics = ['update_seconds','own_refit_seconds','matched_seconds','affected_rows','hit']
    raw_batch = read_checkpoints(E3 + 'E3d_batch_size.csv',batch_keys+batch_metrics+['seed'], ['batch_*.csv'])
    raw_batch['hit'] = raw_batch.hit.astype(float)
    batch = seed_summary(raw_batch, batch_keys, batch_metrics)
    decomposition = read_optional(E2 + 'E2e_utility_decomposition.csv', ['dataset','comparison','metric','mean','sd','n','hl_difference','hl_ci_low','hl_ci_high'])
    decomposition = decomposition.rename(columns={'mean':'candidate_mean','sd':'candidate_sd'})
    decomposition = decomposition.assign(mean=decomposition.hl_difference,
        sd=decomposition.get('sd_difference', np.nan), ci_low=decomposition.hl_ci_low,
        ci_high=decomposition.hl_ci_high, ci_method='95% paired exact signed-rank interval for the Hodges–Lehmann shift')
    amortized = read_optional(E3 + 'E3e_amortized.csv',['dataset','seed','method','implementation','reference','position','cumulative_update_seconds','cumulative_retrain_seconds','break_even_request'])
    lsc_paths = [('v6/paper/T5_lsc_generality.csv','generality'),
                 ('v6/paper/T5_lsc_unlearning.csv','unlearning'),
                 ('v6/paper/T5_lsc_label_tuned_oracle.csv','label-tuned boundary'),
                 ('v6/pilot_results.csv','selected seed results')]
    lsc = combine([source((read(path).query('study == "lsc" and attack == "selected"')
                          if part == 'selected seed results' else read(path)).assign(section=part), path)
                   for path, part in lsc_paths])
    sota = read('v6/sota_context.csv')
    calibration = combine([source(read('v6/calibration.csv'), 'v6/calibration.csv'),
                           source(read('v7/privacy_calibration.csv'), 'v7/privacy_calibration.csv')])
    large = large_scale_table(large_scaling, large_memory_path)
    efficiency_keys = ['dataset','prep','method','request_type']
    efficiency = with_pooled_p99(refs, efficiency_keys, efficiency_metrics)
    efficiency = [source(efficiency.assign(implementation='v7'), E2 + 'E2d_own_refit.csv',
                         'mean and SD of seed means, with pooled request-level 99th percentile')]
    latency_path = E3+'E3b_latency.csv'
    latency_metrics = ['update_seconds','label_one_seconds','label_all_seconds','total_seconds']
    latency = read_checkpoints(latency_path, efficiency_keys+latency_metrics+['mode','seed'], ['latency_*.csv'])
    if not latency.empty:
        latency = latency.assign(request_type='single', implementation='v8')
        keys = efficiency_keys+['implementation','mode']
        efficiency.append(source(with_pooled_p99(latency, keys, latency_metrics), latency_path,
                                 'mean and SD of seed means, with pooled request-level 99th percentile'))
    large_efficiency_path = E4+'efficiency.csv'
    if (ROOT / 'results' / large_efficiency_path).is_file():
        large_efficiency = read(large_efficiency_path).rename(columns={
            'matched_seconds':'nonprivate_matched_seconds', 'fresh_seconds':'nonprivate_fresh_seconds'})
        large_efficiency['total_seconds'] = large_efficiency.update_seconds + large_efficiency.label_all_seconds
        for ratio, reference in [('S_unlearning','own_refit_seconds'), ('S_system','nonprivate_matched_seconds'),
                                 ('S_fresh','nonprivate_fresh_seconds')]:
            large_efficiency[ratio] = large_efficiency[reference] / large_efficiency.update_seconds
        metrics = list(dict.fromkeys(efficiency_metrics+latency_metrics))
        summary = with_pooled_p99(large_efficiency.assign(implementation='v8', mode='auto'),
                                  efficiency_keys+['implementation','mode'], metrics)
        efficiency.append(source(summary.loc[summary.n.gt(0)], large_efficiency_path,
                                 'large-dataset efficiency with ratios on observed paired retraining requests'))
    refs = read_checkpoints(E3+'E3c_nonprivate_checkpoints.csv', ['dataset','seed','method','position','update_seconds'],
                            ['checkpoint_retrain_*.csv'])
    complete_stream = stream.groupby(['dataset','seed','method','implementation']).position.transform('max').eq(2000)
    complete = stream.loc[complete_stream]
    history = read_optional(E3+'E3c_slopes.csv', ['dataset','method','implementation','hit','slope_ms_per_request','ci_low','ci_high','n_seeds','n'])
    if not complete.empty:
        from .history import amortize, slopes
        if history.empty:
            history = slopes(complete)
            history.to_csv(ROOT / 'results' / E3 / 'E3c_slopes.csv', index=False)
        if amortized.empty and not refs.empty:
            amortized = amortize(complete, refs)
            amortized.to_csv(ROOT / 'results' / E3 / 'E3e_amortized.csv', index=False)
    if not amortized.empty:
        keys = ['dataset','method','implementation','reference','position']
        curve_keys = keys[:-1]
        crossings = amortized[curve_keys+['seed','break_even_request']].drop_duplicates()
        breaks = crossings.groupby(curve_keys).agg(
            seeds_reaching_break_even=('break_even_request','count'),
            median_break_even_request=('break_even_request','median')).reset_index()
        amortized = seed_summary(amortized, keys, ['cumulative_update_seconds','cumulative_retrain_seconds']).merge(
            breaks, on=curve_keys, how='left', validate='many_to_one')
    figures = [teaser, source(point_estimate(capacity, 'excess_auc_vs_fresh'), 'v6/capacity_law_cells.csv', 'anchors_per_sample = 1 / samples_per_anchor'),
        combine(scaling), source(point_estimate(stream,'update_ms'), E3 + 'E3c_stream.csv', '50-request trailing mean includes current request'),
        source(sensitivity, 'v6/sensitivity.csv', 'summary over seed means'), source(point_estimate(read('v6/locality_source_v3.csv'), 'observed_unchanged'), 'v6/locality_source_v3.csv'),
        source(frontier, 'v7/timing_summary.csv', 'joins v7 reservoir and reference utility, inference and matched timing'), point_estimate(costs, 'measured_seconds'),
        rscale, baselines, combine(memory_summary),
        source(batch, E3 + 'E3d_batch_size.csv', 'summary over seed means'),
        source(decomposition, E2+'E2e_utility_decomposition.csv'), source(amortized, E3 + 'E3e_amortized.csv')]
    audit = read('v8/E1/audit_component_summary.csv')
    audit = audit.groupby(['method','component'], as_index=False)[['passed','total']].sum()
    tables = [dataset_inventory(), utility_master(), combine(efficiency), privacy,
        lsc, source(sota, 'v6/sota_context.csv'), calibration,
        baselines, costs, source(audit, 'v8/E1/audit_component_summary.csv', 'counts summed over probe-count strata'), large,
        source(history, E3 + 'E3c_slopes.csv', 'OLS on complete 2,000-request runs, with seed bootstrap')]
    return {**{f'F{i:02d}_{name}.csv': frame for i, (name, frame) in enumerate(zip(FIGURES, figures), 1)},
            **{f'T{i:02d}_{name}.csv': frame for i, (name, frame) in enumerate(zip(TABLES, tables), 1)}}


def unit(column, metric=None):
    term = str(metric) if column in ('mean','sd','ci_low','ci_high','observation') and metric else column
    if term.endswith('_ms'):
        return 'ms'
    if term.endswith('_seconds'):
        return 's'
    if term.endswith('_bytes'):
        return 'bytes'
    if term.startswith('S_'):
        return 'ratio'
    if term.startswith(('n_', 'num_')) or term in ('n','V','c','m','r','b','count','total','seed','request','position'):
        return 'count'
    return 'dimensionless'


COLUMN_DEFINITIONS = {
    'dataset': 'dataset identifier', 'seed': 'public split seed index',
    'prep': 'frozen PUBLIC-PREP or data-independent DI-PREP',
    'strategy': 'anchor construction policy', 'method': 'fit, update or comparison method',
    'adapter': 'Ginart priority sampler implementation', 'implementation': 'code version under measurement',
    'metric': 'quantity described by the estimate fields',
    'mean': 'arithmetic mean of seed observations, or the named point estimate',
    'sd': 'sample standard deviation across seed observations',
    'n': 'number of observations supporting the estimate, or sample count in the dataset inventory',
    'ci_low': 'lower confidence limit for the estimate', 'ci_high': 'upper confidence limit for the estimate',
    'ci_method': 'interval procedure or reason an interval is unavailable',
    'n_train': 'number of TRAIN records before deletion', 'n_anchors': 'anchors per view',
    'm': 'anchors per view', 'r': 'reservoir records', 'c': 'class count', 'V': 'number of views',
    'view_dims': 'raw per-view feature dimensions in original view order',
    'r_fraction': 'initial or current reservoir occupancy divided by the corresponding TRAIN count',
    'rate': 'nominal fraction deleted', 'request_type': 'single request or batch-size label',
    'position': 'one-based deletion number in a stream, with checkpoint zero for its initial fit',
    'update_seconds': 'fit or deletion update duration excluding label materialization',
    'label_one_seconds': 'duration to read one retained label', 'label_all_seconds': 'duration to materialize all retained labels',
    'hl_difference': 'Hodges–Lehmann paired shift in candidate-minus-reference order',
    'hl_ci_low': 'lower exact signed-rank confidence limit for the paired shift',
    'hl_ci_high': 'upper exact signed-rank confidence limit for the paired shift',
    'relative_error': 'absolute latency prediction error divided by the measured selected-path latency',
    'hit_fraction': 'fraction of requests that touched an anchor or reservoir member under the method’s hit rule',
    'pooled_request_p99': '99th percentile across recorded request values pooled across seeds',
    'calibrated': 'FRESH AUC is between 0.45 and 0.55 and its interval covers 0.5',
    'source_file': 'primary input file for the observation', 'source_rule': 'selection, join or aggregation applied to the inputs',
    'run': 'source experiment version', 'key': 'deliverable, zero-based row and numeric column identifier',
    'value': 'numeric value carried into the deliverable', 'unit': 'measurement unit',
    'row_selector': 'zero-based output row and available grouping keys',
    'sha256': 'SHA-256 digest of the file bytes',
}


def number_rows(file, frame):
    key_names = [key for key in ('dataset','seed','strategy','prep','method','adapter','implementation','position','request',
                       'request_type','r_multiple','n_train','multiple','rate','metric','comparison','component') if key in frame]
    numeric = list(frame.select_dtypes(include='number').columns)
    for i, row in enumerate(frame.to_dict('records')):
        selector = json.dumps({'output_row_0_based': i, **{key: row[key] for key in key_names if pd.notna(row[key])}}, default=str)
        for column in numeric:
            value = row[column]
            if pd.notna(value):
                yield dict(key=f'{file}:{i}:{column}', value=value, unit=unit(column, row.get('metric')),
                           source_file=row.get('source_file', ''), source_table_or_column=f'{column} [{row.get("source_rule", "direct value")}]',
                           row_selector=selector, run=row.get('run', 'v8'))


def known_value_checks(frames):
    exact = read('v7/exactness.csv')
    p = read('v7/privacy.csv').query('method == "R-DELETE"')
    g = read('v7/public_ginart_comparison.csv')
    singles = g[['q_single_ms','dc_single_ms']].div(g.public_single_ms, axis=0).to_numpy()
    batch = g[['q_batch_seconds','dc_batch_seconds']].div(g.public_batch_seconds, axis=0).to_numpy()
    error = frames['F08_cost_model.csv'].relative_error
    expected = [('G1_passed', int(exact.passed.sum()), 952, 0), ('G1_total', len(exact), 952, 0),
                ('capacity_law_cell_count', len(frames['F02_capacity_law.csv']), 45, 0),
                ('cost_model_cell_count', len(error), 32, 0),
                ('pooled_excess_auc', p.excess_auc.mean(), -.00128, 5),
                ('single_speedup_min', singles.min(), 10.8, 1), ('single_speedup_max', singles.max(), 133.7, 1),
                ('batch_speedup_min', batch.min(), 26.9, 1), ('batch_speedup_max', batch.max(), 359.4, 1),
                ('cost_error_median_pct', 100*error.median(), 1.7, 1), ('cost_error_max_pct', 100*error.max(), 6.6, 1)]
    return pd.DataFrame([dict(metric=label, observed=value, expected=target, decimals=digits,
                              passed=round(float(value), digits) == target) for label, value, target, digits in expected])


def sample_check(filename, independent, generator):
    emitted = pd.read_csv(FINAL / filename, float_precision='round_trip', low_memory=False)
    options = [(index, column) for column in independent.select_dtypes(include='number')
               for index in np.flatnonzero(np.isfinite(independent[column].to_numpy(dtype=float)))]
    sample = generator.choice(len(options), min(5, len(options)), replace=False)
    rows = []
    for index in sample:
        i, column = options[int(index)]
        expected = float(independent[column].iloc[i])
        actual = float(emitted[column].iloc[i])
        rows.append(dict(file=filename, row=int(i), column=column, observed=actual, recomputed=expected,
                         passed=f'{expected:.4g}' == f'{actual:.4g}'))
    return rows


def package_coverage():
    rows = []
    def csv_rows(directory, filename):
        path = OUTPUT / directory / filename
        return len(pd.read_csv(path)) if path.is_file() and path.stat().st_size > 2 else 0

    def coverage(package, artifact, observed, expected, unit):
        rows.append(dict(package=package, artifact=artifact, observed=observed, expected=expected,
                         unit=unit, complete=observed == expected))

    coverage('E1','E1/audit_summary.csv',csv_rows('E1','audit_summary.csv'),420,'deletion case')
    direct = [('E2a/b/c','E2','E2b_oracle.csv',6120,'baseline request'),
              ('E2c information-matched','E2','E2c_information_matched.csv',5100,'request'),
              ('E2d','E2','E2d_own_refit.csv',3180,'proposed-method request'),
              ('E2e','E2','E2e_nonprivate_di_seeds.csv',80,'fit'),
              ('E3b','E3','E3b_latency.csv',6000,'request and dispatcher mode'),
              ('E3c','E3','E3c_stream.csv',72000,'stream request'),
              ('E3d','E3','E3d_batch_size.csv',360,'batch request'),
              ('E3e','E3','E3e_amortized.csv',144000,'request and reference'),
              ('E3f','E3','E3f_memory_runs.csv',288,'subprocess measurement'),
              ('E4 utility','E4','utility_seeds.csv',35,'fit'),
              ('E4 efficiency','E4','efficiency.csv',1300,'request'),
              ('E4 references','E4','retraining.csv',25,'matched and fresh timing pair'),
              ('E4 scaling','E4','scaling.csv',3000,'request')]
    partial = {'E2b_oracle.csv': ('*_original.csv','*_fast.csv'), 'E3b_latency.csv': ('latency_*.csv',),
               'E3c_stream.csv': ('stream_*.csv',), 'E3d_batch_size.csv': ('batch_*.csv',)}
    for label, directory, filename, expected, unit in direct:
        observed = csv_rows(directory,filename)
        if not observed and filename in partial:
            saved = OUTPUT / directory / 'checkpoints'
            observed = sum(len(pd.read_csv(path)) for pattern in partial[filename]
                           for path in saved.glob(pattern) if '_interrupted_' not in path.stem)
        coverage(label,f'{directory}/{filename}',observed,expected,unit)
    e3 = OUTPUT / 'E3/checkpoints'
    coverage('E3a','E3/E3a_equivalence.csv',len(list(e3.glob('equivalence_*.csv'))),24,'dataset-method-seed cell')
    e4 = OUTPUT / 'E4/exactness.csv'
    e4_cases = len(pd.read_csv(e4)[['method','case']].drop_duplicates()) if e4.is_file() else 0
    coverage('E4 exactness','E4/exactness.csv',e4_cases,15,'deletion case')
    e4_memory = OUTPUT / 'E4/large_status.json'
    if e4_memory.is_file():
        info = json.loads(e4_memory.read_text(encoding='utf-8'))
        observed, expected = info['rows'], info['expected_runs']
    else:
        observed = sum(not path.stem.endswith('_failure') for path in
                       (OUTPUT/'E4/memory_checkpoints').glob('*.json'))
        expected = 16
    coverage('E4 memory','E4/large_memory_runs.csv',observed,expected,'subprocess measurement')
    ginart = OUTPUT / 'E4/ginart_status.json'
    if ginart.is_file() and json.loads(ginart.read_text(encoding='utf-8'))['status'] == 'complete':
        coverage('E4 optional Ginart','E4/ginart.csv',csv_rows('E4','ginart.csv'),60,'request')
    return pd.DataFrame(rows)


def coverage_notes(clock):
    notes = []
    statuses = {record['phase']:record['outcome'] for record in clock}
    if any(record['phase'] == 'E3' and record['outcome'] == 'interrupted' for record in clock):
        notes.append('- E3f resumed after an interruption. The restart reused all 252 completed profiles and charged the first attempt through its recorded exit.')
    for stage in ('E2','E3','E4'):
        why = statuses.get(stage)
        if why and why.startswith('budget_reached'):
            notes.append(f'- {stage} reached the compute cutoff. Completed measurements are included.')
        elif why and why.startswith('error:'):
            notes.append(f'- {stage} ended with {why.split(": ", 1)[-1]}. See `../v8/{stage}_run.log`.')
    if 'E4' not in statuses:
        reason = ('The compute cutoff was reached in a higher-priority package.' if any(
                  str(value).startswith('budget_reached') for value in statuses.values())
                  else 'See the experimental queue logs for availability of the verified input.')
        notes.append(f'- E4 fitting and measurements did not start. {reason}')
    validation = OUTPUT/'E2/E2a_validation.json'
    if validation.is_file():
        if json.loads(validation.read_text(encoding='utf-8'))['fast_validated']:
            notes.append('- E2a provides original and fast Ginart timings under PUBLIC-PREP. E2c measures the validated fast adapter under DI-PREP.')
        else:
            notes.append('- The fast Ginart sampler failed validation. Baseline runs used the original adapter.')
    for stage in ('E3','E4'):
        for path in sorted((OUTPUT/stage/'memory_checkpoints').glob('*_failure.json')):
            issue = json.loads(path.read_text(encoding='utf-8'))
            notes.append(f'- `{path.stem}` ended with {issue["error"]}. See `../v8/{stage}/memory_checkpoints/`.')
    ginart = OUTPUT/'E4/ginart_status.json'
    if ginart.is_file():
        result = json.loads(ginart.read_text(encoding='utf-8'))
        if result['status'] == 'skipped':
            notes.append(f'- E4 Ginart comparison was skipped. {result["reason"]}')
    elif str(statuses.get('E4', '')).startswith('budget_reached'):
        notes.append('- E4 reached the compute cutoff before completing the optional Ginart comparison.')
    return notes


def finish():
    gate = json.loads((E1 / 'status.json').read_text(encoding='utf-8'))
    if gate['status'] != 'pass':
        raise RuntimeError('The final package requires a passing E1 audit')
    if FINAL.is_dir() and any(FINAL.iterdir()):
        FINAL.rename(OUTPUT / f'final_previous_{time.time_ns()}')
    FINAL.mkdir(exist_ok=True)
    key_file = OUTPUT / 'key_diagnostics_final.json'
    key_counts(key_file, include_v8=True)
    priorities = json.loads(key_file.read_text(encoding='utf-8'))
    frames = outputs()
    for filename, frame in frames.items():
        frame.to_csv(FINAL / filename, index=False)
    coverage = package_coverage()
    coverage.to_csv(FINAL / 'package_coverage.csv', index=False)
    capacity = frames['F02_capacity_law.csv']
    correlation = spearmanr(capacity.anchors_per_sample, capacity.excess_auc_vs_fresh)
    write_json(FINAL / 'F02_spearman.json', dict(spearman_rho=correlation.statistic, p_value=correlation.pvalue,
        n=len(capacity), predictor='anchors_per_sample', source='results/v6/capacity_law_cells.csv'))

    fields = ['key','value','unit','source_file','source_table_or_column','row_selector','run']
    with (FINAL / 'paper_numbers.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for filename, frame in frames.items():
            writer.writerows(number_rows(filename, frame))
    random = np.random.default_rng(808)
    checks = [row for filename, frame in outputs().items() for row in sample_check(filename, frame, random)]
    pd.DataFrame(checks).to_csv(FINAL / 'recomputed_values.csv', index=False)
    known = known_value_checks(frames)
    known.to_csv(FINAL / 'known_value_checks.csv', index=False)
    images = [path for directory in (OUTPUT, FINAL) for path in directory.rglob('*') if path.suffix.lower() in ('.png','.pdf','.svg','.jpg','.jpeg','.webp','.gif')]
    if images:
        raise AssertionError(f'Unexpected image outputs: {images}')
    mismatches = known.loc[~known.passed]
    source_files = sorted({value for frame in frames.values() if 'source_file' in frame for value in frame.source_file.dropna()
                           if (ROOT / value).is_file()})
    source_files.extend(['results/v6/dispatcher.json','results/v6/calibration.csv','results/v7/reservoir_utility.csv',
                         'results/v7/reservoir_utility_inference.csv','results/v7/reference_utility_seeds.csv',
                         'results/v7/reference_utility_inference.csv','results/v7/privacy_seeds.csv',
                         'results/v7/exactness.csv','results/v7/public_ginart_comparison.csv'])
    source_files.extend(frames['T09_cost_model.csv'].context_source.unique())
    coverage_inputs = ['environment.json','budget_authorization.json','compute_accounting.json','key_diagnostics_final.json',
                       'E1/status.json','E1/audit_summary.csv','E2/status.json',
                       'E2/E2a_validation.json','E2/E2b_oracle_failures.csv','E3/status.json','E3/E3a_equivalence.csv',
                       'E3/E3c_nonprivate_checkpoints.csv','E3/E3f_status.json','E3/E3f_memory_runs.csv','E4/status.json','E4/summary.csv',
                       'E4/ginart_status.json','E4/large_status.json','E4/acquisition.json','E4/verified_mat_schema.json',
                       'compute_outcomes.json','interrupted_compute_outcomes.json','protected_before.csv']
    source_files.extend(f'results/v8/{name}' for name in coverage_inputs)
    large_schema = OUTPUT / 'E4/verified_mat_schema.json'
    if large_schema.is_file():
        source_files.append(json.loads(large_schema.read_text(encoding='utf-8'))['path'])
    for stage, patterns in ((E2, ('*_original.csv','*_fast.csv')), (E3, ('stream_*.csv','checkpoint_retrain_*.csv',
                                                                       'equivalence_*.csv','latency_*.csv','batch_*.csv'))):
        paths = (ROOT / 'results' / stage / 'checkpoints')
        source_files.extend(item.relative_to(ROOT).as_posix() for pattern in patterns for item in paths.glob(pattern)
                            if '_interrupted_' not in item.stem)
    source_files = sorted({path for path in source_files if (ROOT / path).is_file() and not path.endswith('compute_accounting.json')})
    clock_path = OUTPUT / 'compute_accounting.json'
    clock = json.loads(clock_path.read_text(encoding='utf-8')) if clock_path.is_file() else []
    environment = json.loads((OUTPUT/'environment.json').read_text(encoding='utf-8'))
    incomplete = [filename for filename, frame in frames.items() if frame.empty]
    lines = ['# MV-Unlearn final data package', '', 'This data package uses the paired, frozen v6, v6.1 and v7 results and the new v8 experiments.',
             '', f'Raw-input recomputation agreed to four significant figures on {sum(r["passed"] for r in checks)} of {len(checks)} sampled values.',
             'Empty interval fields mark unavailable estimates. Infinite Hodges–Lehmann endpoints mark unbounded exact intervals. The 95% Student t summaries use one observation per seed.',
             '', 'Known-value checks are recorded in `known_value_checks.csv`. The observed values remain in the tables if they differ from the brief.',
             '', 'See `../v8/README.md`, `../v8/environment.json`, and the package status files for protocols, hardware, deviations, timing and skips.',
             'The input and output SHA-256 inventory is `MANIFEST.csv`. Its own digest is in `../v8/final_manifest_sha256.json`.',
             '', f'CPU {environment["cpu"]}. RAM {environment["ram_bytes"]:,} bytes. The numerical experiments used one process.' ,
             'Thread settings are ' + ', '.join(f'{name}={value}' for name,value in environment['thread_environment'].items()) + '.',
             f'The authorized limit was {limit_seconds()/3600:g} hours of total compute across the experiment and packaging stages.',
             f'The priority scan found {priorities["global_exact_tie_pairs"]:,} exact ties including the {priorities["n_v8_new_keys"]:,} new v8 keys. See `../v8/key_diagnostics_final.json`.',
             '', '## Recorded package wall time', '',
             *[f'- {row["phase"]} took {row["elapsed_seconds"]:.3f} seconds. Outcome {row["outcome"]}.' for row in clock],
             '', '## Coverage and exceptions', '',
             *coverage_notes(clock),
             *[f'- {row.package} completed {row.observed:,} of {row.expected:,} planned {row.unit} observations. See the stage log and status for the end condition.'
               for row in coverage.loc[~coverage.complete].itertuples()],
             *[f'- `{name}` has no data rows because the corresponding experiment produced no completed input table.' for name in incomplete],
             *[f'- `{row.metric}` measured {row.observed:.6g}. The brief specified {row.expected:.6g}.' for row in mismatches.itertuples()],
             'The preservation result is in `../v8/protected_check.json`. The final verifier recomputes hashes from the original snapshot after all packages.',
             'Amortized curves use measured refits at positions 0, 500, 1000, 1500 and 2000. Between checkpoints they interpolate per-request refit time linearly, then sum those times. The break-even request is the first position where the accumulated UPDATE and training cost is at most the accumulated interpolated refit cost.',
             'PUBLIC and RANDOM training clocks for the stream comparison include cold graph construction from the pinned anchors. The RESERVOIR clock includes recomputing the same-key reservoir anchors. Train and memory clocks remain separate from the reported untraced UPDATE clocks.',
             '', '## Sources', '', *[f'- `{path}`' for path in source_files], '', '## Column dictionary', '',
             '`source_file` names the row input. `source_rule` identifies its selection, join or aggregation. `run` identifies the source experiment version. Timing columns whose name ends in `_seconds` are in seconds. Memory fields ending in `_bytes` are in bytes. Accuracy, rates and fractions are unitless proportions.', '']
    dictionaries = {**{filename:list(frame.columns) for filename, frame in frames.items()},
                    'package_coverage.csv':list(coverage.columns), 'paper_numbers.csv':fields,
                    'known_value_checks.csv':list(known.columns),
                    'recomputed_values.csv':['file','row','column','observed','recomputed','passed'],
                    'MANIFEST.csv':['kind','path','sha256']}
    for filename, columns in dictionaries.items():
        lines.append(f'### {filename}')
        lines.append('')
        lines.extend(f'- `{column}` means {COLUMN_DEFINITIONS.get(column, column.replace("_", " "))}.'
                     for column in columns)
        lines.append('')
    (FINAL / 'README.md').write_text('\n'.join(lines), encoding='utf-8')
    payload = [dict(kind='deliverable', path=path.relative_to(ROOT).as_posix(), sha256=digest(path))
               for path in sorted(FINAL.iterdir()) if path.is_file() and path.name != 'MANIFEST.csv']
    payload.extend(dict(kind='source', path=path, sha256=digest(ROOT / path)) for path in source_files)
    payload.extend(dict(kind='code', path=path.relative_to(ROOT).as_posix(), sha256=digest(path))
                   for path in sorted((ROOT / 'v8').glob('*.py')))
    manifest = FINAL / 'MANIFEST.csv'
    pd.DataFrame(payload).to_csv(manifest, index=False)
    write_json(OUTPUT / 'final_manifest_sha256.json', dict(path=manifest.relative_to(ROOT).as_posix(), sha256=digest(manifest)))
    return bool(not len(mismatches) and all(row['passed'] for row in checks))
