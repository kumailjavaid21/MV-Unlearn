"""Package E: frozen v7 RESERVOIR LiRA protocol applied to RESERVOIR+SELF (r=5m).

Shadow, target and fresh models are RESERVOIR+SELF fits on raw rows; every model transforms its query
records with its own released preprocessing. Key banks: the frozen v7 scopes (target, ('shadow', j),
('privacy_fresh', rate)) are reused read-only, so the runs pair with v7."""
import numpy as np
import pandas as pd

from . import core
from ..v2.lira import shadow_membership
from ..v3.anchors import public_seed
from ..v4.attacks import all_calibrations, select_from_shadows
from ..v6.attack_scores import evaluate
from ..v6.statistics_reporting import joint_record_bootstrap

OUT = core.OUTPUT
WORK = OUT / 'work' / 'E'
E_DATA = ('Handwritten', 'OutdoorScene', 'MNIST-10k', 'Reuters')
MULTIPLE = 5


def features(model, raw_views):
    return model.released().full_features(model.prep_.transform(raw_views))


def job(task):
    dataset, split = task
    core.warm_graph()
    ctx = core.context(dataset, split, 'DI')
    WORK.mkdir(parents=True, exist_ok=True)
    n = len(ctx['train_ids'])
    pool_ids = np.r_[ctx['train_ids'], ctx['never_ids']]
    pool = core.raw_rows(dataset, pool_ids)
    original = core.ReservoirModel(ctx, 'SELF', MULTIPLE, core.bank(dataset, split, 'target'), raw=[x[:n] for x in pool])
    masks = shadow_membership(len(pool_ids), ctx['n_shadows'], public_seed(split, 'v5_shadow_halves'))
    statistics = []
    for shadow, inside in enumerate(masks):
        idx = np.flatnonzero(inside)
        model = core.ReservoirModel(ctx, 'SELF', MULTIPLE, core.bank(dataset, split, ('shadow', shadow)),
                                    raw=[x[idx] for x in pool], ids=pool_ids[idx], m=original.m)
        statistics.append(features(model, pool))
        del model
    statistics = np.asarray(statistics)
    calibrations = all_calibrations(statistics, masks)
    selection = select_from_shadows(statistics, masks)
    order = np.random.default_rng(public_seed(split, 'deletion')).permutation(n)
    rows = []
    for rate in (.05, .1):
        deleted = order[:max(1, round(n * rate))]
        keep = np.ones(n, bool)
        keep[deleted] = False
        positive = len(deleted)
        ids = np.r_[deleted, n + np.arange(len(ctx['never_ids']))]
        queries = [x[ids] for x in pool]
        changed = original.update(deleted)
        fresh = core.ReservoirModel(ctx, 'SELF', MULTIPLE, core.bank(dataset, split, ('privacy_fresh', rate)),
                                    raw=[x[:n][keep] for x in pool], ids=ctx['train_ids'][keep], m=original.m)
        scores, metrics = {}, {}
        for method, model in (('FRESH', fresh), ('R-DELETE', changed), ('NO-UNLEARN', original)):
            metric, raw = evaluate(features(model, queries), ids, positive, calibrations, selection)
            scores[method] = raw['selected']
            metrics[method] = metric['selected']
        for method, metric in metrics.items():
            reference = metrics['FRESH']
            rows.append(dict(dataset=dataset, seed=split, prep='SELF', r_multiple=MULTIPLE, rate=rate, method=method,
                             n_anchors=original.m, r_initial=len(original.reservoir_), n_train=n, n_deleted=positive,
                             n_controls=len(ctx['never_ids']), n_shadows=ctx['n_shadows'], **selection,
                             auc=metric['lira_auc'], tpr_at_1fpr=metric['tpr_at_1fpr'], tpr_at_5fpr=metric['tpr_at_5fpr'],
                             fresh_auc=reference['lira_auc'], fresh_tpr_at_1fpr=reference['tpr_at_1fpr'],
                             excess_auc=metric['lira_auc'] - reference['lira_auc'],
                             bank_target=core.bank(dataset, split, 'target').source,
                             bank_shadow=core.bank(dataset, split, ('shadow', 0)).source,
                             bank_fresh=core.bank(dataset, split, ('privacy_fresh', rate)).source))
        np.savez_compressed(WORK / f'{dataset}_{split}_SELF_{MULTIPLE}r_scores_{rate:g}.npz', n_positive=np.array(positive), **scores)
    return rows


def summarise(seeds_csv=OUT / 'E_privacy_seeds.csv', out=OUT / 'E_privacy.csv'):
    frame = pd.read_csv(seeds_csv).drop_duplicates(['dataset', 'seed', 'rate', 'method'], keep='last')
    rows = []
    for (name, rate), group in frame.groupby(['dataset', 'rate']):
        draws = {method: [] for method in ('FRESH', 'R-DELETE', 'NO-UNLEARN')}
        for split in sorted(group.seed.unique()):
            with np.load(WORK / f'{name}_{split}_SELF_{MULTIPLE}r_scores_{rate:g}.npz') as scores:
                sampled = joint_record_bootstrap({m: scores[m] for m in draws}, int(scores['n_positive']),
                                                 np.random.default_rng(public_seed(int(split), 'v7_privacy_bootstrap', name, 'SELF', MULTIPLE, float(rate))),
                                                 count=2000)
            fresh_auc, fresh_tpr = sampled['FRESH']
            for method, (auc, tpr) in sampled.items():
                draws[method].append((auc, tpr, auc - fresh_auc, tpr - fresh_tpr))
        fresh = group[group.method.eq('FRESH')]
        for method, values in draws.items():
            selected = group[group.method.eq(method)]
            means = np.mean(np.asarray(values), axis=0)
            row = dict(dataset=name, study='v9_E', pipeline='MVAG', strategy='RESERVOIR', prep='SELF', multiple=20,
                       setting='random', rate=rate,
                       method={'FRESH': 'FRESH-RETRAIN (fresh key)', 'R-DELETE': 'UNLEARNED', 'NO-UNLEARN': 'NO-UNLEARN'}[method],
                       attack='selected',
                       selected_components='; '.join(f'{k}:{c}' for k, c in selected.selected_attack.value_counts().items()),
                       n_seeds=selected.seed.nunique(), auc=selected.auc.mean(), tpr_at_1fpr=selected.tpr_at_1fpr.mean(),
                       excess_auc=selected.excess_auc.mean())
            for index, metric in enumerate(('auc', 'tpr_at_1fpr', 'excess_auc', 'excess_tpr_at_1fpr')):
                row[metric + '_ci_low'], row[metric + '_ci_high'] = np.quantile(means[index], [.025, .975])
            row['headline'] = True
            row['excess_tpr_at_1fpr'] = float(selected.tpr_at_1fpr.mean() - fresh.tpr_at_1fpr.mean())
            row.update(source_file='results/v9/E_privacy_seeds.csv', source_rule='v7 summarise_privacy rules (joint record bootstrap, 2000 draws)',
                       run='v9', r_multiple=MULTIPLE, fresh_auc=fresh.auc.mean(), fresh_tpr_at_1fpr=fresh.tpr_at_1fpr.mean())
            rows.append(row)
    summary = pd.DataFrame(rows)
    cal = summary[summary.method.str.startswith('FRESH')].copy()
    cal['calibrated'] = cal.auc.between(.45, .55) & cal.auc_ci_low.le(.5) & cal.auc_ci_high.ge(.5)
    summary = summary.merge(cal[['dataset', 'rate', 'calibrated']], on=['dataset', 'rate'], validate='many_to_one')
    columns = ['dataset', 'study', 'pipeline', 'strategy', 'prep', 'multiple', 'setting', 'rate', 'method', 'attack',
               'selected_components', 'n_seeds', 'auc', 'tpr_at_1fpr', 'excess_auc', 'auc_ci_low', 'auc_ci_high',
               'tpr_at_1fpr_ci_low', 'tpr_at_1fpr_ci_high', 'excess_auc_ci_low', 'excess_auc_ci_high',
               'excess_tpr_at_1fpr_ci_low', 'excess_tpr_at_1fpr_ci_high', 'headline', 'calibrated', 'excess_tpr_at_1fpr',
               'source_file', 'source_rule', 'run', 'r_multiple', 'fresh_auc', 'fresh_tpr_at_1fpr']
    summary[columns].to_csv(out, index=False)
    return summary
