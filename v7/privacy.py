"""Aggregate selected scores with the v6 record bootstrap; no key access."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

from ..v3.anchors import public_seed
from ..v6.warm import warm_graph
from ..v6.statistics_reporting import joint_record_bootstrap
from .common import OUTPUT,CACHE,DATASETS


def summarise_privacy():
    frame=pd.read_csv(OUTPUT/'privacy_seeds.csv');rows=[]
    for (name,prep,multiple,rate),group in frame.groupby(['dataset','prep','r_multiple','rate']):
        draws={method:[] for method in ('FRESH','R-DELETE','NO-UNLEARN')}
        for split in sorted(group.seed.unique()):
            path=CACHE/'jobs'/f'{name}_{prep}_50_{split}'/f'RESERVOIR_{multiple}r_20c_privacy_scores_{rate:g}.npz'
            with np.load(path) as scores:
                sampled=joint_record_bootstrap({method:scores[method] for method in draws},int(scores['n_positive']),np.random.default_rng(public_seed(int(split),'v7_privacy_bootstrap',name,prep,int(multiple),float(rate))),count=2000)
            fresh_auc,fresh_tpr=sampled['FRESH']
            for method,(auc,tpr) in sampled.items():draws[method].append((auc,tpr,auc-fresh_auc,tpr-fresh_tpr))
        fresh=group[group.method.eq('FRESH')]
        for method,values in draws.items():
            selected=group[group.method.eq(method)];means=np.mean(np.asarray(values),axis=0)
            row=dict(dataset=name,prep=prep,r_multiple=multiple,rate=rate,method=method,n_seeds=selected.seed.nunique(),auc=selected.auc.mean(),tpr_at_1fpr=selected.tpr_at_1fpr.mean(),fresh_auc=fresh.auc.mean(),fresh_tpr_at_1fpr=fresh.tpr_at_1fpr.mean(),excess_auc=selected.excess_auc.mean(),selected_components='; '.join(f'{key}:{count}' for key,count in selected.selected_attack.value_counts().items()))
            row['excess_tpr_at_1fpr']=float(selected.tpr_at_1fpr.mean()-fresh.tpr_at_1fpr.mean())
            for index,metric in enumerate(('auc','tpr_at_1fpr','excess_auc','excess_tpr_at_1fpr')):
                row[metric+'_ci_low'],row[metric+'_ci_high']=np.quantile(means[index],[.025,.975])
            rows.append(row)
    summary=pd.DataFrame(rows);calibration=summary[summary.method.eq('FRESH')].copy()
    calibration['calibrated']=calibration.auc.between(.45,.55)&calibration.auc_ci_low.le(.5)&calibration.auc_ci_high.ge(.5)
    summary=summary.merge(calibration[['dataset','prep','r_multiple','rate','calibrated']],on=['dataset','prep','r_multiple','rate'],validate='many_to_one')
    summary.to_csv(OUTPUT/'privacy.csv',index=False);calibration.to_csv(OUTPUT/'privacy_calibration.csv',index=False)


def plan_budget(manifest):
    import time
    utility=pd.read_csv(OUTPUT/'reservoir_utility_seeds.csv');references=pd.read_csv(OUTPUT/'reference_timing.csv')
    old=pd.read_csv(OUTPUT.parent/'v6/base_health.csv');old=old[old.study.eq('main')&old.multiple.eq(20)&old.strategy.eq('NONPRIVATE')]
    estimate=0.
    # All Stage B timings are complete model-call timings: 50 independent
    # singles, a batch and a 200-request stream, on five seeds.
    for name in ('Handwritten','MNIST-10k','Reuters','NUS-WIDE-OBJ'):
        fresh=references[references.dataset.eq(name)&references.method.eq('FRESH-RETRAIN')&references.request_type.eq('single')].update_seconds.mean()
        matched=references[references.dataset.eq(name)&references.method.eq('MATCHED-RETRAIN')&references.request_type.eq('single')].update_seconds.mean()
        if not np.isfinite(fresh):fresh=float(old[old.dataset.eq(name)].update_seconds.mean())
        if not np.isfinite(matched):matched=fresh/4
        reservoir=pd.read_csv(OUTPUT/'reservoir_timing.csv');r=reservoir[reservoir.dataset.eq(name)&reservoir.r_multiple.eq(5)&reservoir.request_type.eq('single')].update_seconds.mean()
        if not np.isfinite(r):r=fresh/8
        estimate+=5*251*(fresh+matched+2*r+.25*fresh*5+.1)
    baseline_all=estimate/4*1.15
    def privacy_cost(multiples):
        chosen=utility[utility.r_multiple.isin(multiples)]
        return float(sum((row.fit_update_seconds*((16 if row.dataset in ('Handwritten','OutdoorScene') else 8)+4)) for row in chosen.itertuples())/4*1.3+300)
    elapsed=time.time()-manifest['budget_started_epoch'];reserve=1800.
    full=elapsed+privacy_cost((5,10))+baseline_all+reserve
    manifest['budget_forecast_basis']='Measured reservoir cold fits/shadow counts and measured v7 reference calls; Ginart cost proxy .25x NONPRIVATE FRESH per variant, five variants, 15% stage margin; 30-minute memory/report reserve.'
    manifest['forecast_seconds_before_reductions']=float(full);manifest['privacy_multiples']=[5,10];manifest['ginart_defaults_only']=False
    manifest['ginart_dc_sensitivity']=True;manifest['ginart_q_alternative']=True
    if full>36000:
        manifest['privacy_multiples']=[5];manifest['reductions'].append('Privacy restricted to r=5m')
        full=elapsed+privacy_cost((5,))+baseline_all+reserve
    saved_per_variant=0.
    if full>36000:
        for name in ('Handwritten','MNIST-10k','Reuters','NUS-WIDE-OBJ'):
            f=references[references.dataset.eq(name)&references.method.eq('FRESH-RETRAIN')&references.request_type.eq('single')].update_seconds.mean()
            if not np.isfinite(f):f=float(old[old.dataset.eq(name)].update_seconds.mean())
            saved_per_variant+=5*251*.25*f/4*1.15
        # User clarification: DC 8/32 are sensitivities, dropped first within
        # the Ginart alternatives. The size-dependent paper default is kept.
        manifest['ginart_dc_sensitivity']=False;manifest['reductions'].append('DC widths 8/32 sensitivity dropped; paper default retained')
        full-=2*saved_per_variant
    if full>36000:
        manifest['ginart_q_alternative']=False;manifest['ginart_defaults_only']=True
        manifest['reductions'].append('Q half-granularity alternative dropped; Ginart paper defaults only')
        full-=saved_per_variant
    manifest['forecast_seconds_after_reductions']=float(full)
    import json
    (OUTPUT/'budget_plan.json').write_text(json.dumps({key:manifest[key] for key in ('budget_forecast_basis','forecast_seconds_before_reductions','forecast_seconds_after_reductions','privacy_multiples','ginart_defaults_only','ginart_dc_sensitivity','ginart_q_alternative','reductions')},indent=2))
    (OUTPUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2))
    print('v7 remaining-run forecast (hours):',full/3600,'reductions:',manifest['reductions'],flush=True)


def run_privacy(manifest):
    from .privacy_fit import privacy_job
    if 'privacy_multiples' not in manifest:plan_budget(manifest)
    tasks=[(name,split,prep,multiple) for name in DATASETS for split in range(10) for prep in ('DI','PUBLIC') for multiple in manifest['privacy_multiples']]
    with ProcessPoolExecutor(max_workers=4,initializer=warm_graph) as executor:paths=list(executor.map(privacy_job,tasks))
    pd.concat([pd.read_csv(path) for path in paths],ignore_index=True).to_csv(OUTPUT/'privacy_seeds.csv',index=False)
    summarise_privacy()
