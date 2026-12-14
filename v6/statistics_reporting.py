from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon,spearmanr
from ..v3.anchors import public_seed
from ..v5.capacity import cells
from .protocol import OUTPUT,ROOT,SPECS

GROUP=['dataset','study','pipeline','strategy','prep','multiple','setting','rate']

def record_bootstrap(scores,n_positive,rng,count=2000):
    """Exact record bootstrap from multinomial multiplicities at score ties."""
    scores=np.asarray(scores);values,inverse=np.unique(scores,return_inverse=True);bins=len(values);positive=np.bincount(inverse[:n_positive],minlength=bins);negative=np.bincount(inverse[n_positive:],minlength=bins)
    n_negative=len(scores)-n_positive;auc=np.empty(count);tpr=np.empty(count)
    for start in range(0,count,50):
        size=min(50,count-start);a=rng.multinomial(n_positive,positive/n_positive,size=size);b=rng.multinomial(n_negative,negative/n_negative,size=size)
        auc[start:start+size]=(a*(np.cumsum(b,axis=1)-.5*b)).sum(1)/(n_positive*n_negative)
        fp=np.cumsum(b[:,::-1],axis=1)/n_negative;tp=np.cumsum(a[:,::-1],axis=1)/n_positive
        tpr[start:start+size]=np.where(fp<=.01+1e-15,tp,0).max(1)
    return auc,tpr

def paired_record_bootstrap(scores,reference,n_positive,rng,count=2000):
    n=len(scores);negative=n-n_positive;layouts=[]
    for score in (scores,reference):
        order=np.argsort(score,kind='stable');sorted_score=np.asarray(score)[order];starts=np.r_[0,np.flatnonzero(np.diff(sorted_score)!=0)+1]
        layouts.append((order,starts))
    output=np.empty((4,count))
    for start in range(0,count,50):
        size=min(50,count-start)
        a=rng.multinomial(n_positive,np.full(n_positive,1/n_positive),size=size);b=rng.multinomial(negative,np.full(negative,1/negative),size=size)
        positive_weights=np.concatenate((a,np.zeros_like(b)),axis=1);negative_weights=np.concatenate((np.zeros_like(a),b),axis=1)
        for j,(order,starts) in enumerate(layouts):
            p=np.add.reduceat(positive_weights[:,order],starts,axis=1);q=np.add.reduceat(negative_weights[:,order],starts,axis=1)
            output[2*j,start:start+size]=(p*(np.cumsum(q,axis=1)-.5*q)).sum(1)/(n_positive*negative)
            fp=np.cumsum(q[:,::-1],axis=1)/negative;tp=np.cumsum(p[:,::-1],axis=1)/n_positive
            output[2*j+1,start:start+size]=np.where(fp<=.01+1e-15,tp,0).max(1)
    return output

def joint_record_bootstrap(scores,n_positive,rng,count=2000):
    """Share the identical record multiplicities across all compared methods."""
    n=len(next(iter(scores.values())));negative=n-n_positive;layouts={};output={}
    for name,score in scores.items():
        order=np.argsort(score,kind='stable');ordered=np.asarray(score)[order]
        layouts[name]=(order,np.r_[0,np.flatnonzero(np.diff(ordered)!=0)+1]);output[name]=np.empty((2,count))
    for start in range(0,count,50):
        size=min(50,count-start)
        a=rng.multinomial(n_positive,np.full(n_positive,1/n_positive),size=size);b=rng.multinomial(negative,np.full(negative,1/negative),size=size)
        positive_weights=np.concatenate((a,np.zeros_like(b)),axis=1);negative_weights=np.concatenate((np.zeros_like(a),b),axis=1)
        for name,(order,starts) in layouts.items():
            p=np.add.reduceat(positive_weights[:,order],starts,axis=1);q=np.add.reduceat(negative_weights[:,order],starts,axis=1)
            output[name][0,start:start+size]=(p*(np.cumsum(q,axis=1)-.5*q)).sum(1)/(n_positive*negative)
            fp=np.cumsum(q[:,::-1],axis=1)/negative;tp=np.cumsum(p[:,::-1],axis=1)/n_positive
            output[name][1,start:start+size]=np.where(fp<=.01+1e-15,tp,0).max(1)
    return output

def privacy_job(task):
    values,frame=task;base=dict(zip(GROUP,values));n=2000;aggregated={};reference=[]
    import hashlib,pickle
    cache=OUTPUT/'privacy_jobs';cache.mkdir(exist_ok=True)
    checkpoint=cache/(hashlib.sha256(repr(values).encode()).hexdigest()+'.pkl')
    if checkpoint.exists():
        with checkpoint.open('rb') as f:return pickle.load(f)
    for seed,g in frame.groupby('seed'):
        alpha=0 if base['pipeline']=='LSC' else 1
        spec_key=f"{base['pipeline']}_{base['strategy']}_{base['prep']}_{int(base['multiple'])}c_k5_a{alpha}"
        directory=OUTPUT/'jobs'/f"{base['dataset']}_{base['prep']}_50_{seed}"
        path=directory/f"scores_{base['study']}_{spec_key}_{base['setting']}_{base['rate']:g}.npz"
        with np.load(path) as data:
            count=int(data['n_positive'])
            rng=np.random.default_rng(public_seed(seed,'v6_bootstrap_paired',*values))
            draws=joint_record_bootstrap({method:data[method] for method in g.method.unique()},count,rng)
            f,ft=draws['FRESH-RETRAIN']
            for method,(a,t) in draws.items():
                aggregated.setdefault(method,[]).append((a,t,a-f,t-ft))
    rows=[];fresh_boot=None
    for method,parts in aggregated.items():
        means=np.mean(np.asarray(parts),axis=0);g=frame[frame.method.eq(method)];row={**base,'method':method,'attack':'selected','selected_components':'; '.join(f'{key}:{count}' for key,count in g.selected_attack.value_counts().items()),'n_seeds':g.seed.nunique(),'lira_auc':g.lira_auc.mean(),'tpr_at_1fpr':g.tpr_at_1fpr.mean(),'excess_auc_vs_fresh':g.excess_auc_vs_fresh.mean()}
        for index,metric in enumerate(('auc','tpr_at_1fpr','excess_auc','excess_tpr_at_1fpr')):row[metric+'_ci_low'],row[metric+'_ci_high']=np.quantile(means[index],[.025,.975])
        row['headline']=base['study']=='main' and base['setting']=='random' and base['rate'] in (.05,.1);rows.append(row)
    result=pd.DataFrame(rows);fresh=result[result.method.eq('FRESH-RETRAIN')].iloc[0]
    calibration={**base,'fresh_auc':fresh.lira_auc,'auc_ci_low':fresh.auc_ci_low,'auc_ci_high':fresh.auc_ci_high,'n_seeds':int(fresh.n_seeds),'headline':bool(fresh.headline),
        'passed':bool(.45<=fresh.lira_auc<=.55 and fresh.auc_ci_low<=.5<=fresh.auc_ci_high),'resamples':2000,'bootstrap':'records, stratified by seed; mean per-seed AUC'}
    answer=(result,calibration)
    with checkpoint.open('wb') as f:pickle.dump(answer,f,protocol=5)
    print(f'v6 bootstrap {values} complete',flush=True)
    return answer

def collect():
    paths=sorted((OUTPUT/'jobs').glob('*/*_pilot.csv'));pilot=pd.concat([pd.read_csv(p,low_memory=False) for p in paths],ignore_index=True)
    health=pd.concat([pd.read_csv(p) for p in sorted((OUTPUT/'jobs').glob('*/*_health.csv'))],ignore_index=True)
    exact=pd.concat([pd.read_csv(p) for p in sorted((OUTPUT/'jobs').glob('*/*_exact.csv'))]+[pd.read_csv(OUTPUT/'engineering_exactness.csv')],ignore_index=True)
    if len(pilot)!=22050 or len(health)!=585:raise AssertionError(f'Incomplete v6 main/LSC grid: {len(pilot)} pilot rows, {len(health)} health rows; expected 22050 / 585')
    selected=pilot[pilot.attack.eq('selected')];keys=GROUP+['seed','method']
    if selected.duplicated(keys).any():raise AssertionError('Duplicate selected-attack rows')
    from .protocol import seeds
    if not np.isfinite(pilot[['lira_auc','tpr_at_1fpr','tpr_at_5fpr']].to_numpy(float)).all():raise AssertionError('Incomplete/nonfinite attack measurements')
    for values,g in selected.groupby(GROUP+['method'],dropna=False):
        if g.seed.nunique()!=len(seeds(values[0])):raise AssertionError(f'Incomplete seed grid: {values}')
    for choice in ('anchor','full'):
        chosen=selected[selected.selected_attack.eq(choice)];reference=pilot[pilot.attack.eq(choice)]
        paired=chosen.merge(reference,on=keys,suffixes=('_selected','_component'))
        if len(paired)!=len(chosen):raise AssertionError('Missing selected-attack component')
        for field in ('lira_auc','tpr_at_1fpr','tpr_at_5fpr'):
            if not np.array_equal(paired[field+'_selected'],paired[field+'_component']):raise AssertionError('Selected attack differs from its shadow-only choice')
    previous_columns=pd.read_csv(ROOT/'results/v5/pilot_results.csv',nrows=0).columns
    for column in previous_columns:
        if column not in pilot:pilot[column]=np.nan
    timing_keys=['dataset','seed','study','pipeline','multiple','n_anchors','setting','rate']
    ref=pilot[pilot.study.eq('main')&pilot.strategy.eq('NONPRIVATE')&pilot.prep.eq('PUBLIC')&pilot.method.eq('MATCHED-RETRAIN')&pilot.attack.eq('selected')]
    ref=ref[timing_keys+['seconds','update_seconds']].rename(columns={'seconds':'reference_matched_seconds','update_seconds':'reference_matched_update_seconds'})
    pilot=pilot.merge(ref,on=timing_keys,how='left')
    pilot['np_matched_seconds']=pilot.reference_matched_seconds;pilot['speedup_vs_np_matched']=pilot.reference_matched_seconds/pilot.seconds;pilot['speedup_update_vs_np_matched']=pilot.reference_matched_update_seconds/pilot.update_seconds;pilot['speedup_matched']=pilot.speedup_vs_np_matched
    pilot['np_reference_seconds']=pilot.reference_matched_seconds;pilot['np_reference_update_seconds']=pilot.reference_matched_update_seconds
    calibration_path=OUTPUT/'calibration.csv'
    if calibration_path.exists():
        calibration=pd.read_csv(calibration_path)[GROUP+['passed']]
        pilot=pilot.drop(columns=['calibrated','calibration_status'],errors='ignore').merge(calibration,on=GROUP,how='left')
        pilot['calibrated']=pilot.passed.eq(True);pilot['calibration_status']=np.where(pilot.calibrated,'calibrated','uncalibrated');pilot=pilot.drop(columns='passed')
    pilot.to_csv(OUTPUT/'pilot_results.csv',index=False);health.to_csv(OUTPUT/'base_health.csv',index=False);exact.to_csv(OUTPUT/'exactness.csv',index=False)
    unhealthy=~health.converged.astype(bool)|health.apply(lambda r:r.occupied_clusters<SPECS[r.dataset][2],axis=1)
    health[unhealthy].to_csv(OUTPUT/'health_failures.csv',index=False)
    pilot[pilot.setting.eq('adversarial')].to_csv(OUTPUT/'adversarial.csv',index=False)
    pilot[pilot.setting.eq('random')&pilot.rate.eq(.01)].to_csv(OUTPUT/'diagnostic_1pct.csv',index=False)
    alpha_paths=sorted((OUTPUT/'jobs').glob('*/alpha_target_*.csv'))
    if alpha_paths:pd.concat([pd.read_csv(p) for p in alpha_paths],ignore_index=True).to_csv(OUTPUT/'lsc_alpha_selection.csv',index=False)
    oracle_paths=sorted((OUTPUT/'jobs').glob('*/oracle_lsc_*.csv'))
    if oracle_paths:
        grid=pd.concat([pd.read_csv(p) for p in oracle_paths],ignore_index=True);grid.to_csv(OUTPUT/'lsc_oracle_grid.csv',index=False)
        grid.loc[grid.groupby(['dataset','seed','strategy','prep']).acc.idxmax()].to_csv(OUTPUT/'lsc_oracle.csv',index=False)
    return pilot,health,exact

def utility_statistics(health):
    base=health[health.study.eq('main')];summary=base.groupby(['dataset','pipeline','strategy','prep','multiple','n_anchors']).agg(acc_mean=('acc','mean'),acc_std=('acc','std'),nmi_mean=('nmi','mean'),nmi_std=('nmi','std'),ari_mean=('ari','mean'),ari_std=('ari','std'),n_seeds=('seed','nunique')).reset_index();summary.to_csv(OUTPUT/'utility_summary.csv',index=False)
    tests=[]
    for multiple in (5,20):
        for strategy,prep in [('RANDOM','DI'),('PUBLIC','PUBLIC')]:
            for name,g in base[base.multiple.eq(multiple)].groupby('dataset'):
                ref=g[g.strategy.eq('NONPRIVATE')].set_index('seed').acc;candidate=g[g.strategy.eq(strategy)&g.prep.eq(prep)].set_index('seed').acc;paired=pd.concat([ref,candidate],axis=1,keys=['reference','candidate']).dropna();diff=paired.candidate-paired.reference
                p=1. if np.all(diff==0) else float(wilcoxon(diff,alternative='two-sided').pvalue)
                tests.append(dict(dataset=name,multiple=multiple,strategy=strategy,prep=prep,n_pairs=len(paired),acc_loss=-float(diff.mean()),wilcoxon_p=p))
    tests=pd.DataFrame(tests);tests['holm_p']=np.nan
    for _,g in tests.groupby(['multiple','strategy','prep']):
        order=g.sort_values('wilcoxon_p');adjusted=np.maximum.accumulate(order.wilcoxon_p.to_numpy()*(len(order)-np.arange(len(order))));tests.loc[order.index,'holm_p']=np.minimum(adjusted,1.)
    tests['significant_loss']=tests.holm_p.lt(.05)&tests.acc_loss.gt(.05);tests.to_csv(OUTPUT/'wilcoxon.csv',index=False)

def capacity(pilot):
    old=pd.read_csv(ROOT/'results/v5/capacity_law.csv');old=old[old.version.ne('v2')]
    new=cells(pilot[pilot.study.eq('main')&pilot.strategy.eq('NONPRIVATE')],'v6_main','v6 equal-capacity, all NEVER controls','selected')
    all_cells=pd.concat([old,pd.DataFrame(new)],ignore_index=True);all_cells['family']=all_cells.version.str[:2]
    pooled=all_cells.groupby(['family','dataset','n_anchors']).agg(samples_per_anchor=('samples_per_anchor','mean'),excess_auc_vs_fresh=('excess_auc_vs_fresh','mean')).reset_index();rho,p=spearmanr(np.log(pooled.samples_per_anchor),pooled.excess_auc_vs_fresh)
    all_cells.to_csv(OUTPUT/'capacity_law.csv',index=False);pooled.to_csv(OUTPUT/'capacity_law_cells.csv',index=False);pd.DataFrame([dict(spearman_rho=rho,p_value=p,n_cells=len(pooled))]).to_csv(OUTPUT/'capacity_law_correlation.csv',index=False)

def run_privacy():
    pilot,health,exact=collect();selected=pilot[pilot.attack.eq('selected')&pilot.lira_auc.notna()]
    tasks=list(selected.groupby(GROUP,dropna=False))
    with ProcessPoolExecutor(max_workers=4) as ex:results=list(ex.map(privacy_job,tasks))
    pd.concat([r[0] for r in results],ignore_index=True).to_csv(OUTPUT/'privacy.csv',index=False);pd.DataFrame([r[1] for r in results]).to_csv(OUTPUT/'calibration.csv',index=False)
    utility_statistics(health);capacity(pilot)
    collect()
