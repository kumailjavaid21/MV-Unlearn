import numpy as np
import pandas as pd
from .protocol import OUTPUT,ROOT,MAIN

def decide(pilot,health,calibration,exact):
    rows=[]
    def add(name,passed,observed,threshold,notes=''):
        rows.append(dict(criterion=name,passed=bool(passed),observed=str(observed),threshold=threshold,notes=notes))
    selected=calibration[calibration.attack.eq('selected')];n=int(selected.calibrated.sum());total=len(selected)
    failed=selected[~selected.calibrated].groupby('dataset').size();worst=int(failed.max()) if len(failed) else 0
    add('E1',total>0 and n/total>=.95 and worst<=2,f'{n}/{total} ({n/max(total,1):.3%}); maximum failures/dataset={worst}',
        '>=95% own-FRESH selected AUC in [.45,.55]; <=2 failing cells per dataset')
    scale=pd.read_csv(OUTPUT/'scaling_summary.csv');checks=[];details=[]
    for name in ('NUS-WIDE-OBJ','Reuters'):
        g=scale[scale.dataset.eq(name)&scale.request_type.eq('single')&scale.timing_mode.eq('UPDATE')]
        pub=g[g.strategy.eq('PUBLIC')];random=g[g.strategy.eq('RANDOM')];npfit=g[g.method.eq('MATCHED-RETRAIN')]
        p=pub[pub.n_train.eq(pub.n_full)].iloc[0];r=random[random.n_train.eq(random.n_full)].iloc[0]
        good=p.median_slope<=.2 and r.mean_slope<=.3 and npfit.median_slope.iloc[0]>=.7 and p.median_ratio_vs_matched>=10 and p.median_ratio_vs_fresh>=30 and r.mean_ratio_vs_matched>=10 and r.mean_ratio_vs_fresh>=30
        checks.append(good);details.append(f'{name}: PUBLIC median slope={p.median_slope:.4f}, RANDOM mean slope={r.mean_slope:.4f}, MATCHED slope={npfit.median_slope.iloc[0]:.4f}; PUBLIC full ratios={p.median_ratio_vs_matched:.2f}/{p.median_ratio_vs_fresh:.2f}; RANDOM={r.mean_ratio_vs_matched:.2f}/{r.mean_ratio_vs_fresh:.2f}')
    add('E2',all(checks),'; '.join(details),'Both datasets: PUBLIC median UPDATE slope<=.2; RANDOM mean UPDATE slope<=.3; MATCHED median slope>=.7; both speedups>=10x/30x',
        'Ratios use matched/fresh UPDATE baselines; ratio of mean latencies for RANDOM, ratio of medians for PUBLIC. All 50 single requests count, including anchor hits.')
    base=health[health.study.eq('main')&health.pipeline.eq('MVAG')]
    keys=['dataset','strategy','prep','multiple'];utility=base.groupby(keys).acc.mean()
    gaps=[]
    for name in MAIN:
        gaps.append((name,float(utility.loc[(name,'NONPRIVATE','PUBLIC',5)]-utility.loc[(name,'RANDOM','DI',20)])))
    mean=float(np.mean([g for _,g in gaps]));within=sum(g<=.05 for _,g in gaps)
    add('E3',mean<=.03 and within>=6,f'macro ACC loss={mean:.6f}; within .05 on {within}/8; '+', '.join(f'{d}:{g:+.4f}' for d,g in gaps),
        'Macro ACC loss<=.03 and per-dataset loss<=.05 on >=6/8 datasets','Seed means first, then an equal-weight mean of all eight datasets. Main capacity 20c is fixed before utility evaluation.')
    distribution=pd.read_csv(OUTPUT/'distributional_test.csv');random=pilot[pilot.study.eq('main')&pilot.strategy.eq('RANDOM')&pilot.multiple.eq(20)&pilot.attack.eq('selected')&pilot.headline]
    deletion=random[random.method.eq('R-DELETE')];fresh=random[random.method.eq('FRESH-RETRAIN')]
    excess=float(deletion.excess_auc_vs_fresh.mean());t=float(deletion.tpr_at_1fpr.mean());f=float(fresh.tpr_at_1fpr.mean());ratio=t/f if f>0 else 1. if t==0 else np.inf
    all_exact=bool(len(exact)>0 and exact.passed.all());dist=bool(len(distribution)==4 and distribution.p_value.gt(.01).all())
    add('E4',all_exact and dist and excess<=.02 and ratio<=1.5,f'{int(exact.passed.sum())}/{len(exact)} deterministic audits; distribution min p={distribution.p_value.min():.6f}; pooled excess AUC={excess:.6f}; TPR ratio={ratio:.6f}',
        'All audits; all four p>.01; pooled R-DELETE excess AUC<=.02 and TPR ratio<=1.5','Privacy pool: both 20c RANDOM preps, all random 5%/10% cells; calibrated-subset results are separately reported.')
    old=pd.read_csv(ROOT/'results/v4/base_health.csv',low_memory=False);old=old[old.pipeline.eq('LSC')&old.alpha.eq(1)&old.status.eq('complete')&old.dataset.isin(['Handwritten','OutdoorScene','MNIST-10k','Reuters'])]
    new=health[health.study.eq('lsc')];combined=pd.concat([old[['dataset','strategy','seed','acc']],new[['dataset','strategy','seed','acc']]],ignore_index=True)
    means=combined.groupby(['dataset','strategy']).acc.mean().unstack();means['public_loss']=means.NONPRIVATE-means.PUBLIC
    means.reset_index().to_csv(OUTPUT/'lsc_five_dataset_utility.csv',index=False);loss=float(means.public_loss.mean());lsc=exact[exact.pipeline.eq('LSC')&exact.dataset.eq('NUS-WIDE-OBJ')]
    add('E5',len(means)==5 and len(lsc)>0 and lsc.passed.all() and loss<=.03,f'{int(lsc.passed.sum())}/{len(lsc)} NUS LSC audits; five-dataset macro ACC loss={loss:.6f}',
        'NUS LSC audits pass; five-dataset PUBLIC-LSC macro ACC loss<=.03','Reads four v4 baseline LSC datasets at alpha=1 without rerunning or changing v4. Adds v5 NUS-WIDE-OBJ only.')
    capacity=pd.read_csv(OUTPUT/'capacity_law_correlation.csv').iloc[0]
    add('E6',capacity.spearman_rho<=-.5,f'rho={capacity.spearman_rho:.6f}; p={capacity.p_value:.6g}; cells={int(capacity.n_cells)}',
        'Spearman correlation <=-.5 over v3/v4 capacity cells','V2 is plotted as a distinct protocol and excluded from the correlation. Duplicate v3 main/sweep dataset/m cells are pooled once.')
    result=pd.DataFrame(rows);result.to_csv(OUTPUT/'decision.csv',index=False);return result
