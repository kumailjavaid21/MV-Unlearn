"""Read completed measurements, apply preregistered gates, emit paper artifacts."""
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .common import ROOT,OUTPUT,CACHE,DATASETS,elapsed_accounting
from .baselines import configs

PAPER=OUTPUT/'paper'
PALETTE=['#0072B2','#E69F00','#009E73','#D55E00','#CC79A7','#56B4E9','#000000','#999999']


def read(name):return pd.read_csv(OUTPUT/name,low_memory=False,float_precision='round_trip',keep_default_na=name!='decision.csv')


def escaped(value):
    if pd.isna(value):return '--'
    if isinstance(value,(float,np.floating)):return f'{value:.6g}'
    text=str(value)
    if text.startswith('$'):return text
    for old,new in [('\\',r'\textbackslash{}'),('_',r'\_'),('%',r'\%'),('&',r'\&'),('#',r'\#')]:text=text.replace(old,new)
    return text


def table(name,frame,display=None):
    frame.to_csv(PAPER/f'{name}.csv',index=False);shown=frame if display is None else display
    lines=[r'\begin{tabular}{'+'l'*len(shown.columns)+'}',r'\toprule',' & '.join(map(escaped,shown.columns))+r' \\',r'\midrule']
    lines.extend(' & '.join(map(escaped,row))+r' \\' for row in shown.itertuples(index=False,name=None))
    lines.extend([r'\bottomrule',r'\end{tabular}']);(PAPER/f'{name}.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    printed='\n'+name+'\n'+shown.to_string(index=False)+'\n'
    with (OUTPUT/'ALL_TABLES.txt').open('a',encoding='utf-8') as stream:stream.write(printed)
    print(printed,flush=True)


def utility_tables():
    raw=read('reservoir_utility_seeds.csv');refs=read('reference_utility_seeds.csv');tests=read('reservoir_utility_inference.csv')
    summary=read('reservoir_utility.csv');shown=[]
    for _,row in summary.iterrows():
        item=dict(dataset=row.dataset,prep=row.prep,r_multiple=int(row.r_multiple),m=int(row.n_anchors),r=int(row.r),seeds=int(row.n_seeds))
        for metric in ('acc','nmi','ari'):
            test=tests[tests.dataset.eq(row.dataset)&tests.prep.eq(row.prep)&tests.r_multiple.eq(row.r_multiple)&tests.metric.eq(metric)].iloc[0]
            mark=r'^{\dagger}' if test.holm_p<.05 else ''
            item[metric.upper()]=f'${row[metric+"_mean"]:.4f}\\pm{row[metric+"_std"]:.4f}{mark}$'
        shown.append(item)
    table('T1_reservoir_utility',summary,pd.DataFrame(shown))
    refsummary=refs.groupby(['dataset','strategy','prep']).agg(**{metric+'_'+stat:(metric,stat) for metric in ('acc','nmi','ari') for stat in ('mean','std')},n_seeds=('seed','nunique')).reset_index()
    table('T1b_frozen_references',refsummary)
    table('T2_paired_utility_inference',tests)
    from ..v6_1.statistics import exact_wilcoxon,hodges_lehmann,holm
    comparisons=[]
    for (name,strategy,prep),group in refs[refs.strategy.ne('NONPRIVATE')].groupby(['dataset','strategy','prep']):
        ni=refs[refs.dataset.eq(name)&refs.strategy.eq('NONPRIVATE')].set_index('seed')
        for metric in ('acc','nmi','ari'):
            difference=group.set_index('seed')[metric].sort_index()-ni[metric].sort_index()
            test=exact_wilcoxon(difference.to_numpy())
            comparisons.append(dict(dataset=name,strategy=strategy,prep=prep,metric=metric,n_pairs=len(difference),mean_paired_difference=difference.mean(),wilcoxon_p=test['pvalue'],**hodges_lehmann(difference.to_numpy())))
    reference_tests=pd.DataFrame(comparisons);reference_tests['holm_p']=np.nan
    for _,group in reference_tests.groupby(['strategy','prep','metric']):
        assert len(group)==4;reference_tests.loc[group.index,'holm_p']=holm(group.wilcoxon_p.to_numpy())
    reference_tests.to_csv(OUTPUT/'reference_utility_inference.csv',index=False);table('T2c_reference_inference',reference_tests)
    primary=summary[summary.prep.eq('DI')&summary.r_multiple.eq(5)].merge(refsummary[refsummary.strategy.eq('NONPRIVATE')][['dataset','acc_mean','acc_std']],on='dataset',suffixes=('_reservoir','_nonprivate'))
    primary['gap_acc_points']=100*(primary.acc_mean_nonprivate-primary.acc_mean_reservoir)
    table('T2b_primary_representativeness',primary[['dataset','acc_mean_reservoir','acc_std_reservoir','acc_mean_nonprivate','acc_std_nonprivate','gap_acc_points','n_seeds']])


def baseline_summary():
    frame=read('ginart_baselines.csv');keys=['dataset','method','prep','n_anchors']
    metrics=['acc','nmi','ari','single_mean_ms','single_median_ms','single_p99_ms','single_retrain_trigger_rate','batch_5pct_seconds','stream_mean_update_ms','stream_retrain_trigger_rate','train_update_seconds','amortised_train_plus_stream_seconds']
    summary=frame.groupby(keys).agg(**{metric+'_'+stat:(metric,stat) for metric in metrics for stat in ('mean','std')},n_seeds=('seed','nunique'),guarantee=('guarantee','first'),peak_traced_bytes_seed0=('peak_traced_bytes_seed0','max')).reset_index()
    summary['variant_role']=np.where(summary.method.isin(['Q-half','DC-w8','DC-w32']),'sensitivity','primary')
    summary.to_csv(OUTPUT/'ginart_baselines_summary.csv',index=False)
    return summary


def structure_table():
    columns=['dataset','seed','method','n_train','request_type','request','epsilon_by_view','gamma','requested_width','nominal_widths_by_view','widths_by_view','width_reductions','minimum_leaf_sizes','leaf_sizes_by_view','leaf_caps','root_padding']
    parts=[pd.read_csv(path,usecols=columns) for path in CACHE.glob('jobs/*/B_*_requests.csv') if path.name.startswith(('B_Q-','B_DC-'))]
    frame=pd.concat(parts,ignore_index=True)
    frame['n_retained']=frame.n_train-np.where(frame.request_type.eq('single'),1,np.where(frame.request_type.eq('stream'),frame.request,np.rint(.05*frame.n_train)))
    frame.to_csv(OUTPUT/'ginart_structure.csv',index=False);rows=[]
    for (name,method,kind),g in frame[frame.method.str.startswith('DC-')].groupby(['dataset','method','request_type']):
        nominal=[v for value in g.nominal_widths_by_view for v in json.loads(value)]
        effective=[v for value in g.widths_by_view for v in json.loads(value)]
        sizes=[v for value in g.leaf_sizes_by_view for view in json.loads(value) for v in view]
        rows.append(dict(dataset=name,method=method,request_type=kind,n_seeds=g.seed.nunique(),n_calls=len(g),n_retained_min=int(g.n_retained.min()),n_retained_max=int(g.n_retained.max()),nominal_widths=str(sorted(set(nominal))),effective_widths=str(sorted(set(effective))),minimum_leaf_size=min(sizes),calls_with_width_reduction=int(g.width_reductions.gt(0).sum()),calls_with_leaf_cap=int(g.leaf_caps.gt(0).sum()),sum_leaf_caps=int(g.leaf_caps.sum()),root_padding_max=int(g.root_padding.max())))
    table('T7e_dc_structure',pd.DataFrame(rows))


def decisions():
    rows=[]
    def add(key,passed,observed,threshold):rows.append(dict(criterion=key,status='N/A' if passed is None else 'PASS' if bool(passed) else 'FAIL',observed=observed,threshold=threshold))
    exact=read('exactness.csv');distribution=read('distributional_test.csv')
    passed=bool(exact.passed.all()&exact.labels_identical.all()&exact.max_abs_diff.lt(1e-8).all()&distribution.p_value.gt(.01).all())
    add('G1',passed,f'{len(exact)} deterministic audits; max S0 diff {exact.max_abs_diff.max():.4g}; chi-square p='+','.join(f'{p:.6g}' for p in distribution.p_value),'all labels identical and S0 diff <1e-8; both distributional p >0.01')
    inference=read('reservoir_utility_inference.csv');primary=inference[inference.prep.eq('DI')&inference.r_multiple.eq(5)&inference.metric.eq('acc')]
    gaps=-100*primary.set_index('dataset').mean_paired_difference;mnist=float(gaps['MNIST-10k']);macro=float(gaps.mean())
    add('G2',mnist<=5 and macro<=2,f'MNIST gap {mnist:.6g} ACC points; macro four-dataset gap {macro:.6g} points','MNIST <=5 points AND macro gap <=2 points, DI r=5m')
    reservoir=read('reservoir_timing.csv');refs=read('reference_timing.csv');baseline=read('ginart_baselines.csv');efficiency=[]
    for name in ('MNIST-10k','Reuters','NUS-WIDE-OBJ'):
        if name=='NUS-WIDE-OBJ':
            r=baseline[baseline.dataset.eq(name)&baseline.method.eq('RESERVOIR-DI')];ni=baseline[baseline.dataset.eq(name)&baseline.method.eq('NONPRIVATE-MATCHED')]
            single=float(ni.single_mean_ms.mean()/r.single_mean_ms.mean());batch=float(ni.batch_5pct_seconds.mean()/r.batch_5pct_seconds.mean());seeds=int(r.seed.nunique());m=int(r.n_anchors.iloc[0])
        else:
            r=reservoir[reservoir.dataset.eq(name)&reservoir.prep.eq('DI')&reservoir.r_multiple.eq(5)];ni=refs[refs.dataset.eq(name)&refs.method.eq('MATCHED-RETRAIN')]
            single=float(ni[ni.request_type.eq('single')].update_seconds.mean()/r[r.request_type.eq('single')].update_seconds.mean())
            batch=float(ni[ni.request_type.eq('batch_5pct')].update_seconds.mean()/r[r.request_type.eq('batch_5pct')].update_seconds.mean());seeds=int(r.seed.nunique());m=int(r.n_anchors.iloc[0])
        efficiency.append(dict(dataset=name,single_speedup=single,batch_5pct_speedup=batch,n_seeds=seeds,n_anchors=m))
    speed=pd.DataFrame(efficiency);speed.to_csv(OUTPUT/'efficiency_comparison.csv',index=False)
    slopes=read('reservoir_scaling_slopes.csv');main=slopes[slopes.prep.eq('DI')]
    ok=bool(speed.single_speedup.ge(5).all()&speed.batch_5pct_speedup.ge(1.5).all()&main.mean_update_slope.le(.3).all())
    add('G3',ok,'; '.join(f'{r.dataset}: single {r.single_speedup:.4g}x, batch {r.batch_5pct_speedup:.4g}x' for r in speed.itertuples())+'; slopes '+', '.join(f'{r.dataset}={r.mean_update_slope:.4g}' for r in main.itertuples()),'all three full-n singles >=5x; all three 5% batches >=1.5x; both fixed-m DI slopes <=0.3')
    privacy=read('privacy.csv');deleted=privacy[privacy.method.eq('R-DELETE')];excess=float(deleted.excess_auc.mean());tpr=float(deleted.tpr_at_1fpr.mean());fresh=float(deleted.fresh_tpr_at_1fpr.mean());ratio=tpr/fresh if fresh else (1. if not tpr else np.inf)
    add('G4',excess<=.02 and ratio<=1.5,f'pooled excess AUC {excess:.6g}; TPR@1% {tpr:.6g}, own FRESH {fresh:.6g}, ratio {ratio:.6g}; all {len(deleted)} cells included','mean selected excess AUC <=0.02; ratio of pooled mean TPR@1% to own FRESH <=1.5')
    compare=[]
    for name,group in baseline.groupby('dataset'):
        means=group.groupby('method')[['single_mean_ms','batch_5pct_seconds']].mean();pub=means.loc['PUBLIC']
        q=means.loc['Q-default'];dc=means.loc['DC-default'];passed=bool((pub<q).all()&(pub<dc).all())
        compare.append(dict(dataset=name,public_single_ms=pub.single_mean_ms,q_single_ms=q.single_mean_ms,dc_single_ms=dc.single_mean_ms,
                            public_batch_seconds=pub.batch_5pct_seconds,q_batch_seconds=q.batch_5pct_seconds,dc_batch_seconds=dc.batch_5pct_seconds,passed=passed))
    comparison=pd.DataFrame(compare);comparison.to_csv(OUTPUT/'public_ginart_comparison.csv',index=False)
    count=int(comparison.passed.sum());add('G5',count>=3,f'PUBLIC lower than both corrected default pipelines for singles and batch on {count}/4 datasets','at least 3/4 datasets; five paired seeds; paper defaults')
    add('G6',None,'No supplied >=100000-record file present; optional run skipped','PUBLIC slope <=0.2 only if large file supplied')
    result=pd.DataFrame(rows);result.to_csv(OUTPUT/'decision.csv',index=False);return result


def all_tables(manifest):
    utility_tables()
    table('T3_update_timing',read('timing_summary.csv'))
    table('T3b_efficiency',read('efficiency_comparison.csv'))
    table('T4_reservoir_scaling',read('reservoir_scaling_summary.csv'))
    table('T4b_scaling_slopes',read('reservoir_scaling_slopes.csv'))
    exact=read('exactness.csv');keys=['dataset','study','prep']
    audit=exact.groupby(keys,dropna=False).agg(audits=('passed','size'),passed=('passed','sum'),max_abs_diff=('max_abs_diff','max'),identical_labels=('labels_identical','all')).reset_index()
    table('T5_exactness',audit);table('T5b_distributional',read('distributional_test.csv'))
    table('T6_selected_privacy',read('privacy.csv'));table('T6b_fresh_calibration',read('privacy_calibration.csv'))
    summary=baseline_summary();shown=[]
    for _,r in summary.iterrows():
        row=dict(dataset=r.dataset,method=r.method,seeds=int(r.n_seeds))
        for metric,label in [('acc','ACC'),('nmi','NMI'),('ari','ARI'),('single_mean_ms','single mean ms'),('batch_5pct_seconds','5% batch s'),('amortised_train_plus_stream_seconds','amortised s/request')]:row[label]=f'${r[metric+"_mean"]:.4g}\\pm{r[metric+"_std"]:.3g}$'
        row['mean seed median ms']=r.single_median_ms_mean;row['mean seed p99 ms']=r.single_p99_ms_mean;row['retrain rate']=r.single_retrain_trigger_rate_mean;row['peak traced MiB (seed 0)']=r.peak_traced_bytes_seed0/2**20
        row['guarantee']='conditional exact / distributional' if r.method.startswith(('Q-','DC-','RESERVOIR')) else 'distributional' if r.method.startswith('RANDOM') else 'frozen PUBLIC exact' if r.method=='PUBLIC' else 'fresh reference' if r.method=='NONPRIVATE-FRESH' else 'matched reference'
        shown.append(row)
    shown=pd.DataFrame(shown);primary=summary.variant_role.eq('primary')
    table('T7_baselines',summary[primary],shown.loc[primary.to_numpy()])
    if (~primary).any():table('T7d_ginart_sensitivity',summary[~primary],shown.loc[(~primary).to_numpy()])
    table('T7b_public_vs_ginart',read('public_ginart_comparison.csv'))
    params=read('ginart_baselines.csv');params=params[params.method.str.startswith(('Q-','DC-'))]
    params=params.copy();params['stream_final_n_train']=params.n_train-200
    table('T7c_ginart_parameters',params[['dataset','seed','method','n_train','epsilon_by_view','gamma','requested_width','nominal_widths_by_view','widths_by_view','width_reductions','minimum_leaf_sizes','leaf_sizes_by_view','leaf_caps','root_padding','stream_final_n_train','final_parameters']])
    structure_table()
    table('A1_unmodified_prototype',read('unmodified_prototype_appendix.csv'));table('A2_conditional_toy_validation',read('ginart_toy_validation.csv'))
    memory=read('memory.csv');summary=memory.groupby(['dataset','prep','method','r_multiple']).agg(peak_traced_bytes=('peak_traced_bytes','max'),resident_cache_bytes=('resident_cache_bytes','max'),row_cache_logical_bytes=('row_cache_logical_bytes','max'),row_cache_unused_backing_bytes=('row_cache_unused_backing_bytes','max'),resident_cache_logical_row_bytes=('resident_cache_logical_row_bytes','max'),released_array_bytes=('released_array_bytes','max'),released_pickle_bytes=('released_pickle_bytes','max'),feature_store_bytes=('feature_store_bytes','max'),n_profiled_calls=('call','size')).reset_index()
    summary.to_csv(OUTPUT/'memory_summary.csv',index=False);table('T8_memory',summary)
    overhead=read('memory_instrumentation_check.csv');table('T8b_instrumentation',overhead)
    table('T8c_instrumentation_test',read('memory_instrumentation_test.csv'))
    table('T9_decision',read('decision.csv'))


def save(fig,name):
    fig.tight_layout();fig.savefig(PAPER/f'{name}.png',dpi=220,bbox_inches='tight');fig.savefig(PAPER/f'{name}.pdf',bbox_inches='tight');plt.close(fig)


def pareto_points():
    utility=read('reservoir_utility_seeds.csv');timing=read('reservoir_timing.csv');refs=read('reference_utility_seeds.csv');rt=read('reference_timing.csv');baseline=read('ginart_baselines.csv');rows=[]
    for name in DATASETS:
        for prep in ('DI','PUBLIC'):
            for multiple in (2,5,10):
                u=utility[utility.dataset.eq(name)&utility.seed.lt(5)&utility.prep.eq(prep)&utility.r_multiple.eq(multiple)]
                t=timing[timing.dataset.eq(name)&timing.seed.lt(5)&timing.prep.eq(prep)&timing.r_multiple.eq(multiple)&timing.request_type.eq('single')]
                rows.append(dict(dataset=name,method=f'RES {multiple}m+{prep}',acc=u.acc.mean(),milliseconds=1000*t.update_seconds.mean(),n_train=int(u.n_train.iloc[0]),n_anchors=int(u.n_anchors.iloc[0]),n_seeds=u.seed.nunique()))
        for strategy,prep,method in [('NONPRIVATE','PUBLIC','MATCHED-RETRAIN'),('PUBLIC','PUBLIC','ROW-DELETE'),('RANDOM','DI','R-DELETE'),('RANDOM','PUBLIC','R-DELETE')]:
            u=refs[refs.dataset.eq(name)&refs.seed.lt(5)&refs.strategy.eq(strategy)&refs.prep.eq(prep)]
            t=rt[rt.dataset.eq(name)&rt.seed.lt(5)&rt.strategy.eq(strategy)&rt.prep.eq(prep)&rt.method.eq(method)&rt.request_type.eq('single')]
            rows.append(dict(dataset=name,method=strategy+('+'+prep if strategy=='RANDOM' else ''),acc=u.acc.mean(),milliseconds=1000*t.update_seconds.mean(),n_train=int(u.n_train.iloc[0]),n_anchors=int(u.n_anchors.iloc[0]),n_seeds=u.seed.nunique()))
    for _,r in baseline.groupby(['dataset','method'],as_index=False).agg(acc=('acc','mean'),milliseconds=('single_mean_ms','mean'),n_train=('n_train','first'),n_anchors=('n_anchors','first'),n_seeds=('seed','nunique')).iterrows():
        if r['method'] in ('Q-default','DC-default'):rows.append(dict(dataset=r.dataset,method=r['method'],acc=r.acc,milliseconds=r.milliseconds,n_train=int(r.n_train),n_anchors=int(r.n_anchors),n_seeds=int(r.n_seeds)))
        elif r.dataset=='NUS-WIDE-OBJ':
            rename={'RESERVOIR-DI':'RES 5m+DI','RESERVOIR-PUBLIC':'RES 5m+PUBLIC','NONPRIVATE-MATCHED':'NONPRIVATE','PUBLIC':'PUBLIC','RANDOM-DI':'RANDOM+DI','RANDOM-PUBLIC':'RANDOM+PUBLIC'}
            if r['method'] in rename:rows.append(dict(dataset=r.dataset,method=rename[r['method']],acc=r.acc,milliseconds=r.milliseconds,n_train=int(r.n_train),n_anchors=int(r.n_anchors),n_seeds=int(r.n_seeds)))
    frame=pd.DataFrame(rows)
    if frame[['acc','milliseconds']].isna().any().any():raise AssertionError('Missing Pareto measurements')
    frame.to_csv(OUTPUT/'pareto_points.csv',index=False);return frame


def figures():
    plt.rcParams.update({'axes.prop_cycle':matplotlib.cycler(color=PALETTE),'font.size':9,'pdf.fonttype':42,'ps.fonttype':42})
    frame=pareto_points();names=DATASETS+['NUS-WIDE-OBJ'];methods=list(dict.fromkeys(frame.method));markers=['o','s','^','v','D','P','X','*','h','>','<']
    fig,axes=plt.subplots(2,3,figsize=(15,8.5));legend={}
    for j,(ax,name) in enumerate(zip(axes.flat,names)):
        part=frame[frame.dataset.eq(name)]
        for i,method in enumerate(methods):
            p=part[part.method.eq(method)]
            if p.empty:continue
            point=ax.scatter(p.milliseconds,p.acc,color=PALETTE[i%len(PALETTE)],marker=markers[i%len(markers)],s=43,edgecolor='black',linewidth=.3,label=method);legend[method]=point
        best=-np.inf;front=[]
        for r in part.sort_values('milliseconds').itertuples():
            if r.acc>best:front.append((r.milliseconds,r.acc));best=r.acc
        if front:ax.plot(*zip(*front),color='gray',ls=':',lw=.8,zorder=0)
        info=part.iloc[0]
        ax.set(xscale='log',xlabel='Mean single-record UPDATE (ms)',ylabel='ACC (fraction)',title=f'({chr(97+j)}) {name}\nn={int(info.n_train):,}, m={int(info.n_anchors)}, seeds=0-4');ax.grid(alpha=.2)
    axes.flat[-1].axis('off');axes.flat[-1].legend([legend[key] for key in methods],methods,loc='center',fontsize=8,ncol=2,frameon=False)
    save(fig,'F1_pareto')
    scale=read('reservoir_scaling_summary.csv');slopes=read('reservoir_scaling_slopes.csv');fig,axes=plt.subplots(1,2,figsize=(10,3.8))
    for j,(ax,name) in enumerate(zip(axes,['Reuters','NUS-WIDE-OBJ'])):
        for prep,marker in [('DI','o'),('PUBLIC','s')]:
            p=scale[scale.dataset.eq(name)&scale.prep.eq(prep)].sort_values('n_train');s=slopes[slopes.dataset.eq(name)&slopes.prep.eq(prep)].mean_update_slope.iloc[0]
            ax.loglog(p.n_train,p.mean_update_ms,marker+'-',label=f'{prep}, slope={s:.3f}')
        ax.set(xlabel='TRAIN size (records)',ylabel='Mean single-record UPDATE (ms)',title=f'({chr(97+j)}) {name}, m={int(p.n_anchors.iloc[0])}, r={int(p.r.iloc[0])}');ax.grid(alpha=.2);ax.legend(fontsize=8)
    save(fig,'F2_reservoir_scaling')
    memory=read('memory.csv');headline=memory[(memory.method.ne('RESERVOIR')|memory.r_multiple.eq(5))].copy();headline.loc[headline.method.eq('RESERVOIR'),'method']='RES 5m+'+headline.loc[headline.method.eq('RESERVOIR'),'prep']
    headline['method']=headline.method.replace({'RESERVOIR-DI':'RES 5m+DI','RESERVOIR-PUBLIC':'RES 5m+PUBLIC'})
    fig,axes=plt.subplots(2,3,figsize=(16,9))
    for j,(ax,name) in enumerate(zip(axes.flat,names)):
        g=headline[headline.dataset.eq(name)].groupby('method')[['peak_traced_bytes','resident_cache_bytes','released_pickle_bytes']].max()/2**20;x=np.arange(len(g))
        for k,(col,label) in enumerate([('peak_traced_bytes','Peak traced call'),('resident_cache_bytes','Resident cache'),('released_pickle_bytes','Released pickle')]):ax.bar(x+(k-1)*.25,np.maximum(g[col],1e-7),.25,label=label,color=PALETTE[k])
        info=headline[headline.dataset.eq(name)].iloc[0]
        ax.set_xticks(x,g.index,rotation=55,ha='right',fontsize=7);ax.set(yscale='log',ylabel='Memory (MiB)',title=f'({chr(97+j)}) {name}, n={int(info.n_train):,}, m={int(info.n_anchors)}');ax.grid(axis='y',alpha=.2)
    axes.flat[-1].axis('off');handles,labels=axes.flat[0].get_legend_handles_labels();axes.flat[-1].legend(handles,labels,loc='center',frameon=False)
    save(fig,'F3_memory')


def readme(manifest):
    decision=read('decision.csv');memory=json.loads((OUTPUT/'memory_protocol.json').read_text());provenance=json.loads((OUTPUT/'ginart_provenance.json').read_text());health=read('health_failures.csv');ginart_health=read('ginart_health_failures.csv');base=read('ginart_baselines.csv');width=base[base.method.str.startswith('DC-')]
    accounting=elapsed_accounting(manifest);elapsed=accounting['accounted_execution_seconds_lower_bound'];manifest['report_elapsed_seconds']=elapsed
    calibration=read('privacy_calibration.csv');warning_count=int((~calibration.calibrated.astype(bool)).sum())
    lines=['# mvunlearn v7 executed research extension','',
        'This run preserves v1-v6.1 and their result files. All new artifacts are under results/v7; ignored working caches use the results/v7/cache junction to the local C: cache. No files were deleted and no packages were installed.',
        '',f'Environment: {manifest["python"]}. CPU only; four scientific workers, one BLAS/OMP/Numba thread each. Accounted execution wall time (checkpoint-based lower bound): {elapsed/3600:.3f} hours, including the 600-second preflight allowance. Calendar span: {accounting["calendar_span_seconds"]/3600:.3f} hours. Unobserved checkpoint-to-resume window: {accounting["unobserved_window_seconds"]/3600:.3f} hours. The runner stopped during memory profiling and resumed on 10 December; its exact termination time and uncheckpointed work are unknown. Calendar time is not reported as fitting time. See interruption_accounting.json and the archived pre-resume manifest. Stage clocks include tests and preservation hashing; the interrupted memory segment is not fully measurable.',
        'Run/resume in the active environment with `python experiments/run_pilot_v7.py --phase all`. Individual phases are utility, exactness, timing, privacy, baselines, memory and paper. `python experiments/run_pilot_v7.py --phase paper` regenerates reports without new scientific fits (the required unit tests still run). `python -B v7/progress.py` gives read-only progress. Reproduction uses the supplied frozen v6/v6.1 contexts/reference caches, the existing private master and the pinned unedited checkout; the runner installs nothing and performs no network requests.',
        '', '## Executed scope', '',
        'Stage A: Handwritten, OutdoorScene, MNIST-10k, Reuters; public seeds 0-9; both DI/PUBLIC preprocessing; m=20c with unchanged v6 caps; r=m,2m,5m,10m capped at TRAIN size. All 320 base fits, 50 independent singles and one 5% batch per cell. Reused v6.1 reference utility is copied without refitting. Frozen context files include the original split, preprocessing and caps.',
        'Reuters/NUS-WIDE-OBJ scaling uses all feasible sizes from 2000,4000,8000,16000,full, ten seeds and both preps, with m=min(20c,400) fixed across n and r=min(5m,n). Main full-n NUS baseline capacity remains its v6 m=620; it is not substituted for the m=400 scaling study.',
        f'Privacy: random 5%/10%, r multiples {manifest["privacy_multiples"]}, both preps, ten seeds, own FRESH/R-DELETE/NO-UNLEARN. Complementary half shadows, 16 on small datasets / 8 on large datasets, reuse the public v6 masks on TRAIN+NEVER. PUBLIC records remain excluded. Frozen preprocessing, fixed target m, v6 LOSO component selection, pooled IN/OUT variance, and paired record bootstrap (2000 per seed). CIs combine record resampling with fixed observed seeds, rather than a seed-level bootstrap.',
        f'Stage B: Handwritten, MNIST-10k, Reuters, NUS-WIDE-OBJ; seeds 0-4; corrected adapters {configs(manifest)}. Fifty independent singles, one 5% batch, and every one of 200 stream requests for each method and seed. Checkpoints 100 and 200 compare corrected Ginart and reservoir pipelines to cold same-key fits. Initial/final per-view leaf sizes and widths are recorded in the parameter table and final_parameters fields. ginart_structure.csv records actual hyperparameters, widths, all leaf sizes and caps at every measured request/population size; T7e summarizes reductions and caps.',
        'Memory: seed 0 for every Stage A/B method/dataset, independent cold train, single hit/miss where applicable, and 5% batch. Stage B also profiles request 200 after replaying PUBLIC/RANDOM history or reconstructing the independent NONPRIVATE retained-set input; reservoir/Ginart use their saved 200-request state and profile one further diagnostic request (201). These separate memory calls never replace scientific stream timings. PUBLIC/RANDOM train profiling starts with the exact frozen/sampled anchors and profiles graph construction; NONPRIVATE, reservoir and Ginart include anchor learning. All call peaks exclude preloaded inputs. Full per-call values are in memory.csv.',
        manifest.get('optional_large','Optional large-file availability not recorded.')+' The MAT label-shape inventory is in raw_inventory.json; the largest supplied dataset has 30000 records.',
        '', '## Budgets and deviations', '',
        'Approved reduction order: privacy r=5m only, Ginart defaults only, optional large study to two sizes. The measured-cost forecast and retained grid were fixed before privacy fits; see budget_plan.json. Actual reductions: '+('; '.join(manifest['reductions']) or 'none')+'.',
        'After the higher measured NUS costs were reported, the user explicitly clarified: finish the mandatory grid and treat 10 hours as a soft budget. The existing reductions remain in place; no mandatory seed or request count is dropped. See budget_preference.json.',
        'The size-dependent paper DC default is primary in all comparisons and G5. Nominal widths 8/32 are sensitivities only, dropped first within the Ginart alternative budget reduction; the Q half-granularity alternative is dropped next if necessary. Nominal/default widths, effective reductions and all resulting leaf sizes are tabulated.',
        'New FRESH NONPRIVATE fits use the private v7 anchor stream. Preliminary v7 FRESH timing files using a public comparison-derived anchor seed were preserved intact in the ignored protocol_archive, excluded from all reported measurements, and remeasured with the private stream. Frozen legacy reference fits and matched initializations remain the explicitly requested v6/v6.1 references.',
        '', '## Randomness and guarantees', '',
        f'Private master SHA-256 only: `{manifest["master_seed_sha256"]}`. The existing ignored master is reused; its bytes and derived private seeds never appear in reports or CSVs. Splits, deletion requests, shadow masks and spectral comparisons are public and reproducible. All newly sampled reservoir/anchor choices, Q phases, DC partitions and fresh anchor starts derive domain-separated streams from that master.',
        'Reservoir priorities are independent per global record and shared across r and preprocessing within a fit; FRESH and shadows get separate banks. F uses a private, fixed per-view seed, cold k-means with n_init=10 small / 3 large, sorted reservoir IDs and R-only cross-view alignment. There is no warm start. Spectral k-means keeps the fixed v6 seed and n_init=3; k=5 graph neighbors.',
        'At r=m with distinct points, F returns the reservoir point set. The legacy v6.1 RANDOM sampler uses a different domain/selection algorithm (direct sampling, rather than global private priority ranks), so identical old anchor IDs/ordering are not asserted. Duplicated coordinates may give redundant-centre differences under cold sklearn k-means; occupied clusters and warnings are retained rather than excluded. At r=n the reservoir learner uses full TRAIN sorted by global record ID, but its private F seed and sorted order need not match the legacy NONPRIVATE start/context order. The sampling-law comparison does not assert identical legacy floating-point centres.',
        'Reservoir R-DELETE equals the deterministic cold same-key learner for fixed requests. After a reservoir hit it rebuilds; a miss uses the v6 dispatcher. IID private ranks make the retained reservoir have the fresh-fit distribution. For fixed r,m,d,V, a hit probability O(r/n) times an O(n) scan/rebuild gives n-independent expected UPDATE work, plus the fixed downstream cost. This statement does not make the O(n) feature/row/key caches constant-memory. Batch-hit probability and LABEL work must be accounted for separately.',
        'For a fixed request of b records, P(hit)=1-C(n-r,b)/C(n,b) <= br/n. With fixed b,r,m,d,V and a miss cost C0, E[UPDATE] <= C0+(br/n)*(C_F(r,m)+c*n). The fixed v6 dispatcher may rebuild at small n; its positive linear rebuild model eventually chooses incremental misses as n grows. Exchangeability of retained IID ranks gives the fresh-reservoir law, and deterministic F/alignment/downstream preserve it. This argument concerns fixed requests independent of the private ranks; LABEL still costs at least linear time to emit n labels.',
        'Corrected Q/DC use private exponential-race k-means++ coupling with Algorithm 7 categorical probabilities, fixed iteration/node streams, and conservative Q certification. Conditional cold-key audits establish equality on the measured sequences; the guarantee is a distributional released-state claim for fixed deletion requests under this coupling. It excludes private feature/key/metadata state and does not claim retained-record differential privacy or an adaptive-private-state adversary guarantee. Floating-point arithmetic and deterministic library behavior limit machine-level claims to the tested environment.',
        '', '## Ginart provenance and correction ledger', '',
        f'Repository: {provenance["repository"]}; commit `{provenance["commit"]}`; Python, {provenance["license"]}; [unaltered upstream notice](provenance/Ginart_LICENSE.md), copyright 2019 tginart. The clone remains unedited. Main results use v7/ginart_adapters.py. Nine strict expected-failing tests execute the original defects; corrected counterparts pass. [ginart_corrections.md](ginart_corrections.md) links each minimal counterexample, paper algorithm/section, fix and passing test.',
        'Approved paper: arXiv **1907.05012v2**, revised 4 November 2019. [Local PDF](provenance/1907.05012v2.pdf) SHA-256 `0bf30f21084a4a2606867c3fa80aba4ff47db02234506a3559cb0cce448ab11e`. The abstract HTML and PDF fetched-version/URL/hash inventory is in provenance/arxiv_provenance.json. Network was limited to the original clone and the explicitly approved arxiv.org abstract/PDF pages.',
        'Defaults: gamma=0.2, T=10, epsilon=2**round(-log10(n/(m*d**1.5))-3) per view, DC nominal width nearest power of two to n**0.3. The paper does not define undersized leaves: as approved, widths halve until each leaf has at least m records; if impossible use all leaf points, retaining m root centres (repeated point centres only for globally infeasible n<m). Full leaf-size arrays, widths, caps and final parameters are recorded; caps on base fits total '+str(int(width.leaf_caps.sum()))+'. The frozen PUBLIC-PREP features are retained without a new minmax fit.',
        'Conditional forward comparisons on the repository Gaussian toy use recorded initializations/phases and must agree below 1e-12. The appendix labelled **unmodified prototype** reports original toy and Handwritten fit/deletion outcomes, including exceptions. These observations never enter a comparison or G5. Q/DC use ten fixed Lloyd iterations and one initialization; legacy NONPRIVATE uses the frozen v6 converged multi-start procedure. These are measured complete anchor/MVAG pipelines, not replications of the paper timing constants.',
        'The private exponential-race initializer currently generates a vector over the pinned global population and gathers active node IDs at each step. DC leaves incur this global-population randomness-generation overhead as well as their local Lloyd work. G5 compares the corrected Python adapter pipelines as implemented; it does not establish the original DC algorithm\'s asymptotic deletion bound or optimized runtime constants. The correction ledger records this sampler difference, and the transient priorities are excluded from the released state.',
        '', '## Measurement and inference', '',
        'UPDATE wall time includes the own anchor deletion/learning operation, graph rows/statistics, alignment, fusion, eigensolver and spectral k-means. It excludes LABEL, audit cold fits, serialization and checkpoint I/O. LABEL only supplies utility/audits. Singles are independent requests from the same original fit; stream requests are cumulative. Stage B reuses the identical Stage A reference/reservoir single/batch measurements on Handwritten, MNIST and Reuters (same seeds, frozen model, requests and method call); update_timing_sources labels the reuse, and these are never treated as additional independent samples. All 200-request streams and all Ginart/NUS timings are measured in B. NONPRIVATE refits are scheduled in 50-call blocks: each call receives precisely the cumulative deleted-ID set, request count, original matched starts or identical domain-separated fresh seed. They do not depend on the preceding fitted model, allowing all five seeds to share four workers without a long whole-seed tail. Training plus stream amortization uses 200 updates; legacy reference training times are the historical v6 target fit values, explicitly marked train_timing_source. New Ginart/reservoir training times are measured in v7.',
        'Utility is mean ± sample SD across ten paired seeds. Exact two-sided Wilcoxon and Hodges-Lehmann 95% intervals reuse the tested v6.1 functions. Holm correction is across four datasets separately per preprocessing/r/metric; dagger means Holm p<0.05 and can denote a decrease. Pareto figures use seeds 0-4 for all plotted methods; OutdoorScene has no Ginart run, and NUS has r=5m only because it is a Stage B/scaling dataset. Dominance lines use measured plotted points only.',
        'Stage A timing medians and p99 are pooled across the equal-size per-seed samples; SD is over seed means. Stage B reports means of per-seed median/p99 values, explicitly labelled in T7, with all individual-seed values retained in ginart_baselines.csv. Scientific latency samples are untraced; the separate memory-call diagnostic timings are not substituted for them.',
        'G3 uses DI primary: full-n ten-seed MNIST/Reuters comparisons and five-seed NUS comparisons at their matched headline m, plus ten-seed fixed-m DI scaling slopes. G4 pools every executed dataset/prep/r/rate cell equally; TPR ratio is the ratio of pooled mean R-DELETE and own-FRESH TPRs. Calibration flags never select or exclude cells. G5 compares PUBLIC with the two corrected paper defaults on both single and batch means.',
        f'Tracemalloc diagnostic: primary RESERVOIR r=5m, DI-PREP, Handwritten seed 0, 20 interleaved paired requests after warmup. Traced/untraced wall ratio: {memory["instrumentation_ratio"]:.4g}; material threshold 10%; material={memory["material"]}. Instrumentation can materially slow Python bookkeeping. Reported scientific latency uses a separate untraced pass for every method, so the memory probe does not contaminate those latency samples. The paired check verifies identical labels and S0. A failure of the desired low-overhead property is reported explicitly rather than treated as a successful timing test.',
        memory['peak']+'. '+memory['resident']+'. '+memory['released']+'.',
        'Memory bars and T8 use maxima across the profiled train, single, batch and evolved-state calls at seed 0. The per-call CSV distinguishes those states. Resident bytes count backing allocations: a nearest-neighbor index slice can retain the full argsort allocation in a newly fitted graph, whereas pickle reload compacts the slice. Logical row-view bytes and unused backing bytes are reported separately; this implementation effect is not a fundamental algorithmic memory difference. No v6 core code was changed to optimize it.',
        '', '## Health, decisions and artifacts', '',
        f'Reservoir utility health rows: {len(health)}; Ginart utility health rows: {len(ginart_health)} (nonconvergence or fewer occupied clusters than c). They are preserved in health_failures.csv and ginart_health_failures.csv with no exclusions. FRESH calibration flags: {warning_count}/{len(calibration)} uncalibrated cells, all retained in G4. The full test suite runs after every stage; latest count at report generation: {manifest.get("tests_passed","pending")} passed plus {manifest.get("expected_upstream_failures",9)} strict expected upstream failures. Preservation verifies {manifest.get("protected_files",21372)} old file SHA-256 hashes after every stage.',
        '```text\n'+decision.to_string(index=False)+'\n```',
        '', 'Every report table is printed by the paper phase, saved as a CSV and booktabs LaTeX under paper/. Raw per-request/per-seed CSVs remain under results/v7 or its ignored working cache. F1_pareto, F2_reservoir_scaling and F3_memory have standalone PDF+PNG, v6 colors, panel letters and no suptitle. Verification/hashes and visual-review records are written after final checks.',
        '', 'Stage seconds: '+json.dumps(manifest.get('stage_seconds',{}),sort_keys=True)+'.','']
    (OUTPUT/'README.md').write_text('\n\n'.join(lines),encoding='utf-8')


def run_paper(manifest):
    PAPER.mkdir(exist_ok=True);(OUTPUT/'ALL_TABLES.txt').write_text('',encoding='utf-8')
    # The existing paired bootstrap already contains excess-TPR CIs; expose
    # their deterministic point estimate without scoring or fitting again.
    for filename in ('privacy.csv','privacy_seeds.csv'):
        frame=read(filename);frame['excess_tpr_at_1fpr']=frame.tpr_at_1fpr-frame.fresh_tpr_at_1fpr;frame.to_csv(OUTPUT/filename,index=False)
    decisions();all_tables(manifest);figures();readme(manifest)
