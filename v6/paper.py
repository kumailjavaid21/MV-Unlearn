"""Standalone paper tables and figures; never modifies earlier versions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .protocol import OUTPUT,ROOT,MAIN,SPECS,prepare,seeds,preservation

PALETTE=['#0072B2','#E69F00','#009E73','#D55E00','#CC79A7','#56B4E9','#000000','#F0E442']
PAPER=OUTPUT/'paper'

def read(name):
    path=OUTPUT/name
    return pd.read_csv(path,low_memory=False) if path.exists() else pd.DataFrame()

def tex(value):
    if pd.isna(value):return '--'
    if isinstance(value,(float,np.floating)):return f'{value:.4f}'
    text=str(value)
    if text.startswith('$') or text.startswith('\\textbf{'):return text
    for old,new in [('\\',r'\textbackslash{}'),('_',r'\_'),('%',r'\%'),('&',r'\&'),('#',r'\#')]:text=text.replace(old,new)
    return text

def table(name,frame,display=None):
    frame.to_csv(PAPER/f'{name}.csv',index=False);display=frame if display is None else display
    lines=[r'\begin{tabular}{'+'l'*len(display.columns)+'}',r'\toprule',' & '.join(map(tex,display.columns))+r' \\',r'\midrule']
    lines+=[' & '.join(tex(v) for v in row)+r' \\' for row in display.itertuples(index=False,name=None)];lines.extend([r'\bottomrule',r'\end{tabular}'])
    (PAPER/f'{name}.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8');print('\n'+name+'\n'+frame.to_string(index=False),flush=True)

def wide_utility(source,multiple,name,tests=None):
    source=source[source.multiple.eq(multiple)];rows=[];display=[]
    strategies=[('NONPRIVATE','PUBLIC'),('PUBLIC','PUBLIC'),('RANDOM','DI'),('RANDOM','PUBLIC')]
    for dataset,g in source.groupby('dataset',sort=False):
        row={'dataset':dataset};shown={'dataset':dataset};values={}
        for strategy,prep in strategies:
            p=g[g.strategy.eq(strategy)&g.prep.eq(prep)]
            if p.empty:continue
            for metric in ('acc','nmi','ari'):
                label=f'{strategy}+{prep} {metric.upper()}';mean=float(p[metric+'_mean'].iloc[0]);std=float(p[metric+'_std'].iloc[0]);row[label+'_mean']=mean;row[label+'_std']=std;values[label]=(mean,std,metric)
        best={metric:max((a for a,b,c in values.values() if c==metric),default=np.nan) for metric in ('acc','nmi','ari')}
        for label,(mean,std,metric) in values.items():
            mark=''
            if tests is not None and metric=='acc':
                strategy,prep=label.split(' ')[0].split('+');test=tests[tests.dataset.eq(dataset)&tests.multiple.eq(multiple)&tests.strategy.eq(strategy)&tests.prep.eq(prep)]
                if not test.empty and test.holm_p.iloc[0]<.05:mark=r'^{\dagger}'
            value=f'${mean:.3f}\\pm{std:.3f}{mark}$';shown[label]=r'\textbf{\boldmath '+value+'}' if abs(mean-best[metric])<1e-12 else value
        rows.append(row);display.append(shown)
    table(name,pd.DataFrame(rows),pd.DataFrame(display))

def save(fig,name):
    fig.tight_layout();fig.savefig(PAPER/f'{name}.png',dpi=220,bbox_inches='tight');fig.savefig(PAPER/f'{name}.pdf',bbox_inches='tight');plt.close(fig)

def context_display(sota):
    rows=[]
    for dataset,g in sota.groupby('dataset',sort=False):
        row={'dataset':dataset}
        for metric in ('acc','nmi','ari'):
            best=g[metric+'_mean'].max()
            for _,r in g.iterrows():
                label=r['method']+(' (label-tuned)' if r.label_tuned else '')+' '+metric.upper();mean=r[metric+'_mean'];std=r[metric+'_std'];value=f'${mean:.3f}\\pm{std:.3f}$'
                row[label]=r'\textbf{\boldmath '+value+'}' if abs(mean-best)<1e-12 else value
        rows.append(row)
    return pd.DataFrame(rows)

def privacy_display(frame):
    rows=[]
    for _,r in frame.iterrows():
        rows.append({'dataset':r.dataset,'strategy':r.strategy+'+'+r.prep,'capacity':str(int(r.multiple))+'c','rate':r.rate,'method':r.method,
            'excess AUC [95% CI]':f'{r.excess_auc_vs_fresh:.3f} [{r.excess_auc_ci_low:.3f}, {r.excess_auc_ci_high:.3f}]',
            'TPR@1% [95% CI]':f'{r.tpr_at_1fpr:.3f} [{r.tpr_at_1fpr_ci_low:.3f}, {r.tpr_at_1fpr_ci_high:.3f}]'})
    return pd.DataFrame(rows)

def lsc_unlearning_table():
    source=read('pilot_results.csv');source=source[source.study.eq('lsc')&source.attack.eq('selected')].copy()
    source['update_ms']=1000*source.update_seconds;source['label_ms']=1000*source.label_seconds
    keys=['dataset','strategy','prep','rate','method'];metrics=['acc','nmi','ari','update_ms','label_ms','fidelity','noise_floor_ari','fidelity_vs_noise']
    aggregate={metric+'_'+stat:(metric,stat) for metric in metrics for stat in ('mean','std')}
    summary=source.groupby(keys).agg(**aggregate,n_seeds=('seed','nunique'),fidelity_reference=('fidelity_reference','first')).reset_index()
    privacy=read('privacy.csv');privacy=privacy[privacy.study.eq('lsc')]
    columns=['lira_auc','auc_ci_low','auc_ci_high','excess_auc_vs_fresh','excess_auc_ci_low','excess_auc_ci_high','tpr_at_1fpr','tpr_at_1fpr_ci_low','tpr_at_1fpr_ci_high']
    summary=summary.merge(privacy[keys+columns],on=keys,validate='one_to_one');shown=[]
    best=summary.groupby(['dataset','rate']).acc_mean.transform('max')
    for index,r in summary.iterrows():
        value=f'${r.acc_mean:.3f}\\pm{r.acc_std:.3f}$'
        if r.acc_mean==best.loc[index]:value=r'\textbf{\boldmath '+value+'}'
        row={'dataset':r.dataset,'strategy':r.strategy+'+'+r.prep,'rate':r.rate,'method':r.method,'ACC':value,'reference':r.fidelity_reference}
        for metric,label in [('update_ms','UPDATE (ms)'),('label_ms','LABEL (ms)'),('fidelity','reference ARI'),('noise_floor_ari','noise-floor ARI'),('fidelity_vs_noise','ARI vs noise fits')]:
            row[label]=f'${r[metric+"_mean"]:.3f}\\pm{r[metric+"_std"]:.3f}$'
        row['excess AUC [95% CI]']=f'{r.excess_auc_vs_fresh:.3f} [{r.excess_auc_ci_low:.3f}, {r.excess_auc_ci_high:.3f}]';shown.append(row)
    table('T5_lsc_unlearning',summary,pd.DataFrame(shown))


def figures():
    plt.rcParams.update({'axes.prop_cycle':matplotlib.cycler(color=PALETTE),'font.size':9,'pdf.fonttype':42,'ps.fonttype':42})
    privacy=read('privacy.csv');g=privacy[privacy.headline&privacy.multiple.eq(20)&privacy.study.eq('main')].groupby(['strategy','prep','method']).tpr_at_1fpr.mean()
    fig,ax=plt.subplots(figsize=(10,4));ax.bar(range(len(g)),g.values,color=[PALETTE[i%len(PALETTE)] for i in range(len(g))]);ax.set_xticks(range(len(g)),['+'.join(k[:2])+'\n'+k[2] for k in g.index],rotation=60,ha='right',fontsize=7);ax.set_ylabel('Selected TPR at 1% FPR (fraction)');save(fig,'F1_audit_teaser')
    capacity=read('capacity_law_cells.csv');fig,ax=plt.subplots(figsize=(6,4));markers=['o','s','^','v','D','P','X','*','h']
    for j,(name,g) in enumerate(capacity.groupby('dataset')):ax.scatter(g.samples_per_anchor,g.excess_auc_vs_fresh,marker=markers[j%len(markers)],color=PALETTE[j%len(PALETTE)],edgecolor='black',linewidth=.3,label=name)
    correlation=read('capacity_law_correlation.csv').iloc[0]
    ax.set(xscale='log',xlabel='TRAIN samples per anchor (records / anchor)',ylabel='NO-UNLEARN excess AUC (fraction)',title=f"Spearman ρ={correlation.spearman_rho:.3f}, p={correlation.p_value:.3g}, n={int(correlation.n_cells)} cells");ax.axhline(0,color='gray',lw=.7);ax.legend(fontsize=7);save(fig,'F2_capacity_law')
    scaling=read('scaling_summary.csv');fig,axes=plt.subplots(2,2,figsize=(10,7))
    previous=read('v5_scaling_summary.csv')
    for ax,(name,g) in zip(axes.flat,scaling[scaling.request_type.eq('single')&scaling.timing_mode.eq('UPDATE')].groupby('dataset')):
        for (strategy,method),part in g.groupby(['strategy','method']):
            if method in ('OWN-FRESH','OWN-REBUILD'):continue
            column='mean_ms' if strategy=='RANDOM' else 'median_ms';ax.loglog(part.n_train,part[column],'o-',label=f'{strategy} {method}')
        if not previous.empty:
            old=previous[previous.dataset.eq(name)&previous.request_type.eq('single')&previous.timing_mode.eq('UPDATE')&previous.strategy.eq('RANDOM')]
            ax.loglog(old.n_train,old.mean_ms,':',color='gray',label='v5 RANDOM (growing cap)')
        ax.set(title=name,xlabel='TRAIN size (records)',ylabel='UPDATE latency (ms)');ax.grid(alpha=.2)
    handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.04),ncol=3,fontsize=8)
    save(fig,'F3_scaling')
    streams=read('stream_v6.csv');fig,axes=plt.subplots(2,2,figsize=(10,6))
    for column,(name,g) in enumerate(streams.groupby('dataset')):
        for method,part in g.groupby('method'):
            requests=np.sort(part.request.unique());stride=int(np.gcd.reduce(np.diff(requests))) if len(requests)>1 else 1
            label=method+(f' (every {stride}th request)' if stride>1 else '')
            mean=part.groupby('request').update_seconds.mean();axes[0,column].plot(mean.index,1000*mean.values,label=label)
            cumulative=part.sort_values('request').groupby('seed').apply(lambda p:p.set_index('request').update_seconds.cumsum(),include_groups=False)
            if isinstance(cumulative,pd.DataFrame):curve=cumulative.mean(0)
            else:curve=cumulative.groupby(level='request').mean()
            axes[1,column].plot(curve.index,curve.values,label=label)
        axes[0,column].set(title=name,ylabel='UPDATE latency (ms)',xlabel='Deletion request (count)');axes[0,column].set_yscale('log');axes[0,column].legend(fontsize=7)
        axes[1,column].set(ylabel='Cumulative measured UPDATE time (s)',xlabel='Deletion request (count)');axes[1,column].legend(fontsize=7)
    save(fig,'F4_streams')
    sensitivity=read('sensitivity.csv');fig,axes=plt.subplots(1,3,figsize=(12,3.5));series=sorted(set(zip(sensitivity.dataset,sensitivity.strategy)));colours={key:PALETTE[j%len(PALETTE)] for j,key in enumerate(series)}
    for ax,factor,fixed in zip(axes,['multiple','k','dim'],[{'k':5,'dim':50},{'multiple':20,'dim':50},{'multiple':20,'k':5}]):
        g=sensitivity
        for key,value in fixed.items():g=g[g[key].eq(value)]
        if factor=='dim':g=g[g.prep.eq('DI')]
        for (dataset,strategy),part in g.groupby(['dataset','strategy']):
            means=part.groupby(factor).acc.mean();std=part.groupby(factor).acc.std();ax.errorbar(means.index,means.values,yerr=std.values,fmt='o-' if strategy=='RANDOM' else 's--',color=colours[(dataset,strategy)],label=f'{dataset} {strategy}',capsize=2,lw=1)
        ax.set(xlabel={'multiple':'Requested anchors per class (count)','k':'Nearest anchors k (count)','dim':'DI projection cap (features)'}[factor],ylabel='ACC (fraction)')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.07),ncol=4,fontsize=8)
    save(fig,'F5_sensitivity')
    # User-approved source correction: v2/locality.csv does not exist. The
    # actual v3 artifact measures per-view locality, so V=1 in this comparison.
    locality=pd.read_csv(ROOT/'results/v3/locality.csv');locality.to_csv(OUTPUT/'locality_source_v3.csv',index=False);fig,ax=plt.subplots(figsize=(6,4))
    for j,(dataset,g) in enumerate(locality.groupby('dataset')):ax.scatter(g.fraction_anchors_moved,g.observed_unchanged,label=dataset,color=PALETTE[j%len(PALETTE)],marker=markers[j%len(markers)],edgecolor='black',linewidth=.25,s=14,alpha=.55)
    f=np.linspace(0,1,201);ax.plot(f,(1-f)**6,'--',color='black',label=r'Per-view prediction $(1-f_v)^6$')
    ax.set(xlabel='Moved anchor fraction in a view (fraction)',ylabel='Unaffected rows in that view (fraction)',title='Locality measurements from v3 (k=5, per view)');ax.legend(fontsize=7);save(fig,'F6_locality')
    for source,target in [('F3_scaling','scaling_v6'),('F4_streams','stream_v6')]:
        (OUTPUT/f'{target}.png').write_bytes((PAPER/f'{source}.png').read_bytes())

def decisions():
    calibration=read('calibration.csv');head=calibration[calibration.headline&calibration.study.eq('main')];exact=read('exactness.csv');distribution=read('distributional_test.csv');utility=read('utility_summary.csv');tests=read('wilcoxon.csv');privacy=read('pilot_results.csv');validation=read('lsc_validation.csv');scale=read('scaling_summary.csv')
    rows=[]
    def add(key,passed,observed,threshold):rows.append(dict(criterion=key,passed=bool(passed),observed=observed,threshold=threshold))
    add('F1',head.passed.mean()>=.95,f'{int(head.passed.sum())}/{len(head)} ({head.passed.mean():.3%})','>=95% headline own-FRESH cells: AUC mean [.45,.55], record-bootstrap CI contains .5')
    add('F2',exact.passed.all() and distribution.passed.all(),f'{int(exact.passed.sum())}/{len(exact)} audits; minimum distribution p={distribution.p_value.min():.6g}','All deterministic audits; both p>.01')
    efficient=True;parts=[]
    for name in ('NUS-WIDE-OBJ','Reuters'):
        for strategy,limit in [('PUBLIC',100),('RANDOM',20)]:
            part=scale[scale.dataset.eq(name)&scale.strategy.eq(strategy)&scale.request_type.eq('single')&scale.timing_mode.eq('UPDATE')&scale.n_train.eq(scale.n_full)]
            part=part[part.method.isin(['ROW-DELETE','R-DELETE'])];ratio=float(part[('mean' if strategy=='RANDOM' else 'median')+'_ratio_vs_matched'].iloc[0]);efficient=efficient and ratio>=limit;parts.append(f'{name} {strategy} single {ratio:.2f}x')
    for name in ('NUS-WIDE-OBJ','Reuters','MNIST-10k','ALOI'):
        for strategy in ('PUBLIC','RANDOM'):
            part=scale[scale.dataset.eq(name)&scale.strategy.eq(strategy)&scale.request_type.eq('batch_5pct')&scale.timing_mode.eq('UPDATE')&scale.n_train.eq(scale.n_full)&scale.method.isin(['ROW-DELETE','R-DELETE'])]
            column='mean' if strategy=='RANDOM' else 'median';matched=float(part[column+'_ratio_vs_matched'].iloc[0]);own=1/float(part[column+'_ratio_vs_own'].iloc[0]);efficient=efficient and own<=1.05 and matched>=3;parts.append(f'{name} {strategy} batch /own={own:.3f}, matched={matched:.2f}x')
    add('F3',efficient,'; '.join(parts),'Single PUBLIC>=100x / RANDOM mean>=20x MATCHED on two headline datasets; 5% batch<=1.05 own rebuild and >=3x MATCHED on four datasets')
    u=tests[tests.multiple.eq(20)&tests.strategy.eq('RANDOM')];loss=float(u.acc_loss.mean());significant=int(u.significant_loss.sum());add('F4',loss<=.03 and significant<=2,f'Macro ACC loss {loss:.6f}; significant losses >.05 on {significant}/8','Macro loss<=.03 and significant loss >.05 on <=2 datasets (paired Wilcoxon, Holm)')
    validation_summary=read('lsc_validation_summary.csv')
    if not validation_summary.empty:validation=validation_summary
    matched=validation.groupby('dataset').within_two_points.all() if not validation.empty else pd.Series(dtype=bool);lsc=exact[exact.pipeline.eq('LSC')] if 'pipeline' in exact else pd.DataFrame();outside=validation[~validation.within_two_points]
    exceptions='; outside tolerance: '+', '.join(f'{r.dataset} alpha={r.alpha:g} gap={r.acc_difference:+.6f}' for r in outside.itertuples()) if not outside.empty else ''
    add('F5',matched.sum()>=4 and not lsc.empty and lsc.passed.all(),f'{int(matched.sum())}/5 datasets match every alpha mean within .02; {len(lsc)} LSC audits'+exceptions,'Matched-anchor/alpha implementation agreement on >=4/5 datasets and all LSC audits; means over complete protocol seed grid')
    p=privacy[privacy.study.eq('main')&privacy.headline&privacy.attack.eq('selected')];np_cells=p[p.strategy.eq('NONPRIVATE')&p.method.eq('NO-UNLEARN')];means=np_cells.groupby('multiple').excess_auc_vs_fresh.mean();private=means.loc[20]>means.loc[5];description=[f'NONPRIVATE NO excess: 5c={means.loc[5]:.6f}, 20c={means.loc[20]:.6f}']
    for multiple in (5,20):
        for strategy,method in [('PUBLIC','ROW-DELETE'),('RANDOM','R-DELETE')]:
            g=p[p.multiple.eq(multiple)&p.strategy.eq(strategy)&p.method.eq(method)];f=p[p.multiple.eq(multiple)&p.strategy.eq(strategy)&p.method.eq('FRESH-RETRAIN')];excess=float(g.excess_auc_vs_fresh.mean());ratio=float(g.tpr_at_1fpr.mean()/max(f.tpr_at_1fpr.mean(),1e-15));private=private and excess<=.02 and ratio<=1.5;description.append(f'{strategy} {multiple}c excess={excess:.6f}, TPR ratio={ratio:.4f}')
    add('F6',private,'; '.join(description),'NONPRIVATE excess20c>5c; PUBLIC/RANDOM excess<=.02 and TPR ratio<=1.5 at both capacities')
    frame=pd.DataFrame(rows);frame.to_csv(OUTPUT/'decision.csv',index=False);return frame

def run_paper(manifest):
    from .statistics_reporting import collect
    collect();PAPER.mkdir(exist_ok=True);rows=[];checksums={r['dataset']:r for r in json.loads((ROOT/'results/v5/dataset_checksums.json').read_text())}
    preprocessing=[]
    for path in sorted((OUTPUT/'jobs').glob('*/context.pkl')):
        dataset,prep,dim,seed=path.parent.name.rsplit('_',3);ctx=prepare(dataset,int(seed),prep,int(dim))
        radii=[float(np.percentile(np.linalg.norm(x,axis=1),90)) for x in ctx['public']] if prep=='PUBLIC' else [1.]*len(ctx['public'])
        preprocessing.append(dict(dataset=dataset,seed=int(seed),prep=prep,dim=int(dim),actual_dims=json.dumps(ctx['actual_dims']),projection_seeds=json.dumps(ctx['projection_seeds']),clip_radii=json.dumps(radii),n_public=len(ctx['public'][0]),n_train=len(ctx['train'][0]),n_never=len(ctx['never'][0]),preprocessing_seconds=ctx['preprocessing_seconds']))
    pd.DataFrame(preprocessing).to_csv(OUTPUT/'preprocessing.csv',index=False)
    for name in MAIN:
        ctx=prepare(name,0);rows.append(dict(dataset=name,n_samples=SPECS[name][0],n_views=SPECS[name][1],n_classes=SPECS[name][2],n_public=len(ctx['public'][0]),n_train=len(ctx['train'][0]),n_never=len(ctx['never'][0]),n_seeds=len(seeds(name)),raw_dims=';'.join(map(str,checksums[name]['dims'])),public_dims=';'.join(map(str,ctx['actual_dims'])),sha256=checksums[name]['sha256']))
    table('T1_datasets',pd.DataFrame(rows),pd.DataFrame(rows).drop(columns=['sha256','public_dims']));utility=read('utility_summary.csv');tests=read('wilcoxon.csv');wide_utility(utility,20,'T2_utility_20c',tests);wide_utility(utility,5,'T2b_utility_5c',tests)
    scale=read('scaling_summary.csv');eff=scale[scale.n_train.eq(scale.n_full)&scale.timing_mode.eq('UPDATE')&scale.request_type.isin(['single','batch_5pct'])].copy()
    raw=read('scaling_v6.csv');paths=raw[raw.n_train.eq(raw.n_full)&raw.request_type.eq('batch_5pct')].groupby(['dataset','strategy','method']).dispatcher_path.agg(lambda x:'; '.join(f'{k}:{v}' for k,v in x.value_counts().items())).reset_index();eff=eff.merge(paths,on=['dataset','strategy','method'],how='left')
    shown=[]
    for _,r in eff.iterrows():
        aggregate='mean' if r.strategy=='RANDOM' else 'median';comparable=eff[eff.dataset.eq(r.dataset)&eff.request_type.eq(r.request_type)];latencies={}
        for statistic in ('mean','median'):
            value=r[statistic+'_ms'];std=r['seed_'+statistic+'_std_ms'];formatted=f'${value:.3f}\\pm{std:.3f}$'
            latencies[statistic]=r'\textbf{\boldmath '+formatted+'}' if value==comparable[statistic+'_ms'].min() else formatted
        shown.append({'dataset':r.dataset,'strategy':r.strategy,'method':r.method,'request':r.request_type,'m':r.n_anchors,'mean UPDATE (ms)':latencies['mean'],'median UPDATE (ms)':latencies['median'],'ratio aggregation':aggregate,'vs MATCHED':r[aggregate+'_ratio_vs_matched'],'vs FRESH':r[aggregate+'_ratio_vs_fresh'],'vs own rebuild':r[aggregate+'_ratio_vs_own'],'batch path counts':r.dispatcher_path})
    table('T3_efficiency',eff,pd.DataFrame(shown))
    privacy=read('privacy.csv');table('T4_privacy',privacy[privacy.headline&privacy.study.eq('main')],privacy_display(privacy[privacy.headline&privacy.study.eq('main')]));table('T4_adversarial',privacy[privacy.setting.eq('adversarial')],privacy_display(privacy[privacy.setting.eq('adversarial')]));lsc=read('base_health.csv');lsc=lsc[lsc.study.eq('lsc')].groupby(['dataset','strategy','prep']).agg(acc_mean=('acc','mean'),acc_std=('acc','std'),nmi_mean=('nmi','mean'),nmi_std=('nmi','std'),ari_mean=('ari','mean'),ari_std=('ari','std'),alpha_values=('alpha',lambda x:';'.join(map(str,sorted(x.unique()))))).reset_index();table('T5_lsc_generality',lsc,context_display(lsc.assign(method=lsc.strategy+'+'+lsc.prep,label_tuned=False)));table('T5_lsc_validation_all_alpha',read('lsc_validation.csv'));table('T5_lsc_validation_all_seeds',read('lsc_validation_summary.csv'))
    lsc_unlearning_table();oracle=read('lsc_oracle.csv');table('T5_lsc_label_tuned_oracle',oracle)
    context=read('sota_context.csv');sota=context.groupby(['dataset','method']).agg(acc_mean=('acc','mean'),acc_std=('acc','std'),nmi_mean=('nmi','mean'),nmi_std=('nmi','std'),ari_mean=('ari','mean'),ari_std=('ari','std'),n_seeds=('seed','nunique')).reset_index() if not context.empty else pd.DataFrame(columns=['dataset','method','status'])
    sota['label_tuned']=True;own=utility[utility.multiple.eq(20)].copy();own['method']=own.strategy+'+'+own.prep;own['label_tuned']=False
    sota=pd.concat([sota,own[[c for c in own if c in sota.columns]]],ignore_index=True);table('T6_sota_context',sota,context_display(sota))
    cal=read('calibration.csv');cal=cal.groupby(['study','setting','rate','multiple','headline']).agg(n_cells=('passed','size'),passed=('passed','sum')).reset_index();cal['pass_fraction']=cal.passed/cal.n_cells;table('T7_calibration',cal)
    figures();decision=decisions();table('decisions',decision);protected=preservation();provenance=json.loads((OUTPUT/'lmvsc_provenance.json').read_text())
    hardware=json.loads((OUTPUT/'hardware.json').read_text(encoding='utf-8')) if (OUTPUT/'hardware.json').exists() else {}
    cpu_names='; '.join(r['Name'].strip() for r in hardware.get('cpu',[]))
    methods=f'''# Experimental methods, final run v6

The v1-v5 sources and results are preserved: {protected} files match SHA-256 hashes in ../preservation.json. CPU only, four workers, one BLAS/OpenMP/Numba thread per worker; no packages installed by the runner. Network was used only to clone official LMVSC. MATLAB toolboxes were installed by the user before validation.

Hardware: {cpu_names}; {hardware.get('visible_ram_gib','unrecorded')} GiB visible RAM; OS {hardware.get('os',{})}. Numerical backend metadata: {hardware.get('numerical_libraries',[])}. See ../hardware.json; its library inspection uses a separate process with the same entrypoint thread limits and does not claim live worker instrumentation.

Datasets: eight pinned v5 files; NUS-WIDE-OBJ is 30,000 records (v4's 26,315 specification was incorrect). Reuters sparse features use the user-approved signed log1p extension. PUBLIC/TRAIN/NEVER are the unchanged label-free 20/60/20 splits. PUBLIC preprocessing, clipping, DI signed-log/L2/projection/L2 and projection seeds match v5. Small datasets use seeds 0-9 and 16 shadows; four large datasets use 0-4 and eight shadows. Anchor KMeans uses 10/3 starts respectively. MVAG spectral KMeans uses three starts and the fixed comparison seed for every method, FRESH included. Baseline m=20c, secondary 5c; all use min(requested,1000,floor(TRAIN/5)); PUBLIC is additionally capped at floor(PUBLIC/2). Caps and actual m are recorded per fit. Sensitivity is one factor at a time around 20c/k=5/dim=50; sample anchors are held identical across k and dimension comparisons.

RANDOM selection/replacement uses only the existing private master cache, through domain-separated streams. Public master SHA-256: {manifest['master_seed_sha256']}. No private seeds or anchor indices are released. Split/request/comparison/projection/KMeans seeds are public; attack code imports no private cache service. Sample anchors disclose retained-record feature vectors and do not protect retained-record privacy. Distributional exactness concerns fixed deletion requests; model-dependent adversarial requests are reported separately. The deletion guarantee concerns the current model, not information already revealed by historical releases.

MVAG uses the frozen v5 adaptive-neighbour graph, exact rounded integer row products (scale 1e13), Gram fusion and downstream eigensolve. Compiled subtraction uses two int64 limbs, single-thread Numba and fastmath=False, with a NumPy fallback. Joint batches remove all requested rows before drawing replacement non-anchors uniformly without replacement, assigning slot order and recomputing the affected union once. Streams process one request at a time. The dispatcher uses only timing-calibrated constants from Handwritten/MNIST-10k seed 0 and freezes them before main runs (dispatcher.json). Incremental and coupled-rebuild paths have identical anchors, labels and S0. UPDATE excludes LABEL, preprocessing, attacks and audits; rebuild UPDATE includes anchors, row statistics and downstream work. LABEL is timed separately. Numba kernels are warmed outside the single-request and LSC worker method timers. Model caches omit restorable training/code arrays, store one triangle of cross-view references, and use lossless gzip; restoring a cache never changes fitting measurements or randomness. The fitted target capacity m is held fixed after deletion and in the matching shadows. Scaling m=min(20c,400), fixed over n; independent 50 singles plus 1/5/10% batches per n/seed. Own-rebuild reference uses post-replacement RANDOM anchors. V5 growing-cap measurements are copied for context without rerunning.

Pre-registered v6 control/calibration change: random deletions use all NEVER controls; adversarial settings retain v5 ambiguity controls. LOSO selection uses shadows only and the unchanged online fixed-variance LiRA; every privacy decision uses SELECTED. Calibration requires own-FRESH AUC mean in [.45,.55] and its 95% record-bootstrap interval containing .5. We draw 2,000 bootstrap samples within each seed and membership group, then average seed metrics; method-minus-FRESH resamples the same records. Cells are dataset/pipeline/strategy/prep/capacity/setting/rate, averaging seeds. Random 1% is diagnostic and excluded from headline means; random 5/10% is headline and adversarial 5% is separate. T2 utility measures the original TRAIN clustering, matching the v5 utility estimand; retained-data utility after each deletion remains in pilot_results.csv. Utility is seed mean and sample standard deviation; paired two-sided Wilcoxon tests use seed pairs and Holm correction over eight datasets for each comparison/capacity. A significant loss requires Holm p<.05 and ACC loss>.05. Pooled privacy uses all headline cells, with no calibration-dependent deletion of results.

Shadow models use the TRAIN-plus-NEVER pool, excluding PUBLIC. Each independently shuffled pair of shadows uses complementary 50% halves (floor/ceiling for an odd pool), so each point has exactly half the shadows IN and half OUT. Targets remain fit only on TRAIN. Frozen preprocessing and target capacity m are reused; other fitting settings follow the target strategy. LiRA uses per-point IN/OUT feature means and separate globally pooled IN/OUT variances for each feature, floored at 1e-6, with diagonal Gaussian log-likelihood ratios. Features constant across shadows within 1e-12 receive identical conditional means. The anchor-only attack uses mean log nearest-anchor distance for MVAG and mean log reconstruction residual for LSC. Full MVAG features additionally include mean log sixth-anchor distance, log maximum fused graph weight, and the nearest-versus-second-nearest spectral-centre distance margin; full LSC features add log code norm and its centre-distance margin. Log arguments are floored at 1e-12. Leave-one-shadow-out mean AUC chooses full only when it strictly beats anchor-only; ties choose anchor-only. AUC and maximum attainable TPR at FPR<=1% and <=5% are retained in pilot_results.csv, with no ROC interpolation.

For each deletion case, five independent retained-data fits define the noise floor. All active fitting seeds and the spectral seed change in these five fits, while frozen PUBLIC preprocessing and PUBLIC anchors stay frozen. The floor is the mean pairwise adjusted Rand index among the five labelings; each method's fidelity_vs_noise is its mean adjusted Rand index against those same five fits. These diagnostics are separate from deterministic coupled-rebuild exactness.

LSC correction: v4/v5 unconstrained ridge coding and unwhitened embedding are superseded. Official lmv.m solves simplex-constrained quadratic programs, stacks view codes divided by sqrt(V), extracts left singular vectors U (including inverse singular-value scaling), performs no row normalisation, and clusters U with litekmeans MaxIter=100, Replicates=10, twister seed 5489. Our coding solves that same simplex objective, uses exact integer Gram sums and whitened left singular vectors, with ten random sample-start KMeans runs, max_iter=100. MATLAB/Python RNG implementations can differ; validation reports both. Its restart ranking minimises the sum of Euclidean distances, matching litekmeans (rather than scikit-learn squared inertia); eigenvalues below 1e-10 of the maximum are discarded as in mySVD. MATLAB and NumPy sample-index RNG implementations can differ. Main MVAG still uses the frozen three-start protocol. Initial implementation validation uses seed 0 on the five named datasets, all seven alpha values, exactly exported official anchors and PUBLIC-PREP TRAIN features, before main runs. During context runs this comparison extends to every prescribed seed by reusing official exported anchors; final F5 compares per-dataset/alpha mean ACC over the complete seed grid (validation_extension.json). runlmv lists anchor grid [c,50,100] rather than a single default; we use its first listed count c. Official context repeats the seven-alpha run on every dataset/protocol seed; alpha with best TRAIN ACC is label-tuned and disclosed. Our main LSC uses 20c; alpha is label-free, maximising the relative c/c+1 eigengap on PUBLIC codes using that fit's anchors. The separate lsc_oracle_grid.csv evaluates all seven alpha values on TRAIN with each target anchor set, and lsc_oracle.csv marks the label-tuned best; it never changes label-free main choices. Alpha is selected anew when fitting anchors changes, including independent FRESH/shadows and RANDOM anchor-hit rebuilds; fixed-anchor deletes keep alpha. Cold audits hold the resulting anchors and alpha fixed. LSC UPDATE includes coding/re-embedding/clustering retained samples; its label accessor only returns completed labels, and this pipeline is separate from the MVAG n-independent claim.

Official LMVSC commit: {provenance['commit']}; upstream license: {provenance['license']}. Upstream source is unmodified. RCAGL retains its internal TRAIN mapstd step and uses the existing official wrapper's anchor grid c/2c/3c and lambda 1/100/1000/1e6, best TRAIN ACC, disclosed as label-tuned. RCAGL per dataset/seed is capped at two hours; statuses/timeouts are recorded. Quality uses Hungarian-matched ACC and scikit-learn arithmetic NMI/adjusted Rand on the same labels for every implementation. MVAG adaptive k=5 rows use the sixth distance and a uniform fallback when its denominator is <=1e-24; fusion tolerance is 1e-11, smoothing is max(trace(Gram),1)*1e-10, and the fusion limit is 10,000 iterations. Anchor KMeans uses k-means++ starts, tol=0 and max_iter=1000; MVAG spectral KMeans uses three starts and max_iter=1000. PUBLIC numeric preprocessing is StandardScaler followed, when width>50, by randomized PCA (50 components, iterated_power=7); Reuters uses default L2 TF-IDF and randomized SVD (50 components, n_iter=7). Reduction dimensions are additionally bounded by PUBLIC rows/features as in v4. TRAIN/NEVER norms are clipped to each view's PUBLIC 90th-percentile radius; PUBLIC anchor/alignment features remain the original un-clipped PUBLIC transforms, as in v5. Actual dimensions, public projection seeds and radii are in preprocessing.csv. Simplex coding uses at most 30 block principal-set steps, a cached equality-constrained inverse for large supports (alpha>=.01), and the original feasible vertex solver as a fallback (20m iterations). Face solutions check sum error<=1e-10 and stationarity<=1e-9; inactive KKT tolerance is 1e-9. Near-boundary faces (weight<=1e-9/alpha or inactive gradient magnitude<1e-8) use the vertex fallback. Real-data code comparisons in qp_backend_validation.csv differ by at most 6e-13. The earlier vertex-only LSC attempt is preserved in lsc_vertex_attempt. The corrected hybrid solver is used thereafter; subsequent output-identical optimizations retain completed measured timings, as documented below. Unused code/model arrays are released outside method timers; cold audits retain exactly the independently rebuilt G and labels needed for comparison. LSC canonical Gram accumulation skips exact zero products when code density<=.5; both branches use identical rounded products and int64 limbs, verified against the v5 kernel. Dense code products use tiled int64 sums when n*max(abs(z))^2*1e13<2^62, then split into the identical hi/lo limbs; otherwise the original two-limb accumulator is used. The safe tiled path was added after the overnight interruption (lsc_dense_backend_validation.csv); completed LSC cases retain their original measured timings, and no headline efficiency criterion uses LSC timings. Statistical and implementation validation results remain descriptive if a pre-registered criterion fails.

On the final checkpoint restart, QP KKT gradient sums skip exact zero code entries in the same index order; all 35 NUS-WIDE-OBJ view/alpha comparisons are bit-identical (sparse_kkt_backend_validation.csv). Completed timings remain as measured. Attack scoring reuses the already computed FRESH scores and LSC membership encoding; this work is outside fit/deletion timers. Shadow models are released before the next fit, with per-shadow checkpoints. Scaling additionally checkpoints each completed TRAIN size.

At m>=400 and alpha in {{.001,.01,.1}}, a row with at most 2m/3 positive entries in the equality-constrained initialization first tries the existing feasible vertex solver, capped at support size 96. It uses the unchanged block solver when the initial support is larger or the trial reaches that cap. The objective and KKT tolerance stay fixed. This avoids large block solves for sparse optima while bounding the cost on dense faces. Across six cached NUS-WIDE-OBJ anchor sets (all three strategies, seeds 0/1), five views and three alpha values each, 500 publicly sampled TRAIN records plus 128 PUBLIC records per view, all 56,520 coefficient vectors are bit-identical to the block path (capped_vertex_dispatch_validation.csv). Earlier direct-vertex diagnostics remain in sparse_vertex_dispatch_validation.csv. Existing completed cells retain their original measured timings. Bootstrap calculations share the same record multiplicities across all methods and evaluate the FRESH reference once; a regression test requires bit-identical results to separate paired bootstraps, including ties and a partial final resampling block.

For alpha>=1, m>=400 and feature width<m/4, rows whose equality-constrained initialization has at most 2m/3 positive entries may use six provisional Woodbury face iterations. These solve the small feature-space system to identify a working support; the original block solver then recomputes and certifies the returned coefficients on that support, retaining its original boundary/vertex fallback. No provisional coefficient is returned. All 75,360 real-data vectors across alpha 1/10/100/1000, six anchor sets and five views are bit-identical to the previous production solver (low_rank_start_validation.csv); aggregate QP time improves 2.31x in that check. A regression test also requires identical results when records are coded separately. The rejected BLAS-gradient-certificate prototype (only 2% aggregate gain) and the direct-Gram eigen probe are retained for audit; neither is activated. The PUBLIC eigengap selector remains unchanged.

Runtime accounting limitation: {manifest.get('wall_seconds_note','All stage durations are measured directly.')} Completed case timings use their measured perf_counter intervals; recovered interruption time is used only in the execution budget ledger.

Main LSC uses ten clustering starts with the same fixed public comparison seed within a dataset/seed pair, FRESH included. Matched-anchor implementation validation uses clustering seed 5489 in both implementations (recorded explicitly in the full-seed validation tables); MATLAB and NumPy random-number implementations may still select different starting samples.

Runtime seconds by stage: {manifest['stage_seconds']}. Forecast: {manifest.get('forecast_seconds','pending')} seconds. Reductions: {manifest.get('reductions',[])}. Streams audit every 100 deletions and finally compare deleted records with matched NEVER controls; any subsampled matched timing reports measured cumulative time without inventing unmeasured latencies. Capacity analysis combines v3/v4 cells with v6 5c/20c NONPRIVATE cells, recording each attack/protocol and pooling duplicate v3 main/sweep dataset/m once. Boldface marks best comparable utility within a dataset; dagger marks Holm significance versus NONPRIVATE. User-approved F6 source correction: results/v2/locality.csv is absent. The figure reads unchanged results/v3/locality.csv and compares per-view observations with (1-f_v)^6, explicitly V=1; no joint-view measurement is invented. The all-view independence prediction would be the product over views.
'''
    (PAPER/'methods.md').write_text(methods,encoding='utf-8')
    verdicts='\n'.join(f'- **{r.criterion}: {"PASS" if r.passed else "FAIL"}** — {r.observed}' for r in decision.itertuples())
    readme=f'''# Final paper run v6

See [experimental methods](paper/methods.md), [decision CSV](decision.csv), paper CSV/booktabs tables, and standalone PDF/PNG figures in [paper/](paper/).

Final completeness checks and hashes are recorded in [output verification](output_verification.json), [source hashes](source_sha256.json), and [artifact hashes](artifact_sha256.json).

Pre-registered calibration change: random deletions use **all NEVER controls**; adversarial deletions retain the v5 matched controls. A cell passes only when its own-FRESH selected-attack AUC mean is in [0.45, 0.55] and its 95% record-bootstrap CI contains 0.5 (2,000 resamples, stratified by seed). Random 1% cells are diagnostic; headline results use random 5% and 10%.

{verdicts}

Budget reductions: {manifest.get('reductions',[])}. Earlier-version files remain preserved. The v4/v5 LSC results are superseded by the corrected v6 implementation; agreement with official LMVSC is reported under F5. Figure F6 uses the user-approved v3 per-view locality measurements and their corresponding per-view prediction.

{'The approximately 16-hour runtime target was exceeded; all three prescribed budget reductions were applied.' if manifest['wall_seconds']>57600 else 'The recorded runtime is reported below.'} Context status and any timeouts or budget skips are recorded in context_status.csv; skipped RCAGL baselines are not assigned utility scores.

The private master is never reported; its SHA-256 is `{manifest['master_seed_sha256']}`.
'''
    (OUTPUT/'README.md').write_text(readme,encoding='utf-8')
