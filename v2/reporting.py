from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

GROUPS=['dataset','model','setting','rate','drop_view','method','budget']
METRICS=['acc','nmi','ari','fidelity_ari','membership_error','centre_shift','fidelity_ari_matched',
         'membership_error_matched','centre_shift_matched','noise_floor_ari','seconds','speedup','speedup_matched',
         'mia_auc','lira_auc','tpr_at_1fpr','tpr_at_5fpr','n_rechecked','iterations','final_objective','converged',
         'effective_clusters','max_membership','n_graph_rows','n_view_graph_rows','n_recheck_evaluations']

def label(row):
    if row['method']=='STAT-DOWNDATE': return f"STAT T={int(row['budget'])}"
    if row['method']=='ANCHOR-DOWNDATE': return f"ANCHOR L={int(row['budget'])}"
    return row['method']

def aggregate(output):
    output=Path(output)
    paths=sorted((output/'jobs').glob('*/pilot_rows.csv'))
    frame=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True) if paths else pd.DataFrame()
    if len(frame): frame.to_csv(output/'pilot_results.csv',index=False)
    diagnostics=[]
    for pattern in ('*/base_fit_diagnostics.csv','*/fit_diagnostics.csv'):
        for p in (output/'jobs').glob(pattern):
            part=pd.read_csv(p)
            if 'dataset' not in part:
                directory=p.parent.name; dataset,seed=directory.rsplit('_',1)
                part['dataset']=dataset; part['target_seed']=int(seed)
            diagnostics.append(part)
    if diagnostics:
        pd.concat(diagnostics,ignore_index=True).to_csv(output/'fit_diagnostics.csv',index=False)
    return frame

def summaries(frame,output):
    group=frame.groupby(GROUPS,dropna=False)
    result=group[METRICS].agg(['mean','std'])
    result.columns=['_'.join(c) for c in result.columns]; result['seeds']=group.size()
    result.reset_index().to_csv(output/'summary.csv',index=False)
    headline=frame[(frame.setting=='sample_random') & frame.rate.isin([.05,.1])]
    columns=['fidelity_ari_matched','noise_floor_ari','speedup','speedup_matched','mia_auc','lira_auc','tpr_at_1fpr','tpr_at_5fpr']
    compact=headline.groupby(['model','method','budget'])[columns].mean().reset_index()
    compact.to_csv(output/'headline_summary.csv',index=False)
    adversarial=frame[(frame.setting=='sample_adversarial') & frame.rate.isin([.05,.1])]
    adversarial.groupby(['model','method','budget'])[columns].mean().reset_index().to_csv(output/'adversarial_summary.csv',index=False)
    return compact

def plots(frame,output):
    for selection in ('sample_random','sample_adversarial'):
        subset=frame[(frame.setting==selection)&frame.rate.isin([.05,.1])].copy()
        subset['display']=subset.apply(label,axis=1)
        fig,axes=plt.subplots(1,2,figsize=(13,5),constrained_layout=True)
        for ax,model in zip(axes,['MVFCM','MVAG']):
            part=subset[subset.model==model]
            for display,g in part.groupby('display'):
                ax.scatter(g.speedup_matched.median(),g.fidelity_ari_matched.mean(),label=display,s=45)
            ax.axhline(part.noise_floor_ari.mean(),ls='--',color='grey',label='Fresh noise floor')
            ax.set(xscale='log',xlabel='Median speed-up vs matched retrain',ylabel='Mean ARI to matched retrain',title=model,ylim=(-.05,1.05))
            ax.legend(fontsize=7)
        fig.suptitle(f'{selection}: 5% and 10% deletion; datasets and seeds pooled')
        fig.savefig(output/f'speed_fidelity_{selection}.png',dpi=160); plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(13,5),constrained_layout=True)
        for ax,model in zip(axes,['MVFCM','MVAG']):
            stats=subset[subset.model==model].groupby('display').lira_auc.agg(['mean','std'])
            x=np.arange(len(stats))
            ax.bar(x,stats['mean'],yerr=stats['std'].fillna(0),capsize=2)
            ax.set(xticks=x,xticklabels=stats.index,ylabel='LiRA AUC (mean ± SD)',title=model,ylim=(0,1))
            ax.tick_params(axis='x',labelrotation=35,labelsize=7); ax.axhline(.5,color='grey',ls='--')
        fig.suptitle(f'{selection}: online LiRA, 5% and 10% deletion')
        fig.savefig(output/f'lira_auc_{selection}.png',dpi=160); plt.close(fig)

def markdown_table(frame):
    columns=list(frame.columns)
    rows=[]
    for values in frame.itertuples(index=False,name=None):
        rows.append('| '+' | '.join('—' if pd.isna(v) else f'{v:.4f}' if isinstance(v,(float,np.floating)) else str(v) for v in values)+' |')
    return '\n'.join(['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |',*rows])

def write_report(frame,output,manifest):
    compact=summaries(frame,output)
    health=pd.read_csv(output/'base_health_summary.csv')
    unqualified=pd.read_csv(output/'base_health.csv')
    unqualified=unqualified[(unqualified.model=='MVFCM') & ~unqualified.fuzzifier_qualified.astype(bool)]
    lines=['# Multi-view unlearning pilot v2','',f"Status: {manifest['status']}",'',
        f"Command: `{manifest.get('command','python experiments/run_pilot_v2.py')}`",'',
        f"Python: `{manifest.get('python','')}`. CPU workers: {manifest.get('workers',4)}; one BLAS/OpenMP thread per worker.",'',
        f"Library versions: `{manifest.get('versions','same active environment as v1')}`.",'',
        f"Validation: {manifest.get('validation','staged pytest suites and the complete-grid artifact audit')}.",'',
        f"Rows: {len(frame)}; shadows per model/dataset/seed: {manifest.get('n_shadows',16)}; seeds: 0–4.",'',
        f"Full-run wall clock: {manifest.get('wall_seconds',0):.3f} seconds; original health preparation: {manifest.get('health_wall_seconds',0):.3f} seconds. Phase times are in run_manifest.json.",'',
        '## Base health (mean over seeds; m values list the training-only choices)','',markdown_table(health),'',
        '## Headline: random deletion at 5% and 10% only','',markdown_table(compact),'',
        'speedup retains v1 semantics (fresh-retrain time / method time); speedup_matched uses matched-retrain time. The speed/fidelity plots use the matched denominator. A fresh fit uses ten anchor initialisations, whereas matched and warm fits use one specified initialisation. Both ratios are needed to separate this cost from deletion work. Summary.csv gives means and sample SD per dataset/condition across five seeds. Adversarial results are separate.','',
        '## Interpretation of the headline measurements','',*findings(frame),'',
        '## Protocol and scope','',
        '- v1 source and results are preserved. v1_preservation.json hashes the pre-existing files; preservation is checked at the end. New modules are under v2/ and all new measurements under results/v2/. No installation or deletion is performed.',
        '- The same seeded 80/20 split as v1 is used. Numeric views are training-z-scored then reduced to 50 PCA components when dimensionality exceeds 50. BBCSport uses training-fitted TF-IDF/L2 then 50-component TruncatedSVD. PCA/SVD is explicitly seeded. The transformed coordinates are frozen for target methods and attacker shadows. The scope is clusterer unlearning, not unlearning preprocessing.',
        '- m is selected separately within each dataset/seed training split, never using labels or held-out data: largest value in {1.05,1.1,1.2,1.3,1.5,2} meeting confidence >1.5/c and all c clusters having >=1% argmax assignments. Per-split selection avoids using one split\'s holdout to tune another. If none qualifies, m=1.05 is run and the health failure is retained explicitly.',
        '- MVFCM stops at relative objective change <1e-7 OR max membership change <1e-5, with 1000 iterations maximum. The full fuzzifier search and every model fit have convergence, iteration count, and final objective diagnostics.',
        '- MVAG uses ten explicit seeded k-means++/Lloyd restarts per view, retaining the winning initial centres, and spectral KMeans n_init=20. To make averaging independently fitted graphs meaningful, anchors are aligned across views by Hungarian overlap of hard assignments. The corresponding initial centres are permuted as well. Matched/warm fits preserve that indexing.',
        '- Auto-weighting minimises sum_v sqrt(||Bv-B||_F^2 + 1e-12) by iterated weighted consensus: w_v proportional to 1/sqrt(per-view squared graph disagreement + 1e-12). This explicitly defines the graph loss. Fusion stops at relative objective/weight change tolerance 1e-7, max 200. Final objective for MVAG is this graph-fusion objective; anchor inertia and component iterations are recorded separately.',
        '- Fresh retrain recomputes its starts. Matched retrain reuses the stored winning original initial centres and spectral seed. Any deleted initial sample is replaced by its nearest retained point separately in each view. The original number of anchors is frozen within each deletion comparison (including shadows), so a deletion does not change graph dimension. Matched retrain really refits even for zero deletion.',
        '- The noise floor is mean pairwise ARI of five fresh solutions on identical retained data: the same-seed fresh reference plus four new explicit seeds. It is an empirical agreement level, not a mathematical lower bound on achievable fidelity.',
        '- Membership errors and centre shifts retain their v1 applicability to MVFCM; the corresponding MVAG entries are blank. MVAG fidelity uses label ARI, and graph-update correctness is checked directly against reconstructed S0.',
        '- Anchor downdating subtracts hard-assignment sums/counts. Safe assignments are skipped when largest Euclidean centre motion is below half the nearest/second-nearest distance gap; conservative bounds propagate across Lloyd steps. n_rechecked counts unique retained samples checked across views; n_recheck_evaluations counts repeated distance evaluations. Empty anchors are deterministically reseeded using farthest retained points.',
        '- Adaptive-neighbour weights also depend on the sixth distance. Graph-row certification caches seven neighbours and bounds possible entry into the first six; rows with affected neighbours or uncertified gaps are recomputed. S0 removes deleted/changed old row contributions and adds new contributions. Relearning view weights can change every consensus row, so n_graph_rows can exceed n_view_graph_rows.',
        '- Large-L equality to matched retrain is tested on a well-separated, no-tie synthetic case. Different KMeans starts can converge to different local optima; absence of ties alone does not guarantee equality on arbitrary data. We also test bounded Lloyd refinement against a full Lloyd implementation and graph updates against exact reconstruction.',
        '- View deletion refits references on surviving views; cached graph methods drop the view and update fusion/spectral clustering. View-deletion membership attacks are undefined because no records are deleted. NO-UNLEARN keeps original outputs and is marked not optimised (converged=False, iterations=0).',
        '- Method timers include copies, retained-row selection, and model updates. Data/preprocessing, noise-floor replicas, attacks, plotting, and process scheduling are excluded. Four independent CPU jobs run concurrently; absolute submillisecond timings are approximate. Scaling uses the same worker settings.','',
        '## Online LiRA and simple attack','',
        '- Per the clarified instruction, the shadow pool contains ALL samples, including controls. Target models only fit the original 80% pool; shadow membership never modifies a target. Sixteen random-half shadows use the same frozen preprocessing, chosen m and anchor count. Random halves are paired with their complements so each point has exactly eight IN and eight OUT observations (for odd pool sizes, half sizes differ by one).',
        '- For each point, separate IN and OUT means are fitted. Each feature has one globally pooled IN residual variance and one OUT residual variance (minimum 1e-6). Fuzzy features are log nearest-centre distance and logit maximum membership; graph features are log nearest-anchor distance. The Gaussian score sums independent feature log-likelihood ratios, IN minus OUT. Target scores are not flipped or retrained using evaluation membership labels.',
        '- LiRA AUC and TPR use all selected deleted/control points; TPR is the largest empirical ROC TPR at FPR <=1% or <=5%, without interpolation. Small control sets cannot resolve these FPRs finely. The v1 logistic attack still trains on half the pairs and evaluates on the other half.',
        '- Random controls are a seeded equal-size subset of never-seen points. Adversarial controls use the same smallest top-two membership gap rule on original-model never-seen memberships; those results are kept separate. The 1% rates are diagnostic and excluded from headline tables/plots.',
        f"- Shadow count decision: {manifest.get('shadow_decision','16 requested; no reduction')}",'',
        '## Health exceptions / skipped work','']
    if len(unqualified):
        lines+=['No admissible m was found for the following training splits. Their m=1.05 fallback remains visible; no healthy-model claim is made.','',markdown_table(unqualified[['dataset','seed','chosen_m','effective_clusters']]),'']
    for item in manifest.get('skipped',[]): lines.append('- '+item)
    lines+=['','## Dataset checksums','',*['- '+k+': `'+v+'`' for k,v in manifest.get('checksums',{}).items()]]
    for name in ('SCALING.md','STAGE_B.md'):
        if (output/name).exists(): lines+=['',(output/name).read_text(encoding='utf-8')]
    (output/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (output/'run_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return compact

def findings(frame):
    headline=frame[(frame.setting=='sample_random') & frame.rate.isin([.05,.1])]
    lines=[]
    for model,method,budget in [('MVFCM','STAT-DOWNDATE',3),('MVAG','ANCHOR-DOWNDATE',1),('MVAG','ANCHOR-DOWNDATE',3),('MVAG','GRAPH-DOWNDATE',0)]:
        selected=headline[(headline.model==model)&(headline.method==method)&(headline.budget==budget)]
        reference=headline[(headline.model==model)&(headline.method=='MATCHED-RETRAIN')]
        if selected.empty: continue
        name=f'{model} {method}'+(f' budget={budget}' if budget else '')
        lines.append(f'- {name}: mean matched ARI {selected.fidelity_ari_matched.mean():.4f}, fresh-solution noise floor {selected.noise_floor_ari.mean():.4f}; median speed-up vs matched retraining {selected.speedup_matched.median():.2f}x (mean {selected.speedup_matched.mean():.2f}x). Mean LiRA AUC {selected.lira_auc.mean():.4f} vs matched reference {reference.lira_auc.mean():.4f}.')
    lines.append('- These are empirical comparisons, not a deletion/privacy guarantee. AUC below 0.5 is retained with the predefined IN-minus-OUT score orientation; it is not post-hoc flipped. Matched references can still differ from warm-start local optima. Health failures, convergence flags, per-dataset variation, and uncertainty should be read with the pooled means.')
    return lines
