from pathlib import Path
import json,pickle,time
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from ..v3.reporting import table
from .protocol import OUTPUT,ROOT,MAIN,preservation,seeds
from .decisions import decide
from .plots import plots

CELL=['dataset','study','pipeline','strategy','prep','multiple','setting','rate','attack']

def collect():
    pilot=pd.concat([pd.read_csv(p,low_memory=False) for p in sorted((OUTPUT/'jobs').glob('*/*_pilot.csv'))],ignore_index=True)
    health=pd.concat([pd.read_csv(p) for p in sorted((OUTPUT/'jobs').glob('*/*_health.csv'))],ignore_index=True)
    # Preserve the complete v4 schema, including fields not applicable to v5.
    old_columns=list(pd.read_csv(ROOT/'results/v4/pilot_results.csv',nrows=0).columns)
    for key in old_columns:
        if key not in pilot:pilot[key]=np.nan
    keys=['dataset','study','pipeline','seed','setting','rate']
    reference=pilot[pilot.strategy.eq('NONPRIVATE')&pilot.prep.eq('PUBLIC')&pilot.method.eq('MATCHED-RETRAIN')&pilot.attack.eq('selected')][keys+['seconds','update_seconds']].rename(columns={'seconds':'np_reference_seconds','update_seconds':'np_reference_update_seconds'})
    pilot=pilot.merge(reference,on=keys,how='left');pilot['np_matched_seconds']=pilot.np_reference_seconds;pilot['speedup_vs_np_matched']=pilot.np_reference_seconds/pilot.seconds
    pilot['speedup_update_vs_np_matched']=pilot.np_reference_update_seconds/pilot.update_seconds
    mask=pilot.strategy.eq('NONPRIVATE')&pilot.prep.eq('PUBLIC');pilot.loc[mask,'speedup_matched']=pilot.loc[mask,'speedup_vs_np_matched']
    fresh=pilot[pilot.method.eq('FRESH-RETRAIN')&pilot.lira_auc.notna()].copy();stream=None
    if (OUTPUT/'stream_attacks.csv').exists():
        stream=pd.read_csv(OUTPUT/'stream_attacks.csv').drop(columns=['calibrated','calibration_status'],errors='ignore');sf=stream.copy();sf['lira_auc']=sf.fresh_auc;sf['tpr_at_1fpr']=sf.fresh_tpr_at_1fpr
        fresh=pd.concat([fresh,sf],ignore_index=True)
    rows=[]
    for values,g in fresh.groupby(CELL,dropna=False):
        base=dict(zip(CELL,values));ready=g.seed.nunique()==len(seeds(base['dataset']));auc=float(g.lira_auc.mean());passed=ready and abs(auc-.5)<=.05+1e-12
        rows.append(dict(**base,fresh_auc=auc,fresh_tpr_at_1fpr=g.tpr_at_1fpr.mean(),n_seeds=g.seed.nunique(),n_cells=len(g),calibrated=passed,calibration_status='calibrated' if passed else 'uncalibrated' if ready else 'pending'))
    calibration=pd.DataFrame(rows);calibration.to_csv(OUTPUT/'calibration.csv',index=False)
    pilot=pilot.drop(columns=['calibrated','calibration_status']).merge(calibration[CELL+['calibrated','calibration_status']],on=CELL,how='left')
    pilot['calibrated']=pilot.calibrated.eq(True);pilot['calibration_status']=pilot.calibration_status.fillna('not evaluated')
    if stream is not None:stream.merge(calibration[CELL+['calibrated','calibration_status']],on=CELL,how='left').to_csv(OUTPUT/'stream_attacks.csv',index=False)
    pilot.to_csv(OUTPUT/'pilot_results.csv',index=False);health.to_csv(OUTPUT/'base_health.csv',index=False)
    pilot[pilot.attack.eq('selected')].to_csv(OUTPUT/'profile.csv',index=False)
    pilot[pilot.setting.eq('adversarial')].to_csv(OUTPUT/'adversarial.csv',index=False)
    exact=pd.concat([pd.read_csv(p) for p in sorted((OUTPUT/'jobs').glob('*/*_exact.csv'))],ignore_index=True);exact.to_csv(OUTPUT/'exactness.csv',index=False)
    return pilot,health,calibration,exact

def schema_audit(pilot,exact):
    old=list(pd.read_csv(ROOT/'results/v4/pilot_results.csv',nrows=0).columns)
    if not set(old)<=set(pilot.columns):raise AssertionError('Missing v4 columns')
    key=['dataset','study','pipeline','seed','prep','strategy','multiple','setting','rate','method']
    selected=pilot[pilot.attack.eq('selected')&pilot.lira_auc.notna()]
    if selected.duplicated(key).any():raise AssertionError('Duplicate selected rows')
    for choice in ('anchor','full'):
        group=selected[selected.selected_attack.eq(choice)];ref=pilot[pilot.attack.eq(choice)];joined=group.merge(ref,on=key,suffixes=('_selected','_ref'))
        if len(joined)!=len(group):raise AssertionError('Missing selected-attack reference')
        for metric in ('lira_auc','tpr_at_1fpr','tpr_at_5fpr'):
            if not np.array_equal(joined[metric+'_selected'],joined[metric+'_ref']):raise AssertionError('Selected metrics differ from LOSO choice')
    public=pilot[pilot.method.eq('ROW-DELETE')]
    if not public.retained_row_reads.eq(0).all() or not public.retained_feature_reads.eq(0).all():raise AssertionError('PUBLIC UPDATE scanned retained data')
    if not exact.passed.all():raise AssertionError('A deterministic rebuild audit failed')
    return dict(v4_columns_preserved=len(old),selected_rows=len(selected),selected_copies_exact=True,exact_checks=len(exact),exact_checks_passed=int(exact.passed.sum()),protected_files=preservation())

def finalize(manifest):
    start=time.perf_counter();manifest['status']='reporting';(OUTPUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2))
    pilot,health,calibration,exact=collect();audit=schema_audit(pilot,exact);(OUTPUT/'audit.json').write_text(json.dumps(audit,indent=2))
    from .lsc import BACKEND
    manifest['lsc_backend']=BACKEND
    try:
        import numba
        manifest['versions']['numba']=numba.__version__
    except ImportError:pass
    decision=decide(pilot,health,calibration,exact);plots(health,pilot)
    health_summary=health.groupby(['dataset','study','pipeline','strategy','prep','multiple']).agg(acc=('acc','mean'),nmi=('nmi','mean'),ari=('ari','mean'),occupied_clusters=('occupied_clusters','mean'),converged=('converged','mean')).reset_index()
    health_summary.to_csv(OUTPUT/'base_health_summary.csv',index=False)
    from .protocol import SPECS
    failures=health[~health.converged.astype(bool)|health.apply(lambda r:r.occupied_clusters<SPECS[r.dataset][2],axis=1)];failures.to_csv(OUTPUT/'health_failures.csv',index=False)
    specs=[('NONPRIVATE','PUBLIC',5),('PUBLIC','PUBLIC',5),('RANDOM','DI',20),('RANDOM','PUBLIC',20),('NONPRIVATE','DI',5)];utility=[]
    base=health[health.study.eq('main')]
    for name in MAIN:
        row=dict(dataset=name)
        for strategy,prep,multiple in specs:row[f'{strategy}+{prep}']=base[base.dataset.eq(name)&base.strategy.eq(strategy)&base.prep.eq(prep)&base.multiple.eq(multiple)].acc.mean()
        utility.append(row)
    utility=pd.DataFrame(utility);utility.to_csv(OUTPUT/'utility_summary.csv',index=False)
    old=pd.read_csv(ROOT/'results/v4/base_health.csv',low_memory=False);old=old[old.study.eq('main')&old.pipeline.eq('MVAG')&old.strategy.isin(['NONPRIVATE','PUBLIC'])]
    new=base[base.prep.eq('PUBLIC')&base.strategy.isin(['NONPRIVATE','PUBLIC'])]
    comparison=new[['dataset','seed','strategy','acc','nmi']].merge(old[['dataset','seed','strategy','acc','nmi']],on=['dataset','seed','strategy'],how='left',suffixes=('_v5','_v4'))
    comparison['acc_change']=comparison.acc_v5-comparison.acc_v4;comparison['nmi_change']=comparison.nmi_v5-comparison.nmi_v4;comparison.to_csv(OUTPUT/'public_alignment_vs_v4.csv',index=False)
    # NONPRIVATE is a control: PUBLIC-only alignment is the intended PUBLIC change.
    controls=comparison[comparison.strategy.eq('NONPRIVATE')&comparison.acc_v4.notna()]
    if not np.allclose(controls.acc_change,0,atol=1e-12,rtol=0):raise AssertionError('Unchanged NONPRIVATE baseline differs from v4')
    fields=['acc','nmi','ari','fidelity','fidelity_ari_matched','fidelity_ari','noise_floor_ari','fidelity_vs_noise','update_seconds','label_seconds','seconds',
        'speedup_vs_np_matched','speedup_update_vs_np_matched','speedup_vs_own_fresh','lira_auc','tpr_at_1fpr','tpr_at_5fpr','excess_auc_vs_fresh','anchor_hit_fraction','rows_recomputed']
    selected=pilot[pilot.study.eq('main')&pilot.headline&pilot.attack.eq('selected')&pilot.lira_auc.notna()];rows=[]
    for values,g in selected.groupby(['strategy','prep','multiple','method']):
        for pool,part in [('all',g),('calibrated',g[g.calibrated])]:
            row=dict(zip(['strategy','prep','multiple','method'],values));row.update(pool=pool,n_cells=len(part));row.update({field:part[field].mean() for field in fields});rows.append(row)
    headlines=pd.DataFrame(rows);headlines.to_csv(OUTPUT/'privacy_headline.csv',index=False)
    prep_rows=[]
    for path in sorted((OUTPUT/'jobs').glob('*/context.pkl')):
        with path.open('rb') as f:ctx=pickle.load(f)
        prep_rows.append(dict(dataset=ctx['dataset'],seed=ctx['seed'],prep=ctx['prep'],n_train=len(ctx['train'][0]),n_public=len(ctx['public'][0]),n_never=len(ctx['never'][0]),actual_dims=json.dumps(ctx['actual_dims']),projection_seeds=json.dumps(ctx['projection_seeds']),preprocessing_seconds=ctx['preprocessing_seconds']))
    pd.DataFrame(prep_rows).to_csv(OUTPUT/'preprocessing.csv',index=False)
    manifest.update(status='Complete',finished_utc=datetime.now(timezone.utc).isoformat(),audit=audit,health_failures=len(failures))
    elapsed=time.perf_counter()-start;manifest['stage_seconds']['stage9_report']=manifest['stage_seconds'].get('stage9_report',0)+elapsed;manifest['wall_seconds']+=elapsed
    (OUTPUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2))
    checksums=pd.DataFrame(json.loads((OUTPUT/'dataset_checksums.json').read_text()))
    checksums['dims']=checksums.dims.map(json.dumps);checksums.to_csv(OUTPUT/'dataset_checksums.csv',index=False)
    distribution=pd.read_csv(OUTPUT/'distributional_test.csv');scale=pd.read_csv(OUTPUT/'scaling_summary.csv');full=scale[scale.n_train.eq(scale.n_full)&scale.request_type.eq('single')]
    full.to_csv(OUTPUT/'scaling_full_summary.csv',index=False)
    slopes=pd.read_csv(OUTPUT/'scaling_slopes.csv')
    scaling_table=full.merge(slopes,on=['dataset','strategy','method','request_type','timing_mode'],how='left')
    correlation=pd.read_csv(OUTPUT/'capacity_law_correlation.csv');lsc=pd.read_csv(OUTPUT/'lsc_five_dataset_utility.csv')
    selected_cal=calibration[calibration.attack.eq('selected')]
    lines=['# Multi-view unlearning pilot v5','',f"Command: `{manifest['command']}`. Full cached rerun: `python experiments/run_pilot_v5.py`. Python: `{manifest['python']}`. Versions: `{manifest['versions']}`.",
        '', 'CPU only, four worker processes, one BLAS/OpenMP thread per worker. Nothing installed. No network used. No pre-existing file was deleted.',
        '',f"All {audit['protected_files']} protected v1-v4 source/data/result files match preservation.json. V1-v4 entry points and outputs remain runnable and unchanged. Stage wall clocks (seconds): `{manifest['stage_seconds']}`. Total execution wall time: {manifest['wall_seconds']:.1f} seconds.",
        manifest.get('recovered_timing_note',''),
        '',f"Runtime forecast after scaling: `{manifest.get('forecast',{})}`. Reductions: `{manifest.get('skipped',[])}`.",
        '', '## Data correction and checksums','',
        'NUS-WIDE-OBJ is the supplied 30,000-sample, five-view, 31-class file (65, 226, 145, 74, 129 features). The v4 specification of 26,315 samples was wrong. V5 accepts 30,000 without subsampling or changing the source file; its SHA-256 is the pre-specified b26af5c76f42df42bc45a8b7f7f4387f73f7ce4a8349ead80427b05a3ee9ac88. V4 results are preserved, including its historical shape-mismatch note.',
        '',table(checksums),
        '', '## Frozen protocol and preprocessing','',
        '- PUBLIC/TRAIN/NEVER are seeded, label-free 20%/60%/20% splits with v4 integer rounding. All eight datasets run. The four smaller datasets use seeds 0-4, 16 shadows and 10 anchor restarts; MNIST-10k, ALOI, Reuters and NUS-WIDE-OBJ use seeds 0-2, eight shadows and three anchor restarts. Spectral KMeans always uses three restarts and a fixed data-independent comparison seed, FRESH included.',
        '- DI-PREP fits no data statistics: signed log1p for dense features, log1p counts for sparse text, then row L2 normalisation. Views wider than 50 multiply a Gaussian d-by-50 matrix with variance 1/50 and normalise again. Projection seeds depend only on dataset/view, not split/seed/data; they and actual dimensions are recorded in preprocessing.csv. Zero rows remain zero. The controlled benchmark keeps the same 60% TRAIN for DI and PUBLIC preps; DI never needs the reserved PUBLIC samples.',
        '- Supplied-data clarification: the pinned Reuters sparse matrices are signed real features, with per-view minima between -8.444464 and -4.738731, not nonnegative counts. Plain log1p would be undefined. V5 extends the specified signed numeric transform to sparse nonzeros: sign(x)*log1p(abs(x)). This is exactly log1p for nonnegative counts, preserves signs and fits no statistics; the deviation from the count-only input assumption is explicit and tested. No Reuters row is dropped or shifted.',
        '- PUBLIC-PREP exactly retains v4 PUBLIC-fitted numeric zscore/PCA or Reuters TF-IDF/L2/SVD and PUBLIC-percentile clipping. PUBLIC KMeans anchors and their Hungarian alignment are fitted on PUBLIC once and frozen. public_alignment_vs_v4.csv reports the changed PUBLIC utility and the unchanged NONPRIVATE control.',
        '- Main RANDOM uses m=min(20c,1000,floor(n_train/5)); 5c is a diagnostic. The requested 5c/10c/20c/40c sweep is utility only (both preps); its results never select the main capacity. Baseline PUBLIC/NONPRIVATE use 5c. Scaling holds baseline m=5c even for ALOI n=2000 as in v4, while RANDOM obeys its cap at each nested n. Consequently the NUS RANDOM capacity rises from 400 at n=2000 to 620; the pre-registered slope includes this change.',
        '', '## RANDOM sampling, deletion and release','',
        f"- All uniform sample-anchor selections and replacements, including distribution tests, use domain-separated HMAC streams from the existing ignored private master cache. No new master seed is generated or printed. Its public SHA-256 is `{manifest['master_seed_sha256']}`. Attack scoring/selection imports no private-cache service. Split, request, projection, KMeans-start and comparison seeds remain public.",
        '- Select distinct TRAIN indices uniformly without replacement. Anchor slot j is the same record in every view, so RANDOM needs no cross-view alignment. Selection uses a private Generator.choice stream. Each replacement uses rejection sampling over original record indices until a retained non-anchor is drawn; this is uniform over the eligible set and scans no candidate list.',
        '- Requests are processed in their supplied order. First subtract the deleted row products. On an anchor hit, replace that slot in every view, scan distances to the new anchor, and recompute only affected per-view rows. Affected means the old slot was among the cached six nearest anchors, or the new distance wins entry to those six. Exact distance ties use the same stable slot ordering as a cold rebuild. Integer old-minus-new cross statistics are accumulated over the union of affected records. Future requested records remain eligible until their turn, exactly as specified.',
        '- Cached row overlays and a deletion set avoid copying retained-row arrays on ordinary updates. UPDATE performs statistics, small-Gram fusion, eigendecomposition and anchor-level KMeans. It does not label retained points. LABEL gathers active rows and computes weighted anchor votes only when called. A batch defers fusion/eigen/KMeans until all its record-level statistic changes are complete, since those steps never influence replacement choices or per-view neighbours.',
        '- PUBLIC UPDATE and RANDOM non-hit UPDATE read only deleted rows, never retained feature/row arrays. Access-guard tests enforce that property. An anchor-hit RANDOM UPDATE necessarily reads retained features and nearest caches for the explicitly requested O(n*d*V) replacement scan; applying a no-retained-read assertion to that branch would contradict R-DELETE. Per-request counters distinguish these branches.',
        '- RANDOM anchors contain individual training feature vectors. The unlearning guarantee concerns deleted records; released RANDOM anchors provide no privacy protection for retained records. released() exports prediction/anchor/statistic state and excludes private TRAIN arrays, row caches, deletion bookkeeping and anchor indices. Private research caches retain source data for evaluation and must not be released.',
        '- Distributional exactness concerns the final postdeletion model for the tested fixed requests. It does not erase information in historical releases that already exposed subsequently deleted sample anchors. Adversarial requests are reported separately; the headline privacy pool uses fixed seeded random requests.',
        '', '## Exactness, fidelity and attacks','',
        f'- All {len(exact)} deterministic real-data audits pass with identical LABEL outputs and max S0/G difference <1e-8. Main headline audits cover every dataset, both RANDOM preps, capacities 20c and diagnostic 5c, and PUBLIC; LSC and final stream audits are also in exactness.csv.',
        '',table(distribution),
        '', '- The four distributional comparisons each use 200,000 production-sampler update runs and 200,000 fresh samples: a fixed deletion, conditioning it to be an anchor, conditioning it to be a non-anchor, and a fixed two-record batch. A two-sample chi-square contingency test uses all possible retained anchor sets. Streams were fixed before testing and no p-value-dependent rerun is performed.',
        '- NONPRIVATE fidelity uses matched initialization, replacing deleted initial points by nearest retained records. PUBLIC fidelity is against its own FRESH. RANDOM fidelity uses a cold rebuild with the resulting retained anchor set; fidelity to independent RANDOM FRESH and a five-fit noise floor is separately recorded. Noise-floor fits change all active fitting streams and spectral seeds while preprocessing/PUBLIC anchors remain frozen.',
        '- LiRA and shadow-only LOSO selection follow v4. The pool is TRAIN union NEVER, with paired seeded halves. Per-point IN/OUT means and globally pooled IN/OUT residual variances use floor 1e-6. Anchor statistics are log nearest-anchor distance; full adds log sixth-neighbour distance, log largest fused-row weight and spectral-centroid margin. LSC uses reconstruction residual, code norm and embedding margin. Exact constant statistics are stabilised as in v4. Selection accepts no target membership or target model; all settings record the shared bank\'s LOSO AUCs and choice.',
        '- Calibration fixes dataset/study/strategy/prep/capacity/setting/rate and averages seeds, including diagnostics, adversarial cells and stream references. Anchor/full/selected metrics are retained; every privacy decision uses selected. Headline tables expose both the all-cell pool and calibrated subset. E4 uses the pre-specified pooled random 5%/10% cells for both 20c RANDOM preps; calibration remains the separate E1 gate. Random 5c and NONPRIVATE+DI have no attack and are marked not evaluated.',
        '- Random requests and NEVER controls are seeded. Adversarial requests and controls have the smallest original top-two membership gap. Final stream controls are distinct NEVER records matched by minimum-cost ambiguity-gap assignment. TPR is the maximum empirical TPR at FPR<=1%/5%, without interpolation. Excess metrics always subtract the same setting/seed\'s own FRESH.',
        '',f'Selected calibration: {int(selected_cal.calibrated.sum())}/{len(selected_cal)} cells pass. All failures remain in calibration.csv.',
        '', '## Timing, streams, LSC and capacity law','',
        '- Scaling uses 50 independent seeded single-record requests per n/seed against one original, plus one independent 1% batch. All anchor hits count in the RANDOM mean; hit and non-hit medians are descriptive, with no forced hits or case exclusion. Ratios are matched/fresh UPDATE baselines divided by UPDATE, and total baselines divided by UPDATE+LABEL. E2 uses PUBLIC medians and RANDOM arithmetic means; slope fits use log latency versus log n. Loading, preprocessing, attacks, quality and audits are outside method timers.',
        '- All main methods record UPDATE and LABEL separately. Full refits include anchor fitting, row construction and downstream work in UPDATE. NO-UNLEARN skips statistic changes but computes retained labels when called. Per-stage profiles and hit/recompute counters are in the raw tables. Cases resume from private local caches; no v1-v4 result is written.',
        '- Stage 6 runs alpha=1 LSC on NUS-WIDE-OBJ only, with v4\'s NONPRIVATE and PUBLIC methods at random 5%/10%. lsc_five_dataset_utility.csv combines seed-mean base utility with the four unchanged v4 LSC datasets; the final macro is an equal-weight five-dataset mean. LSC UPDATE includes re-embedding and KMeans on all retained samples, as in v4; its LABEL timer only retrieves the resulting labels. LSC remains n-dependent and is separate from the MVAG UPDATE claim.',
        f"- V5 LSC statistic backend: {BACKEND}. The already-installed Numba compiler accelerates the same per-row rounding and signed two-int64-limb accumulation, with fastmath and parallel execution disabled. lsc_backend_validation.csv verifies identical integer sums on all four full-size NUS targets saved by the v4 kernel. Compatible target/shadow caches were reused; interrupted CSVs are retained in lsc_numpy_attempt/. Original cached setup timings still reflect their NumPy fits; subsequent method timings use the compiled backend. The interrupted stage time remains included. If Numba is unavailable, the code falls back to the unchanged v4 NumPy kernel.",
        '- Capacity analysis reads v3 capacity/main, v4 main selected NONPRIVATE, and v2 MVAG without new research fits. It pairs NO-UNLEARN and own FRESH per seed/rate over random 5%/10% source cells, records each source\'s attack, pools duplicate v3 main/sweep dataset/m cells once and keeps v3/v4 version families distinct. V2 points use its different 80% training/preprocessing/anchor/attack protocol, are hollow in the plot and do not enter Spearman correlation. Uncalibrated source cells are retained as requested.',
        '- Stream requests are cumulative and keep global TRAIN indices stable. PUBLIC and RANDOM perform UPDATE only for each of 200 requests; LABEL and exact cold-rebuild audits run after request 200. NONPRIVATE matched retrains from its original initialization with all cumulative deletions. Final selected attacks compare all 200 deleted records with 200 matched NEVER controls.',
        '', '## Results','',table(decision),'','Utility per dataset:','',table(utility),'','Five-dataset LSC utility:','',table(lsc),'','Capacity correlation:','',table(correlation),
        '',f'{len(failures)} base-health rows have nonconvergence or fewer occupied clusters than requested. They remain in base_health.csv and health_failures.csv; no unhealthy fit is silently filtered. Full health, calibration, scaling and privacy tables are CSV files, and the runner prints the seven requested final tables.',
        '', 'All requested criteria retain their thresholds. Failures are reported results, not reasons to change sampling, capacities or seeds.']
    (OUTPUT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    for title,frame in [('Base health',health_summary),('Calibration',calibration),('Scaling slopes and full-n ratios',scaling_table),('Utility per dataset',utility),('Privacy headline',headlines),('Capacity-law correlation',correlation),('Decisions',decision)]:
        print('\n'+title+'\n'+frame.to_string(index=False),flush=True)
    return decision
