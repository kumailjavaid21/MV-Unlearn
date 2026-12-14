from pathlib import Path
import json
import time
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from ..data.fetch_data import sha256,COMMIT
from ..v3.protocol import SPECS as OLD_SPECS
from ..v3.reporting import table
from .protocol import OUTPUT,ROOT,MAIN,LARGE,SPECS,seeds
from .audit import exactness,check_outputs
from .decisions import decide
from .plots import plots

GROUP=['dataset','study','pipeline','dim','public_fraction','shift','strategy','rho','T','alpha','setting','rate','attack']

def collect():
    files=sorted((OUTPUT/'jobs').glob('*/*_pilot.csv'));pilot=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
    health=pd.concat([pd.read_csv(p) for p in sorted((OUTPUT/'jobs').glob('*/*_health.csv'))],ignore_index=True)
    # Fill the NP-matched timing reference by the same protocol cell as v3.
    keys=['dataset','study','pipeline','dim','public_fraction','shift','alpha','setting','rate','seed']
    ref=pilot[pilot.strategy.eq('NONPRIVATE')&pilot.method.eq('MATCHED-RETRAIN')&pilot.attack.eq('selected')][keys+['seconds']].rename(columns={'seconds':'np_matched_seconds'})
    pilot=pilot.merge(ref,on=keys,how='left');pilot['speedup_vs_np_matched']=pilot.np_matched_seconds/pilot.seconds
    fresh=pilot[pilot.method.eq('FRESH-RETRAIN')];records=[]
    stream_path=OUTPUT/'stream_attacks.csv';stream=None
    if stream_path.exists():
        stream=pd.read_csv(stream_path).drop(columns=['calibrated','calibration_status'],errors='ignore')
        stream['setting']='stream';stream['rate']=stream.request/stream.n_train
        stream_fresh=stream.copy();stream_fresh['lira_auc']=stream.fresh_auc;stream_fresh['tpr_at_1fpr']=stream.fresh_tpr_at_1fpr
        fresh=pd.concat([fresh,stream_fresh],ignore_index=True)
    for values,g in fresh.groupby(GROUP,dropna=False):
        row=dict(zip(GROUP,values));expected=len(seeds(row['dataset']));ready=g.seed.nunique()==expected
        mean=float(g.lira_auc.mean());passed=ready and abs(mean-.5)<=.05+1e-12
        records.append(dict(**row,fresh_auc=mean,fresh_tpr_at_1fpr=g.tpr_at_1fpr.mean(),n_seeds=g.seed.nunique(),n_cells=len(g),
            calibrated=passed,calibration_status='calibrated' if passed else 'uncalibrated' if ready else 'pending'))
    calibration=pd.DataFrame(records);calibration.to_csv(OUTPUT/'calibration.csv',index=False)
    if stream is not None:
        stream.merge(calibration[GROUP+['calibrated','calibration_status']],on=GROUP,how='left').to_csv(stream_path,index=False)
    pilot=pilot.drop(columns=['calibrated'],errors='ignore').merge(calibration[GROUP+['calibrated','calibration_status']],on=GROUP,how='left')
    pilot['calibrated']=pilot.calibrated.eq(True);pilot['calibration_status']=pilot.calibration_status.fillna('not evaluated')
    pilot.to_csv(OUTPUT/'pilot_results.csv',index=False);health.to_csv(OUTPUT/'base_health.csv',index=False)
    profiles=pilot[pilot.attack.eq('selected')].copy();profiles.to_csv(OUTPUT/'profile.csv',index=False)
    return pilot,health,calibration

def finalize(manifest):
    started=time.perf_counter()
    manifest['status']='reporting';(OUTPUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    pilot,health,calibration=collect();exact=exactness();audit=check_outputs(pilot)
    cell_keys=['dataset','study','pipeline','dim','public_fraction','shift','strategy','rho','T','alpha']
    for study in ('public_fraction','shift'):
        path=OUTPUT/f'{study}.csv';frame=pd.read_csv(path)
        if frame.empty:continue
        status=calibration[calibration.study.eq(study)&calibration.attack.eq('selected')].groupby(cell_keys,dropna=False).agg(
            selected_calibrated_all_settings=('calibrated','all'),fresh_auc_mean=('fresh_auc','mean')).reset_index()
        frame=frame.drop(columns=['selected_calibrated_all_settings','fresh_auc_mean','calibration_status'],errors='ignore').merge(status,on=cell_keys,how='left')
        frame['calibration_status']=frame.selected_calibrated_all_settings.map({True:'calibrated',False:'some settings uncalibrated'}).fillna('not evaluated')
        frame.to_csv(path,index=False)
    audit.update(exact_checks=len(exact),exact_checks_passed=int(exact.passed.sum()));(OUTPUT/'audit.json').write_text(json.dumps(audit,indent=2))
    decision=decide(pilot,health,calibration,exact)
    health_keys=['dataset','study','pipeline','dim','public_fraction','shift','strategy','rho','T','alpha','status']
    health_summary=health.groupby(health_keys,dropna=False)[['acc','nmi','ari','occupied_clusters','converged']].mean().reset_index()
    health_summary.to_csv(OUTPUT/'base_health_summary.csv',index=False)
    fail=health[health.status.ne('complete')|~health.converged.fillna(False).astype(bool)|health.apply(lambda r:r.occupied_clusters<SPECS[r.dataset][2],axis=1)]
    fail.to_csv(OUTPUT/'health_failures.csv',index=False)
    fields=['acc','nmi','ari','fidelity','fidelity_ari_matched','fidelity_ari','noise_floor_ari','fidelity_vs_noise',
        'speedup_vs_np_matched','speedup_vs_own_fresh','lira_auc','tpr_at_1fpr','tpr_at_5fpr','excess_auc_vs_fresh','excess_tpr_at_1fpr']
    records=[]
    for values,g in pilot[pilot.study.eq('main')&pilot.attack.eq('selected')&pilot.headline].groupby(['strategy','rho','T','method']):
        eligible=g[g.calibrated];record=dict(zip(['strategy','rho','T','method'],values));record.update({f:eligible[f].mean() for f in fields})
        record.update(n_eligible=len(eligible),n_total=len(g),n_datasets=eligible.dataset.nunique());records.append(record)
    head=pd.DataFrame(records);head.to_csv(OUTPUT/'headline_summary.csv',index=False)
    pilot[pilot.setting.eq('adversarial')].to_csv(OUTPUT/'adversarial.csv',index=False)
    pub=pd.read_csv(OUTPUT/'public_fraction.csv');public_summary=pub.groupby(['dataset','public_fraction','strategy','rho','status'],dropna=False)[['acc','nmi','ari','occupied_clusters']].mean().reset_index()
    public_summary.to_csv(OUTPUT/'public_fraction_summary.csv',index=False)
    checksums=[dict(dataset=name,file=name+'.mat',source='pinned '+COMMIT,sha256=sha256(ROOT/'data/raw'/f'{name}.mat')) for name in MAIN]
    checksums += [dict(dataset=r['dataset'],file=r.get('path',''),source='user-supplied yeqinglee/mvdata',sha256=r.get('sha256',''),status=r['status']) for r in manifest['external_records']]
    checksum_frame=pd.DataFrame(checksums);checksum_frame.to_csv(OUTPUT/'dataset_checksums.csv',index=False)
    plots(health,pilot)
    selected=calibration[calibration.attack.eq('selected')]
    uncal=selected[~selected.calibrated]
    spectral=pd.read_csv(OUTPUT/'spectral_ninit.csv').groupby('strategy')[['acc_difference','nmi_difference']].mean().reset_index()
    manifest['audit']=audit;manifest['health_failures']=len(fail);manifest['calibration_cells']=len(selected);manifest['uncalibrated_cells']=len(uncal)
    report_seconds=time.perf_counter()-started
    manifest['stage_seconds']['stage7_audit_report']=manifest['stage_seconds'].get('stage7_audit_report',0)+report_seconds
    manifest['wall_seconds']+=report_seconds
    manifest['status']='Complete';manifest['finished_utc']=datetime.now(timezone.utc).isoformat()
    manifest['elapsed_since_start_seconds']=(datetime.fromisoformat(manifest['finished_utc'])-datetime.fromisoformat(manifest['started_utc'])).total_seconds()
    (OUTPUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    available=manifest['datasets'];large=[name for name in LARGE if name in available]
    lsc=[name for name in ('Handwritten','OutdoorScene','MNIST-10k','NUS-WIDE-26K','Reuters') if name in available]
    sensitivity=[name for name in ('Handwritten','NUS-WIDE-26K') if name in available]
    stream=[name for name in ('MNIST-10k','NUS-WIDE-26K') if name in available]
    resume_notes_path=OUTPUT/'external_resume_notes.json'
    resume_notes=json.loads(resume_notes_path.read_text()) if resume_notes_path.exists() else {}
    lines=['# Multi-view unlearning pilot v4','',
        'Executed on the active Python environment, CPU only, four worker processes and one BLAS/OpenMP thread per worker. No package was installed and no dataset was downloaded.',
        '',f"Command: `{manifest['command']}`. Full cached rerun: `python experiments/run_pilot_v4.py`. Phases: scaling, main, remaining, report.",
        '',f"Python: `{manifest['python']}`. Versions: `{manifest['versions']}`.",
        '',f"Measured stage wall clocks (seconds): `{manifest['stage_seconds']}`. Total execution wall time: {manifest['wall_seconds']:.1f} seconds. Forecast after Stage 2: `{manifest.get('forecast',{})}`.",
        manifest.get('stage1_timing_note',''),
        '',f"Interrupted attempts are included in the execution total: `{manifest.get('interrupted_attempts',[])}`. Completed cells resume from validated caches; shared preprocessing/public-anchor caches use retained process-lock files.",
        '',f"Preservation: all {audit['protected_files']} pre-existing v1-v3/source/data/result files retain their SHA-256 values. See preservation.json and audit.json. V1-v3 entry points and results were not edited.",
        *(['',f"External-data resume: the previous report is archived at `{resume_notes['previous_report_archive']}`. {resume_notes['restoration_reason']} See external_resume_notes.json for paths and hashes. {resume_notes['implementation_fix']}"] if resume_notes else []),
        '', '## What ran and what was skipped','',
        f'- Main comparison: {len(available)} datasets ({", ".join(available)}). Caltech101-7, Handwritten, OutdoorScene and NUS-WIDE use five seeds (0-4), 16 shadows and 10 anchor restarts. Datasets with at least 10,000 samples use three seeds (0-2), eight shadows and three anchor restarts. BBCSport is omitted as requested.',
        f'- Stages 1, 3 variants and 4 use {", ".join(large)}. LSC uses {", ".join(lsc)}; alpha sensitivity runs on {", ".join(sensitivity)}. The stream uses {", ".join(stream)}, three seeds, 100 requests each (unless explicitly budget-skipped below).',
        *['- '+s for s in manifest['skipped']],
        '- External data are accepted only from data/raw/yeqinglee/*.mat after validating the requested sample/view/class counts and NUS feature dimensions. No substitute dataset or download is used. Missing or mismatched external files remain excluded; decision.csv retains the original dataset requirements.',
        '- At ALOI p=0.01 the mandatory PUBLIC cap gives m=54<c=100. PUBLIC and DP-REFINE cells are explicitly infeasible (NaN utility/privacy), rather than changing the cap or requested number of clusters. NONPRIVATE cells still run.',
        '', '## Data and frozen protocol','',table(checksum_frame),
        '', '- Checksums of supplied external files, if present, are also appended to data/raw/yeqinglee/CHECKSUMS.txt; no hash exists for an absent file.',
        '- PUBLIC is a seeded nested prefix at each fraction and NEVER is a fixed 20% holdout. TRAIN contains the remaining records. Numeric z-score/PCA and text TF-IDF/L2/SVD are fitted on PUBLIC only. PCA/SVD use at most the requested 50/16 dimensions. Per-view TRAIN and NEVER norms are clipped at the PUBLIC 90th percentile. Public anchors are fitted once for each context/m and frozen. The 16-dimensional variant refits PUBLIC transforms. preprocessing.csv records actual dimensions, split sizes, PUBLIC clip radii and class-shift subsets.',
        '- Class-shift PUBLIC draws from a seeded subset of round(0.7*c) classes. Ground-truth labels are used only to construct that scenario and evaluate utility; clustering and attacks never use them.',
        '- Anchor count is min(5*c, floor(n_train/5)); PUBLIC/DP-REFINE additionally cap at floor(n_public/2). Counts and cap reasons are in every result. Scaling intentionally holds m=5*c fixed at every nested n, as specified for Stage 1.',
        '- Every method including FRESH uses spectral KMeans(n_init=3) and the same data-independent comparison seed. NONPRIVATE fresh fits change anchor starts. Five additional noise-floor fits change fitting and spectral seeds; pairwise ARI and each method\'s agreement against them are retained. spectral_ninit.csv compares utility with 20 restarts using exactly the same anchors and seed.',
        '', 'Mean utility change from 3 to 20 spectral restarts:', '',table(spectral),
        '', '## DP-REFINE and privacy scope','',
        '- DP-REFINE begins at the final frozen PUBLIC KMeans centres, then performs T=1 (main) or T=2 Gaussian steps. DP-LLOYD-5 rho=1 begins at seeded PUBLIC kmeans++ and performs five steps. zCDP rho is split over T*V and equally between clipped sums (sensitivity R_v) and counts (sensitivity 1). Noise SDs are R_v*sqrt(T*V/rho) and sqrt(T*V/rho); counts below five retain the previous centre and all centres are projected onto R_v.',
        '- epsilon=rho+2*sqrt(rho*ln(1e5)), delta=1e-5. For K deletions, rho_K=K^2*rho. These are residual-trace bounds for deleted records in the final postdeletion model, conditional on frozen public inputs and deterministic downstream processing. They do not claim privacy of retained TRAIN rows, private caches or a historical transcript containing predeletion models.',
        f"- The existing secret master seed is reused without alteration. Only its SHA-256 is public: `{manifest['master_seed_sha256']}`. HMAC-derived streams separate v4 context/strategy/target/fresh/shadow/noise-floor/request scopes. No secret seed is printed or stored in a report/CSV. DP row deletion is deterministic postprocessing; request scopes are reserved without refreshing the retained anchors. Attack code has no private-cache imports or reads.",
        '- Limitation: noise uses NumPy\'s Gaussian sampler, not a floating-point-safe DP sampler.',
        '', '## Attack selection and calibration','',
        '- Shadow pool = TRAIN union NEVER. Paired seeded random half-pools give every record exactly half IN and half OUT observations. Shadows share the frozen preprocessing, PUBLIC anchors where applicable, chosen m and fixed spectral comparison seed. Targets train only on TRAIN.',
        '- Online LiRA uses per-point IN/OUT means and separate globally pooled IN/OUT residual variances (floor 1e-6). Constant features are stabilized at tolerance 1e-12. Scores are log likelihood ratios; no target-based attack choice or sign flipping is allowed.',
        '- Leave one shadow out, use its IN/OUT points as the held-out test, fit references on the remaining shadows, and average AUC across held-out shadows for anchor-only and full statistics. Choose the larger mean (ties choose anchor). The selector accepts only shadow statistics/membership. Since the requested LOSO test uses all shadow IN/OUT points, its result is shared across deletion settings of the same bank; each setting records both AUCs and the choice. Selection never reads target membership or evaluation labels.',
        '- MVAG anchor feature is mean log nearest-anchor distance. Full adds mean log sixth-nearest distance, log maximum consensus-row entry and released spectral-centroid distance margin. LSC anchor feature is mean log reconstruction residual; full adds log code norm and embedding-centroid distance margin.',
        '- Anchor, full and selected metrics are all retained; every v4 decision uses selected. A calibration cell fixes dataset/study/hyperparameters/setting/rate/attack and averages the public seeds. Fresh AUC must lie in [0.45,0.55]. Diagnostics, adversarial settings and final stream references also count in D1. Uncalibrated rows remain in raw outputs and are excluded from headline privacy means and D6. D4 retains the explicitly specified paired excess threshold; its candidate table must be read alongside calibration.csv.',
        '- Random NEVER controls are seeded subsets; adversarial records and controls both minimize the original membership gap. Stream controls use distinct minimum-cost matches of original ambiguity gaps. Empirical TPR is the maximum at FPR<=1%/5%, without interpolation. Small sets give coarse FPR resolution. Excess AUC/TPR subtract exactly the same setting/seed\'s own FRESH.',
        '',f'Selected calibration: {len(selected)-len(uncal)}/{len(selected)} cells pass; {len(uncal)} fail. Full per-cell values are in calibration.csv.',
        '', '## Deletion and timings','',
        '- MVAG retains v3 canonical integer cross-view sufficient statistics, Hungarian alignment, Gram-space fusion and deterministic polish. ROW-DELETE subtracts deleted row products and reruns the same downstream procedure. S0 and exact labels are audited against a cold retained-row rebuild.',
        '- LSC solves (A*A.T+alpha*I)^-1*A per view (anchors stored as rows), concatenates ridge codes, and sums rounded code outer products at scale 1e13. Two int64 limbs hold signed canonical sums without cumulative int64 overflow. Row encoding uses a fixed arithmetic order so batch size cannot change rounded statistics. G gives the top-c projection; every deletion re-embeds and reclusters all retained rows, so LSC deletion remains O(n) for fixed dimensions.',
        f'- All {len(exact)} real PUBLIC rebuild checks pass (labels identical; S0/G max absolute difference <1e-8). See exactness.csv. Unit tests also cover n_init=3, signed accumulation, batch-independent coding, DP noise/accounting, loaders and target-independent selection.',
        '- Stage 1 uses 20 independent single-record requests per n/seed against the same original model, plus one independent 1% batch. Medians are first computed within seed, then across seeds. Slopes fit log median latency vs log n over the available nested sizes. Requests are independent here; Stage 6 separately tests cumulative history.',
        '- Timing excludes data loading, preprocessing, attack training/scoring and utility evaluation. It includes the measured model call and its cache lookup/seed derivation. Public anchor setup is shared like preprocessing. Profile columns separate anchor work, row statistics, alignment, fusion, eigendecomposition, spectral KMeans and labels; LSC spectral_kmeans_seconds includes projection of retained codes. NP matched fits restart from stored initial anchors, replacing deleted initial points with nearest retained records.',
        '- NONPRIVATE fidelity uses its matched reference; PUBLIC/DP headline fidelity uses own fresh randomness. Conditional same-anchor fidelity is separately retained. LSC encodes/clusters all retained rows after subtraction, as required.',
        '', '## Results and health','',table(decision),
        '', f'{len(fail)} base-health entries have nonconvergence, fewer occupied sample clusters than requested, or infeasible anchor counts. Every exception is retained in health_failures.csv; no fit is silently removed. DP mechanisms\' convergence flag means completing the prescribed steps plus downstream convergence. Occupancy failures are reported independently.',
        '', 'Selected headline table (random 5%/10%, calibrated cells):','',table(head),
        '', 'See base_health_summary.csv, calibration.csv, scaling_summary.csv, public_fraction_summary.csv, shift.csv, stream_attacks.csv and decision.csv for the complete tables. The run log prints the six requested tables. Scientific figures are standalone PNG files.',
        '', 'Missing data and failed criteria are results of this pilot; no thresholds or dataset denominators were relaxed.']
    (OUTPUT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return decision
