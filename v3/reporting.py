from pathlib import Path
import json
import numpy as np
import pandas as pd
from .protocol import OUTPUT,SMALL,SPECS
from .anchors import epsilon
from .graph import STATS_VERSION

KEYS=['dataset','strategy','rho','g_scale','n_anchors','attack']

def collect(output=OUTPUT):
    output=Path(output); mappings={'pilot_rows.csv':'pilot_results.csv','profile_rows.csv':'profile.csv','locality_rows.csv':'locality.csv','health_rows.csv':'base_health.csv','fit_rows.csv':'fit_diagnostics.csv'}
    frames={}
    for pattern,destination in mappings.items():
        parts=[]
        for path in sorted((output/'jobs').glob('*/'+pattern)):
            version=path.parent/'work_version.json'
            if not version.exists() or json.loads(version.read_text()).get('stats_version')!=STATS_VERSION:continue
            try:parts.append(pd.read_csv(path))
            except (pd.errors.EmptyDataError,pd.errors.ParserError):continue
        if parts:
            frame=pd.concat(parts,ignore_index=True); frames[destination]=frame
    if 'pilot_results.csv' not in frames:return frames
    pilot=frames['pilot_results.csv']; fresh=pilot[(pilot.method=='FRESH-RETRAIN') & pilot.headline]
    records=[]
    for values,group in fresh.groupby(KEYS,dropna=False):
        record=dict(zip(KEYS,values)); expected=5 if record['dataset'] in SMALL else 3
        ready=group.seed.nunique()==expected and len(group)==expected*2
        mean=float(group.lira_auc.mean()); passed=ready and abs(mean-.5)<=.05+1e-12
        records.append(dict(**record,fresh_auc=mean,fresh_tpr_at_1fpr=group.tpr_at_1fpr.mean(),n_seeds=group.seed.nunique(),n_cells=len(group),
                            calibrated=passed,calibration_status='calibrated' if passed else 'uncalibrated' if ready else 'pending'))
    calibration=pd.DataFrame(records)
    calibration.to_csv(output/'calibration.csv',index=False)
    status=calibration[KEYS+['calibrated','calibration_status']]
    for name,frame in frames.items():
        if 'calibrated' in frame:frame=frame.drop(columns=['calibrated'])
        if 'calibration_status' in frame:frame=frame.drop(columns=['calibration_status'])
        if 'attack' in frame:
            frame=frame.merge(status,on=KEYS,how='left')
        else:
            full=status[status.attack=='full'].drop(columns='attack')
            frame=frame.merge(full,on=[k for k in KEYS if k!='attack'],how='left')
            anchor=status[status.attack=='anchor'].drop(columns=['attack','calibrated']).rename(columns={'calibration_status':'anchor_calibration_status'})
            frame=frame.merge(anchor,on=[k for k in KEYS if k!='attack'],how='left')
        frame['calibrated']=frame.calibrated.eq(True)
        frame['calibration_status']=frame.calibration_status.fillna('pending')
        frame.to_csv(output/name,index=False); frames[name]=frame
    return frames

def headline(frame):
    subset=frame[frame.headline & frame.attack.eq('full')]
    fields=['fidelity','fidelity_ari_matched','fidelity_ari','noise_floor_ari','fidelity_vs_noise','speedup_vs_np_matched','speedup_vs_own_fresh',
            'lira_auc','tpr_at_1fpr','tpr_at_5fpr','excess_auc_vs_fresh','excess_tpr_at_1fpr','trigger_rate']
    records=[]
    for values,g in subset.groupby(['strategy','rho','g_scale','method']):
        eligible=g[g.calibrated]; row=dict(zip(['strategy','rho','g_scale','method'],values))
        row.update({field:eligible[field].mean() for field in fields})
        row.update(n_eligible=len(eligible),n_total=len(g),n_datasets=eligible.dataset.nunique(),
                   calibration_status='calibrated subset' if len(eligible) else 'uncalibrated')
        records.append(row)
    return pd.DataFrame(records)

def table(frame,columns=None):
    if columns:frame=frame[columns]
    def value(x):
        if pd.isna(x):return '—'
        return f'{x:.4f}' if isinstance(x,(float,np.floating)) else str(x)
    return '\n'.join(['| '+' | '.join(frame.columns)+' |','| '+' | '.join(['---']*len(frame.columns))+' |',
                      *['| '+' | '.join(value(x) for x in row)+' |' for row in frame.itertuples(index=False,name=None)]])

def summaries(frames,output=OUTPUT):
    if not frames:return
    frame=frames['pilot_results.csv']; health=frames['base_health.csv']
    means=health.groupby(['dataset','strategy','rho','g_scale','calibration_status','anchor_calibration_status'],dropna=False)[['acc','nmi','ari','occupied_clusters','effective_clusters','max_membership','converged']].mean().reset_index()
    means.to_csv(output/'base_health_summary.csv',index=False)
    head=headline(frame); head.to_csv(output/'headline_summary.csv',index=False)
    return means,head

def report(manifest,output=OUTPUT):
    output=Path(output); frames=collect(output)
    if not frames:
        (output/'run_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');return
    health,head=summaries(frames,output); calibration=pd.read_csv(output/'calibration.csv')
    failures=frames['base_health.csv']
    failures=failures[(~failures.converged.astype(bool)) | (failures.apply(lambda r:r.occupied_clusters<SPECS[r.dataset][2],axis=1))]
    failures.to_csv(output/'health_failures.csv',index=False)
    lines=['# Multi-view unlearning pilot v3','',f"Status: {manifest.get('status','running')}",'',
        f"Command: `{manifest.get('command','python experiments/run_pilot_v3.py')}`",'',
        f"Python `{manifest.get('python','')}`; versions `{manifest.get('versions',{})}`. CPU only; four workers, one BLAS/OpenMP thread per worker.",'',
        f"Stage wall clocks (seconds): `{manifest.get('stage_seconds',{})}`; total timed execution: {manifest.get('wall_seconds',0):.3f} seconds.",'',
        f"Initial numerical-debug attempt (archived, not included in result tables): `{manifest.get('initial_attempt_stage_seconds',{})}` seconds. Its runtime is included in the accumulated wall clock; table/plot regeneration occurs outside model timers.",'',
        f"Private master seed SHA-256 only: `{manifest.get('master_seed_sha256','')}`. The seed is stored only in ignored private/master_seed.bin. Neither reports/CSVs nor attack code contain or read the secret. Training derives separate private HMAC-SHA256 streams for target, fresh, shadow, noise-floor and deletion-request scopes.",'',
        'Limitation: the noise uses NumPy\'s Gaussian sampler, not a floating-point-safe DP sampler.','',
        '## Protocol','',
        '- Seeded, label-ignorant PUBLIC/TRAIN/NEVER splits are 20/60/20 percent (integer remainders go to NEVER). All z-score/TF-IDF and PCA/SVD fitting uses PUBLIC only. Dimensions above 50 use PCA(50); BBCSport uses TF-IDF/L2 then SVD(50). Radius is PUBLIC\'s 90th percentile norm; TRAIN and NEVER are clipped to it. PUBLIC anchor data itself is not clipped. Labels enter only evaluation; c comes from pinned dataset metadata.',
        '- Main m=min(5c,floor(n_train/5)) is declared from metadata before feature fitting. It is fixed in deletions and shadows. The five small datasets use five seeds, 16 balanced-half shadows and ten anchor restarts; MNIST-10k and ALOI use three seeds, eight shadows and three anchor restarts.',
        '- PUBLIC anchors are fitted once per dataset/seed on PUBLIC and frozen. Every method, FRESH included, uses the same spectral seed within a comparison. Private fits use fresh starts, Gaussian streams or grid offsets. Five independent noise-floor fits change fitting and spectral seeds; frozen PUBLIC anchors/preprocessing remain fixed protocol inputs. Pairwise noise-floor ARI and each method\'s mean agreement with those five fits are retained.',
        '- Gaussian DP-Lloyd runs five iterations with add/remove sensitivity R_v for the concatenated per-anchor sums and 1 for counts. Each view/iteration spends rho/(5V), split equally across sum and count mechanisms. Counts below 5 retain the old centre; all centres are projected onto R_v. epsilon=rho+2*sqrt(rho*ln(1e5)). For K deleted records, the anchor residual-trace bound uses rho_K=K^2*rho. This is not a DP claim for remaining training points, nor for historical models/entire stream transcripts that still contained subsequently deleted points.',
        '- DP and Q intentionally use five anchor iterations rather than an anchor-stationarity test; their converged flag describes completion of that prescribed mechanism and downstream convergence. NONPRIVATE flags additionally check its anchor Lloyd convergence. Occupied-cluster shortfalls are reported separately. The inherited 1%-effective-cluster count is descriptive and cannot be treated as a full-occupancy criterion for ALOI\'s 100 classes.',
        '- Q uses five Lloyd updates from PUBLIC initialisation and a shared per-coordinate uniform grid offset per view/iteration. Its fixed-grid deletion is exact by subtracting stored sums/counts up to the first changed quantised centre, then continuing on retained data with the same offsets. Fresh Q uses new offsets. Trigger rate counts deletion requests (batch requests in the pilot, single records in the stream). This implements the specified quantised baseline; it is not a reproduction of every theorem/engineering detail in Ginart et al.',
        '- Cross-view anchor indices are aligned by retained assignment overlap/Hungarian matching. Sparse per-view rows and cached Bv.T@Bu matrices permit exact deleted-row subtraction. Alignment is rerun, fusion is warm-started, and S0 is assembled from the cross-view matrices. Thus a weight change need not reconstruct every row or scan n*m*m work.',
        '- Fusion optimises the smoothed robust graph-disagreement objective on a V-by-V Gram matrix, using weight tolerance 1e-11 and smoothing trace(Gram)*1e-10. S0 and labels are tested against from-scratch rebuilding. Floating-point exactness means the stated 1e-8/1e-6 numerical tolerances, not bitwise identity of every floating value.',
        '- Canonical sufficient statistics round each sparse rank-one product to units of 1e-13 and sum/subtract in int64. This makes rebuilt and downdated cross matrices identical despite non-associative floating addition. The per-entry error is bounded by 0.5e-13*n, below 1e-8 for every dataset. A small deterministic Gram-space polish makes fusion independent of warm-start stopping history. The first floating-statistic attempt exposed degenerate-eigenspace label differences and is preserved in attempts/floating_cross_v1; only the corrected version enters results.',
        '- Spectral clustering uses the top c normalised-adjacency eigenvectors and spectral KMeans(n_init=20). Labels use weighted anchor votes as in v2. Both training and query rows also use the same normalised b@anchor-eigenvector embedding for the released spectral-margin statistic.',
        '- Nonprivate fidelity uses matched initialisation (deleted initial points replaced by nearest retained points); Q fidelity uses the original PUBLIC initialisation/offsets. PUBLIC/DP headline fidelity follows the requested comparison to own fresh retraining. Conditional same-anchor fidelity is retained separately. Every strategy\'s privacy reference is its own FRESH with new data-touching randomness. Full v2 columns remain present; fuzzy-only errors are blank for graph models.',
        '- Profiles separate anchor fitting, alignment, row/cross-statistic construction, fusion/iteration count, eigendecomposition, spectral KMeans and label assignment. Timers exclude loading, preprocessing, shadow calibration, and attacks; seed/cache operations and model copying are included in the measured method call. Public anchor setup is cached and shared like preprocessing.','',
        '## Attack and calibration','',
        '- The shadow pool is TRAIN union NEVER, paired random halves so every point is IN in exactly half. Spectral seeds follow the fixed comparison seed. Per-point IN/OUT means and globally pooled per-feature IN/OUT residual variances use the v2 fixed-variance LiRA rule (minimum variance 1e-6). Numerically constant features are treated as exactly constant to avoid artificial round-off evidence.',
        '- Anchor attack uses mean_v log nearest-anchor distance. Full attack adds mean_v log sixth-nearest distance, log largest consensus-row entry, and the second-minus-first distance to released spectral centroids after the common sample embedding. Scores sum feature log-likelihood ratios; no post-hoc AUC sign reversal is made.',
        '- Main calibration averages own-FRESH AUC over all seeds and random 5%/10% cells for each dataset/strategy/hyperparameter/attack. Passing is abs(mean-.5)<=.05. Pending or failing cells are marked in all applicable tables; failing cells remain in raw outputs but are excluded from every headline mean. Calibration failure is a reported result, not a reason to stop.',
        '- Random controls are seeded NEVER subsets. Adversarial deletion and controls use the same smallest top-two membership-gap rule. TPR is the maximum empirical ROC TPR at FPR <=1%/5%, without interpolation. Small control groups have coarse FPR resolution. Paired excess AUC/TPR subtract the exact same setting/seed\'s own-FRESH value.','',
        '## Base health','',table(health),'','## Calibration','',table(calibration),'',
        '## Headline (FULL attack; random 5%/10%; calibrated cells only)','',table(head),'',
        '## Reductions, skips and health failures','',
        *['- '+x for x in manifest.get('skipped',[])],
        f'- Health exceptions: {len(failures)} fits with nonconvergence or fewer occupied sample clusters than c. Every row is in health_failures.csv; all base fits remain in base_health.csv.',
        f"- Runtime forecast: `{manifest.get('forecast',{})}`",'',
        'Only the pinned dataset repository was used for network access. No package was installed. V1/v2 preservation is checked against preservation.json, including all existing result/cache files.']
    if len(failures):lines+=['','## Individual base-health exceptions','',table(failures,['dataset','seed','strategy','rho','g_scale','occupied_clusters','converged','calibration_status'])]
    lines+=['',f"Fit records with converged=False: {manifest.get('failed_fit_records','see fit_failures.csv')}. The exact records are retained in fit_failures.csv; bounded L=1 updates are intentionally included rather than silently marked converged.",'']
    lines+=['','The DP accounting applies to the specified released model, not to the research diagnostics, true-label utility evaluations, private caches, or wall-clock side channels.']
    if manifest.get('verified_dataset_checksums'):
        lines+=['','## Verified dataset provenance','',f'Pinned source commit: `{manifest.get("dataset_commit","")}`.',
                *[f'- {name}: `{digest}`' for name,digest in manifest['verified_dataset_checksums'].items()]]
    for name in ('SCALING.md','STREAM.md','CAPACITY.md'):
        if (output/name).exists():lines+=['',(output/name).read_text(encoding='utf-8')]
    if (output/'decision.csv').exists():lines+=['','## Decision', '',table(pd.read_csv(output/'decision.csv'))]
    (output/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (output/'run_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return frames
