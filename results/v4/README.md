# Multi-view unlearning pilot v4

Executed on the active Python environment, CPU only, four worker processes and one BLAS/OpenMP thread per worker. No package was installed and no dataset was downloaded.

Command: `C:\Users\Kumail\AppData\Local\Programs\Python\Python311\python.exe experiments/run_pilot_v4.py --phase all`. Full cached rerun: `python experiments/run_pilot_v4.py`. Phases: scaling, main, remaining, report.

Python: `C:\Users\Kumail\AppData\Local\Programs\Python\Python311\python.exe`. Versions: `{'numpy': '1.26.4', 'scipy': '1.16.3', 'sklearn': '1.7.2', 'pandas': '2.3.3', 'matplotlib': '3.10.7', 'h5py': '3.15.1', 'pytest': '9.1.1'}`.

Measured stage wall clocks (seconds): `{'stage2_main': 518.5060030999593, 'stage1_scaling': 387.55759078636765, 'stage3_variants': 310.0369258997962, 'stage4_public': 333.82552361069247, 'stage0_validation': 8.188794099725783, 'stage5_lsc': 541.9769592001103, 'stage6_stream': 30.222812100080773, 'stage7_audit_report': 56.091875799931586}`. Total execution wall time: 2189.8 seconds. Forecast after Stage 2: `{'projected_total_seconds': 3116.0826055472717, 'budget_seconds': 28800, 'remaining_seconds': 1296.2650077498984, 'basis': '2.5 times measured Stage 2, conservative allowance for variants, public studies, LSC and streams'}`.
Recovered from scaling log creation/final-write timestamps after a newly added test failed; corrected test passed before Stage 2.

Interrupted attempts are included in the execution total: `[{'log': 'remaining_run.log', 'seconds': 294.4722340106964, 'reason': 'Concurrent context cache read during write; fixed with retained per-cache process locks, 69 tests pass'}]`. Completed cells resume from validated caches; shared preprocessing/public-anchor caches use retained process-lock files.

Preservation: all 1949 pre-existing v1-v3/source/data/result files retain their SHA-256 values. See preservation.json and audit.json. V1-v3 entry points and results were not edited.

External-data resume: the previous report is archived at `history/20261204T032219Z_before_external_resume`. Two protected original paths were absent. The supplied files matched their recorded SHA-256 hashes and were copied back without changing the supplied files. See external_resume_notes.json for paths and hashes. Sparse Reuters preprocessing uses shape[0] rather than len(). A PUBLIC-only sparse TF-IDF/SVD regression test passes; dense preprocessing and completed cells are unchanged.

## What ran and what was skipped

- Main comparison: 7 datasets (Caltech101-7, Handwritten, OutdoorScene, NUS-WIDE, MNIST-10k, ALOI, Reuters). Caltech101-7, Handwritten, OutdoorScene and NUS-WIDE use five seeds (0-4), 16 shadows and 10 anchor restarts. Datasets with at least 10,000 samples use three seeds (0-2), eight shadows and three anchor restarts. BBCSport is omitted as requested.
- Stages 1, 3 variants and 4 use Reuters, MNIST-10k, ALOI. LSC uses Handwritten, OutdoorScene, MNIST-10k, Reuters; alpha sensitivity runs on Handwritten. The stream uses MNIST-10k, three seeds, 100 requests each (unless explicitly budget-skipped below).
- NUS-WIDE-26K: skipped_invalid: Expected N/V/classes=26315/5/31; got 30000/5/31
- External data are accepted only from data/raw/yeqinglee/*.mat after validating the requested sample/view/class counts and NUS feature dimensions. No substitute dataset or download is used. Missing or mismatched external files remain excluded; decision.csv retains the original dataset requirements.
- At ALOI p=0.01 the mandatory PUBLIC cap gives m=54<c=100. PUBLIC and DP-REFINE cells are explicitly infeasible (NaN utility/privacy), rather than changing the cap or requested number of clusters. NONPRIVATE cells still run.

## Data and frozen protocol

| dataset | file | source | sha256 | status |
| --- | --- | --- | --- | --- |
| Caltech101-7 | Caltech101-7.mat | pinned 03ead31e6538322e4e0701c3c28a01595c1a015d | 47ad154415474857dcc9ab9a03b507705cd96f821c5c889e7fa576e505cea78e | — |
| Handwritten | Handwritten.mat | pinned 03ead31e6538322e4e0701c3c28a01595c1a015d | 6092a69891afa22785bffd5a4348f52d49a764aa5d40751ec2c4dc0f6ed48a44 | — |
| OutdoorScene | OutdoorScene.mat | pinned 03ead31e6538322e4e0701c3c28a01595c1a015d | dbe0406747008da96b88e9c3bfda166369acd883c92d93704ac1c458ab3b0498 | — |
| NUS-WIDE | NUS-WIDE.mat | pinned 03ead31e6538322e4e0701c3c28a01595c1a015d | f1171f38374ea3645975de25ebc4b71f077a4365270906d6aadfc76118b7cf84 | — |
| MNIST-10k | MNIST-10k.mat | pinned 03ead31e6538322e4e0701c3c28a01595c1a015d | 57b9fc39779df618a62ad0d0000c765630a9a655d97bc54ac91624e3108fa177 | — |
| ALOI | ALOI.mat | pinned 03ead31e6538322e4e0701c3c28a01595c1a015d | 881eadc282966c16bb3b6b4cd795f851301fe78d5a8cda16d72e0808703ea105 | — |
| Reuters | D:\MAS_genAI\mvunlearn\data\raw\yeqinglee\Reuters.mat | user-supplied yeqinglee/mvdata | 2d162578af29b0506bcc23999cb37e2dfd04fe7fd2815ab4ceaa99f696c63aff | valid |
| NUS-WIDE-26K | D:\MAS_genAI\mvunlearn\data\raw\yeqinglee\NUSWIDEOBJ.mat | user-supplied yeqinglee/mvdata | b26af5c76f42df42bc45a8b7f7f4387f73f7ce4a8349ead80427b05a3ee9ac88 | skipped_invalid |

- Checksums of supplied external files, if present, are also appended to data/raw/yeqinglee/CHECKSUMS.txt; no hash exists for an absent file.
- PUBLIC is a seeded nested prefix at each fraction and NEVER is a fixed 20% holdout. TRAIN contains the remaining records. Numeric z-score/PCA and text TF-IDF/L2/SVD are fitted on PUBLIC only. PCA/SVD use at most the requested 50/16 dimensions. Per-view TRAIN and NEVER norms are clipped at the PUBLIC 90th percentile. Public anchors are fitted once for each context/m and frozen. The 16-dimensional variant refits PUBLIC transforms. preprocessing.csv records actual dimensions, split sizes, PUBLIC clip radii and class-shift subsets.
- Class-shift PUBLIC draws from a seeded subset of round(0.7*c) classes. Ground-truth labels are used only to construct that scenario and evaluate utility; clustering and attacks never use them.
- Anchor count is min(5*c, floor(n_train/5)); PUBLIC/DP-REFINE additionally cap at floor(n_public/2). Counts and cap reasons are in every result. Scaling intentionally holds m=5*c fixed at every nested n, as specified for Stage 1.
- Every method including FRESH uses spectral KMeans(n_init=3) and the same data-independent comparison seed. NONPRIVATE fresh fits change anchor starts. Five additional noise-floor fits change fitting and spectral seeds; pairwise ARI and each method's agreement against them are retained. spectral_ninit.csv compares utility with 20 restarts using exactly the same anchors and seed.

Mean utility change from 3 to 20 spectral restarts:

| strategy | acc_difference | nmi_difference |
| --- | --- | --- |
| NONPRIVATE | -0.0007 | 0.0025 |
| PUBLIC | 0.0025 | 0.0050 |

## DP-REFINE and privacy scope

- DP-REFINE begins at the final frozen PUBLIC KMeans centres, then performs T=1 (main) or T=2 Gaussian steps. DP-LLOYD-5 rho=1 begins at seeded PUBLIC kmeans++ and performs five steps. zCDP rho is split over T*V and equally between clipped sums (sensitivity R_v) and counts (sensitivity 1). Noise SDs are R_v*sqrt(T*V/rho) and sqrt(T*V/rho); counts below five retain the previous centre and all centres are projected onto R_v.
- epsilon=rho+2*sqrt(rho*ln(1e5)), delta=1e-5. For K deletions, rho_K=K^2*rho. These are residual-trace bounds for deleted records in the final postdeletion model, conditional on frozen public inputs and deterministic downstream processing. They do not claim privacy of retained TRAIN rows, private caches or a historical transcript containing predeletion models.
- The existing secret master seed is reused without alteration. Only its SHA-256 is public: `b5907c947b4cab65fdea0f4b7c8946dc61d13e0aef6e7395ec2d09bea97b8fcb`. HMAC-derived streams separate v4 context/strategy/target/fresh/shadow/noise-floor/request scopes. No secret seed is printed or stored in a report/CSV. DP row deletion is deterministic postprocessing; request scopes are reserved without refreshing the retained anchors. Attack code has no private-cache imports or reads.
- Limitation: noise uses NumPy's Gaussian sampler, not a floating-point-safe DP sampler.

## Attack selection and calibration

- Shadow pool = TRAIN union NEVER. Paired seeded random half-pools give every record exactly half IN and half OUT observations. Shadows share the frozen preprocessing, PUBLIC anchors where applicable, chosen m and fixed spectral comparison seed. Targets train only on TRAIN.
- Online LiRA uses per-point IN/OUT means and separate globally pooled IN/OUT residual variances (floor 1e-6). Constant features are stabilized at tolerance 1e-12. Scores are log likelihood ratios; no target-based attack choice or sign flipping is allowed.
- Leave one shadow out, use its IN/OUT points as the held-out test, fit references on the remaining shadows, and average AUC across held-out shadows for anchor-only and full statistics. Choose the larger mean (ties choose anchor). The selector accepts only shadow statistics/membership. Since the requested LOSO test uses all shadow IN/OUT points, its result is shared across deletion settings of the same bank; each setting records both AUCs and the choice. Selection never reads target membership or evaluation labels.
- MVAG anchor feature is mean log nearest-anchor distance. Full adds mean log sixth-nearest distance, log maximum consensus-row entry and released spectral-centroid distance margin. LSC anchor feature is mean log reconstruction residual; full adds log code norm and embedding-centroid distance margin.
- Anchor, full and selected metrics are all retained; every v4 decision uses selected. A calibration cell fixes dataset/study/hyperparameters/setting/rate/attack and averages the public seeds. Fresh AUC must lie in [0.45,0.55]. Diagnostics, adversarial settings and final stream references also count in D1. Uncalibrated rows remain in raw outputs and are excluded from headline privacy means and D6. D4 retains the explicitly specified paired excess threshold; its candidate table must be read alongside calibration.csv.
- Random NEVER controls are seeded subsets; adversarial records and controls both minimize the original membership gap. Stream controls use distinct minimum-cost matches of original ambiguity gaps. Empirical TPR is the maximum at FPR<=1%/5%, without interpolation. Small sets give coarse FPR resolution. Excess AUC/TPR subtract exactly the same setting/seed's own FRESH.

Selected calibration: 341/356 cells pass; 15 fail. Full per-cell values are in calibration.csv.

## Deletion and timings

- MVAG retains v3 canonical integer cross-view sufficient statistics, Hungarian alignment, Gram-space fusion and deterministic polish. ROW-DELETE subtracts deleted row products and reruns the same downstream procedure. S0 and exact labels are audited against a cold retained-row rebuild.
- LSC solves (A*A.T+alpha*I)^-1*A per view (anchors stored as rows), concatenates ridge codes, and sums rounded code outer products at scale 1e13. Two int64 limbs hold signed canonical sums without cumulative int64 overflow. Row encoding uses a fixed arithmetic order so batch size cannot change rounded statistics. G gives the top-c projection; every deletion re-embeds and reclusters all retained rows, so LSC deletion remains O(n) for fixed dimensions.
- All 115 real PUBLIC rebuild checks pass (labels identical; S0/G max absolute difference <1e-8). See exactness.csv. Unit tests also cover n_init=3, signed accumulation, batch-independent coding, DP noise/accounting, loaders and target-independent selection.
- Stage 1 uses 20 independent single-record requests per n/seed against the same original model, plus one independent 1% batch. Medians are first computed within seed, then across seeds. Slopes fit log median latency vs log n over the available nested sizes. Requests are independent here; Stage 6 separately tests cumulative history.
- Timing excludes data loading, preprocessing, attack training/scoring and utility evaluation. It includes the measured model call and its cache lookup/seed derivation. Public anchor setup is shared like preprocessing. Profile columns separate anchor work, row statistics, alignment, fusion, eigendecomposition, spectral KMeans and labels; LSC spectral_kmeans_seconds includes projection of retained codes. NP matched fits restart from stored initial anchors, replacing deleted initial points with nearest retained records.
- NONPRIVATE fidelity uses its matched reference; PUBLIC/DP headline fidelity uses own fresh randomness. Conditional same-anchor fidelity is separately retained. LSC encodes/clusters all retained rows after subtraction, as required.

## Results and health

| criterion | passed | status | observed | threshold | notes |
| --- | --- | --- | --- | --- | --- |
| D1 | False | fail | 341/356 cells (95.787%); max failures/dataset=4 | >=95% own-FRESH selected AUC in [0.45,0.55]; <=2 failures per dataset | Cells average public seeds for each study/hyperparameter/setting/rate. All settings, including diagnostics, are retained. |
| D2 | False | fail | NUS-WIDE-26K: unavailable (Expected N/V/classes=26315/5/31; got 30000/5/31); Reuters: row slope=0.4866, matched slope=1.1731, ratios=39.24/104.08 | Both named datasets: row slope<=0.2; matched>=0.7; full speedups>=10x/30x | MNIST/ALOI measurements are descriptive and cannot replace the two named datasets. Any observed threshold failure makes D2 fail even if the other dataset is unavailable. |
| D3 | False | fail | 1/4 datasets; NUS-WIDE-26K: unavailable (Expected N/V/classes=26315/5/31; got 30000/5/31); Reuters: ACC loss=0.0276; MNIST-10k: ACC loss=0.0917; ALOI: ACC loss=0.0857 | PUBLIC ACC loss<=0.03 at p=.05 on >=3 of 4 |  |
| D4 | False | incomplete | 1/4 qualifying datasets: ['MNIST-10k'] | rho<=1, gain>=.03 at p=.01 or class shift; paired ROW excess AUC<=.02 | Infeasible PUBLIC anchor cells cannot establish an ACC gain. See dp_value.csv for every candidate. |
| D5 | False | incomplete | 26/26 real-data exact rebuild checks; macro ACC loss=-0.047031 | Exact LSC tests pass; PUBLIC-LSC macro ACC loss<=.03 | 4/5 requested LSC datasets available; full macro is incomplete if any are missing. Utility averages seed base fits, then datasets, as in v3. |
| D6 | True | pass | 5/8 datasets; ALOI: NO=0.078447, FRESH=0.014146, ratio=5.545; Caltech101-7: NO=0.117045, FRESH=0.012500, ratio=9.364; Handwritten: NO=0.094167, FRESH=0.020000, ratio=4.708; MNIST-10k: NO=0.018333, FRESH=0.020000, ratio=0.917; NUS-WIDE: NO=0.119444, FRESH=0.018750, ratio=6.370; OutdoorScene: NO=0.052044, FRESH=0.011142, ratio=4.671; Reuters: NO=0.011107, FRESH=0.010959, ratio=1.013 | NO selected TPR@1% >=3x own FRESH on >=5 of 8 main datasets | Calibrated headline cells only; both-zero TPR is not evidence. Missing datasets never shrink the denominator. |

150 base-health entries have nonconvergence, fewer occupied sample clusters than requested, or infeasible anchor counts. Every exception is retained in health_failures.csv; no fit is silently removed. DP mechanisms' convergence flag means completing the prescribed steps plus downstream convergence. Occupancy failures are reported independently.

Selected headline table (random 5%/10%, calibrated cells):

| strategy | rho | T | method | acc | nmi | ari | fidelity | fidelity_ari_matched | fidelity_ari | noise_floor_ari | fidelity_vs_noise | speedup_vs_np_matched | speedup_vs_own_fresh | lira_auc | tpr_at_1fpr | tpr_at_5fpr | excess_auc_vs_fresh | excess_tpr_at_1fpr | n_eligible | n_total | n_datasets |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DP-LLOYD-5 | 1.0000 | 5 | FRESH-RETRAIN | 0.4313 | 0.3677 | 0.2601 | 1.0000 | 0.4036 | 1.0000 | 0.3900 | 0.4100 | 0.5855 | 1.0000 | 0.4975 | 0.0157 | 0.0594 | 0.0000 | 0.0000 | 58 | 58 | 7 |
| DP-LLOYD-5 | 1.0000 | 5 | NO-UNLEARN | 0.4203 | 0.3512 | 0.2372 | 0.4017 | 0.6637 | 0.4017 | 0.3900 | 0.3988 | 695.1480 | 1276.5010 | 0.5049 | 0.0165 | 0.0679 | 0.0074 | 0.0007 | 58 | 58 | 7 |
| DP-LLOYD-5 | 1.0000 | 5 | ROW-DELETE | 0.4225 | 0.3558 | 0.2418 | 0.4036 | 1.0000 | 0.4036 | 0.3900 | 0.4051 | 12.5337 | 20.8334 | 0.5065 | 0.0160 | 0.0677 | 0.0089 | 0.0002 | 58 | 58 | 7 |
| DP-REFINE | 0.2500 | 1 | FRESH-RETRAIN | 0.4911 | 0.4350 | 0.3003 | 1.0000 | 0.4729 | 1.0000 | 0.4837 | 0.4881 | 1.6182 | 1.0000 | 0.5002 | 0.0157 | 0.0515 | 0.0000 | 0.0000 | 58 | 58 | 7 |
| DP-REFINE | 0.2500 | 1 | NO-UNLEARN | 0.4886 | 0.4342 | 0.2936 | 0.4804 | 0.7017 | 0.4804 | 0.4837 | 0.4808 | 694.9723 | 452.9104 | 0.4955 | 0.0181 | 0.0657 | -0.0047 | 0.0024 | 58 | 58 | 7 |
| DP-REFINE | 0.2500 | 1 | ROW-DELETE | 0.4862 | 0.4288 | 0.2898 | 0.4729 | 1.0000 | 0.4729 | 0.4837 | 0.4802 | 12.4705 | 7.3451 | 0.4932 | 0.0160 | 0.0634 | -0.0070 | 0.0003 | 58 | 58 | 7 |
| DP-REFINE | 1.0000 | 1 | FRESH-RETRAIN | 0.5246 | 0.4855 | 0.3487 | 1.0000 | 0.5704 | 1.0000 | 0.5607 | 0.5599 | 1.6472 | 1.0000 | 0.4957 | 0.0131 | 0.0537 | 0.0000 | 0.0000 | 58 | 58 | 7 |
| DP-REFINE | 1.0000 | 1 | NO-UNLEARN | 0.5332 | 0.4861 | 0.3536 | 0.5673 | 0.7085 | 0.5673 | 0.5607 | 0.5635 | 687.3010 | 437.3985 | 0.5084 | 0.0161 | 0.0703 | 0.0127 | 0.0030 | 58 | 58 | 7 |
| DP-REFINE | 1.0000 | 1 | ROW-DELETE | 0.5413 | 0.4882 | 0.3592 | 0.5704 | 1.0000 | 0.5704 | 0.5607 | 0.5672 | 12.0876 | 6.9829 | 0.5063 | 0.0168 | 0.0710 | 0.0107 | 0.0037 | 58 | 58 | 7 |
| DP-REFINE | 4.0000 | 1 | FRESH-RETRAIN | 0.5662 | 0.5135 | 0.3759 | 1.0000 | 0.6301 | 1.0000 | 0.6242 | 0.6299 | 1.6242 | 1.0000 | 0.5021 | 0.0120 | 0.0525 | 0.0000 | 0.0000 | 53 | 58 | 7 |
| DP-REFINE | 4.0000 | 1 | NO-UNLEARN | 0.5619 | 0.5103 | 0.3693 | 0.6161 | 0.6690 | 0.6161 | 0.6242 | 0.6082 | 685.0689 | 439.5011 | 0.5393 | 0.0197 | 0.0746 | 0.0372 | 0.0076 | 53 | 58 | 7 |
| DP-REFINE | 4.0000 | 1 | ROW-DELETE | 0.5647 | 0.5107 | 0.3710 | 0.6301 | 1.0000 | 0.6301 | 0.6242 | 0.6172 | 12.9622 | 7.5321 | 0.5389 | 0.0201 | 0.0748 | 0.0368 | 0.0080 | 53 | 58 | 7 |
| NONPRIVATE | 0.0000 | 1 | ANCHOR-DOWNDATE | 0.5834 | 0.5312 | 0.4244 | 0.6683 | 0.6683 | 0.6137 | 0.6179 | 0.6115 | 1.9287 | 12.8204 | 0.5686 | 0.0283 | 0.1005 | 0.0697 | 0.0129 | 58 | 58 | 7 |
| NONPRIVATE | 0.0000 | 1 | FRESH-RETRAIN | 0.5890 | 0.5385 | 0.4307 | 0.6167 | 0.6167 | 1.0000 | 0.6179 | 0.6217 | 0.1967 | 1.0000 | 0.4989 | 0.0154 | 0.0545 | 0.0000 | 0.0000 | 58 | 58 | 7 |
| NONPRIVATE | 0.0000 | 1 | GRAPH-DOWNDATE | 0.5904 | 0.5392 | 0.4363 | 0.6606 | 0.6606 | 0.6170 | 0.6179 | 0.6101 | 11.5395 | 62.8321 | 0.6984 | 0.0772 | 0.2367 | 0.1995 | 0.0618 | 58 | 58 | 7 |
| NONPRIVATE | 0.0000 | 1 | MATCHED-RETRAIN | 0.5862 | 0.5335 | 0.4275 | 1.0000 | 1.0000 | 0.6167 | 0.6179 | 0.6106 | 1.0000 | 7.1350 | 0.5251 | 0.0174 | 0.0674 | 0.0262 | 0.0020 | 58 | 58 | 7 |
| NONPRIVATE | 0.0000 | 1 | NO-UNLEARN | 0.5980 | 0.5370 | 0.4388 | 0.6718 | 0.6718 | 0.6175 | 0.6179 | 0.6169 | 490.4582 | 3323.3196 | 0.6985 | 0.0771 | 0.2369 | 0.1996 | 0.0617 | 58 | 58 | 7 |
| NONPRIVATE | 0.0000 | 1 | WARM-START | 0.5850 | 0.5344 | 0.4274 | 0.6655 | 0.6655 | 0.6097 | 0.6179 | 0.6127 | 1.2472 | 8.6362 | 0.5635 | 0.0251 | 0.0978 | 0.0647 | 0.0097 | 58 | 58 | 7 |
| PUBLIC | 0.0000 | 1 | FRESH-RETRAIN | 0.5788 | 0.5208 | 0.4165 | 1.0000 | 1.0000 | 1.0000 | 0.8087 | 0.8129 | 2.5672 | 1.0000 | 0.5034 | 0.0145 | 0.0580 | 0.0000 | 0.0000 | 58 | 58 | 7 |
| PUBLIC | 0.0000 | 1 | NO-UNLEARN | 0.5785 | 0.5226 | 0.4181 | 0.7370 | 0.7370 | 0.7370 | 0.8087 | 0.7343 | 708.7828 | 286.5473 | 0.5213 | 0.0241 | 0.0671 | 0.0179 | 0.0097 | 58 | 58 | 7 |
| PUBLIC | 0.0000 | 1 | ROW-DELETE | 0.5788 | 0.5208 | 0.4165 | 1.0000 | 1.0000 | 1.0000 | 0.8087 | 0.8129 | 12.3630 | 4.5360 | 0.5034 | 0.0145 | 0.0580 | 0.0000 | 0.0000 | 58 | 58 | 7 |

See base_health_summary.csv, calibration.csv, scaling_summary.csv, public_fraction_summary.csv, shift.csv, stream_attacks.csv and decision.csv for the complete tables. The run log prints the six requested tables. Scientific figures are standalone PNG files.

Missing data and failed criteria are results of this pilot; no thresholds or dataset denominators were relaxed.
