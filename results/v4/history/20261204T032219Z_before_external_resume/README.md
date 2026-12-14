# Multi-view unlearning pilot v4

Executed on the active Python environment, CPU only, four worker processes and one BLAS/OpenMP thread per worker. No package was installed and no dataset was downloaded.

Command: `C:\Users\Kumail\AppData\Local\Programs\Python\Python311\python.exe experiments/run_pilot_v4.py --phase remaining`. Full cached rerun: `python experiments/run_pilot_v4.py`. Phases: scaling, main, remaining, report.

Python: `C:\Users\Kumail\AppData\Local\Programs\Python\Python311\python.exe`. Versions: `{'numpy': '1.26.4', 'scipy': '1.16.3', 'sklearn': '1.7.2', 'pandas': '2.3.3', 'matplotlib': '3.10.7', 'h5py': '3.15.1', 'pytest': '9.1.1'}`.

Measured stage wall clocks (seconds): `{'stage2_main': 407.3064852999523, 'stage1_scaling': 273.7914435863495, 'stage3_variants': 235.29665589984506, 'stage4_public': 209.41191231063567, 'stage0_validation': 2.6764861999545246, 'stage5_lsc': 399.9655840001069, 'stage6_stream': 25.479194400133565, 'stage7_audit_report': 32.05124630010687}`. Total execution wall time: 1588.4 seconds. Forecast after Stage 2: `{'projected_total_seconds': 1427.9914028497878, 'budget_seconds': 28800, 'remaining_seconds': 1018.2662132498808, 'basis': '2.5 times measured Stage 2, conservative allowance for variants, public studies, LSC and streams', 'total_with_recovered_stage1_seconds': 1701.7828464361373}`.
Recovered from scaling log creation/final-write timestamps after a newly added test failed; corrected test passed before Stage 2.

Interrupted attempts are included in the execution total: `[{'log': 'remaining_run.log', 'seconds': 294.4722340106964, 'reason': 'Concurrent context cache read during write; fixed with retained per-cache process locks, 69 tests pass'}]`. Completed cells resume from validated caches; shared preprocessing/public-anchor caches use retained process-lock files.

Preservation: all 1949 pre-existing v1-v3/source/data/result files retain their SHA-256 values. See preservation.json and audit.json. V1-v3 entry points and results were not edited.

## What ran and what was skipped

- Six main datasets; Caltech101-7, Handwritten, OutdoorScene and NUS-WIDE use five seeds (0-4), 16 shadows and 10 anchor restarts. MNIST-10k and ALOI use three seeds (0-2), eight shadows and three anchor restarts. BBCSport is omitted as requested.
- Stages 1, 3 variants and 4 use MNIST-10k and ALOI. LSC uses Handwritten, OutdoorScene and MNIST-10k; alpha sensitivity runs on Handwritten. The stream uses MNIST-10k, three seeds, 100 requests each.
- Reuters: missing: No matching user-supplied .mat file
- NUS-WIDE-26K: missing: No matching user-supplied .mat file
- External data are accepted only from data/raw/yeqinglee/*.mat after validating the requested sample/view/class counts and NUS feature dimensions. No substitute dataset or download is used. Missing external data leave D2 incomplete and cannot establish the three-of-four requirement in D3.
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
| Reuters |  | user-supplied yeqinglee/mvdata |  | missing |
| NUS-WIDE-26K |  | user-supplied yeqinglee/mvdata |  | missing |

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

Selected calibration: 258/272 cells pass; 14 fail. Full per-cell values are in calibration.csv.

## Deletion and timings

- MVAG retains v3 canonical integer cross-view sufficient statistics, Hungarian alignment, Gram-space fusion and deterministic polish. ROW-DELETE subtracts deleted row products and reruns the same downstream procedure. S0 and exact labels are audited against a cold retained-row rebuild.
- LSC solves (A*A.T+alpha*I)^-1*A per view (anchors stored as rows), concatenates ridge codes, and sums rounded code outer products at scale 1e13. Two int64 limbs hold signed canonical sums without cumulative int64 overflow. Row encoding uses a fixed arithmetic order so batch size cannot change rounded statistics. G gives the top-c projection; every deletion re-embeds and reclusters all retained rows, so LSC deletion remains O(n) for fixed dimensions.
- All 88 real PUBLIC rebuild checks pass (labels identical; S0/G max absolute difference <1e-8). See exactness.csv. Unit tests also cover n_init=3, signed accumulation, batch-independent coding, DP noise/accounting, loaders and target-independent selection.
- Stage 1 uses 20 independent single-record requests per n/seed against the same original model, plus one independent 1% batch. Medians are first computed within seed, then across seeds. Slopes fit log median latency vs log n over the available nested sizes. Requests are independent here; Stage 6 separately tests cumulative history.
- Timing excludes data loading, preprocessing, attack training/scoring and utility evaluation. It includes the measured model call and its cache lookup/seed derivation. Public anchor setup is shared like preprocessing. Profile columns separate anchor work, row statistics, alignment, fusion, eigendecomposition, spectral KMeans and labels; LSC spectral_kmeans_seconds includes projection of retained codes. NP matched fits restart from stored initial anchors, replacing deleted initial points with nearest retained records.
- NONPRIVATE fidelity uses its matched reference; PUBLIC/DP headline fidelity uses own fresh randomness. Conditional same-anchor fidelity is separately retained. LSC encodes/clusters all retained rows after subtraction, as required.

## Results and health

| criterion | passed | status | observed | threshold | notes |
| --- | --- | --- | --- | --- | --- |
| D1 | False | fail | 258/272 cells (94.853%); max failures/dataset=4 | >=95% own-FRESH selected AUC in [0.45,0.55]; <=2 failures per dataset | Cells average public seeds for each study/hyperparameter/setting/rate. All settings, including diagnostics, are retained. |
| D2 | False | incomplete | NUS-WIDE-26K: missing; Reuters: missing | Both named datasets: row slope<=0.2; matched>=0.7; full speedups>=10x/30x | MNIST/ALOI measurements are descriptive and cannot replace the two named datasets. |
| D3 | False | fail | 0/4 datasets; NUS-WIDE-26K: missing; Reuters: missing; MNIST-10k: ACC loss=0.0917; ALOI: ACC loss=0.0857 | PUBLIC ACC loss<=0.03 at p=.05 on >=3 of 4 |  |
| D4 | False | incomplete | 1/4 qualifying datasets: ['MNIST-10k'] | rho<=1, gain>=.03 at p=.01 or class shift; paired ROW excess AUC<=.02 | Infeasible PUBLIC anchor cells cannot establish an ACC gain. See dp_value.csv for every candidate. |
| D5 | False | incomplete | 23/23 real-data exact rebuild checks; macro ACC loss=-0.070014 | Exact LSC tests pass; PUBLIC-LSC macro ACC loss<=.03 | 3/5 requested LSC datasets available; full macro is incomplete if any are missing. Utility averages seed base fits, then datasets, as in v3. |
| D6 | True | pass | 5/8 datasets; ALOI: NO=0.078447, FRESH=0.014146, ratio=5.545; Caltech101-7: NO=0.117045, FRESH=0.012500, ratio=9.364; Handwritten: NO=0.094167, FRESH=0.020000, ratio=4.708; MNIST-10k: NO=0.018333, FRESH=0.020000, ratio=0.917; NUS-WIDE: NO=0.119444, FRESH=0.018750, ratio=6.370; OutdoorScene: NO=0.052044, FRESH=0.011142, ratio=4.671 | NO selected TPR@1% >=3x own FRESH on >=5 of 8 main datasets | Calibrated headline cells only; both-zero TPR is not evidence. Missing datasets never shrink the denominator. |

145 base-health entries have nonconvergence, fewer occupied sample clusters than requested, or infeasible anchor counts. Every exception is retained in health_failures.csv; no fit is silently removed. DP mechanisms' convergence flag means completing the prescribed steps plus downstream convergence. Occupancy failures are reported independently.

Selected headline table (random 5%/10%, calibrated cells):

| strategy | rho | T | method | acc | nmi | ari | fidelity | fidelity_ari_matched | fidelity_ari | noise_floor_ari | fidelity_vs_noise | speedup_vs_np_matched | speedup_vs_own_fresh | lira_auc | tpr_at_1fpr | tpr_at_5fpr | excess_auc_vs_fresh | excess_tpr_at_1fpr | n_eligible | n_total | n_datasets |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DP-LLOYD-5 | 1.0000 | 5 | FRESH-RETRAIN | 0.4431 | 0.3917 | 0.2894 | 1.0000 | 0.3631 | 1.0000 | 0.3445 | 0.3638 | 0.5746 | 1.0000 | 0.4984 | 0.0167 | 0.0615 | 0.0000 | 0.0000 | 52 | 52 | 6 |
| DP-LLOYD-5 | 1.0000 | 5 | NO-UNLEARN | 0.4308 | 0.3743 | 0.2638 | 0.3564 | 0.6296 | 0.3564 | 0.3445 | 0.3537 | 709.4936 | 1327.2444 | 0.5055 | 0.0174 | 0.0705 | 0.0071 | 0.0007 | 52 | 52 | 6 |
| DP-LLOYD-5 | 1.0000 | 5 | ROW-DELETE | 0.4332 | 0.3783 | 0.2687 | 0.3631 | 1.0000 | 0.3631 | 0.3445 | 0.3585 | 9.7471 | 17.0204 | 0.5073 | 0.0168 | 0.0703 | 0.0089 | 0.0001 | 52 | 52 | 6 |
| DP-REFINE | 0.2500 | 1 | FRESH-RETRAIN | 0.5095 | 0.4633 | 0.3333 | 1.0000 | 0.4304 | 1.0000 | 0.4396 | 0.4422 | 1.5742 | 1.0000 | 0.5000 | 0.0166 | 0.0524 | 0.0000 | 0.0000 | 52 | 52 | 6 |
| DP-REFINE | 0.2500 | 1 | NO-UNLEARN | 0.5070 | 0.4634 | 0.3262 | 0.4376 | 0.6689 | 0.4376 | 0.4396 | 0.4359 | 704.3908 | 469.7664 | 0.4952 | 0.0194 | 0.0679 | -0.0048 | 0.0028 | 52 | 52 | 6 |
| DP-REFINE | 0.2500 | 1 | ROW-DELETE | 0.5045 | 0.4581 | 0.3222 | 0.4304 | 1.0000 | 0.4304 | 0.4396 | 0.4357 | 9.5576 | 6.0222 | 0.4926 | 0.0170 | 0.0652 | -0.0073 | 0.0004 | 52 | 52 | 6 |
| DP-REFINE | 1.0000 | 1 | FRESH-RETRAIN | 0.5475 | 0.5206 | 0.3873 | 1.0000 | 0.5293 | 1.0000 | 0.5232 | 0.5196 | 1.6021 | 1.0000 | 0.4959 | 0.0140 | 0.0552 | 0.0000 | 0.0000 | 52 | 52 | 6 |
| DP-REFINE | 1.0000 | 1 | NO-UNLEARN | 0.5566 | 0.5213 | 0.3924 | 0.5273 | 0.6796 | 0.5273 | 0.5232 | 0.5231 | 692.9772 | 451.9485 | 0.5091 | 0.0173 | 0.0736 | 0.0132 | 0.0033 | 52 | 52 | 6 |
| DP-REFINE | 1.0000 | 1 | ROW-DELETE | 0.5657 | 0.5219 | 0.3983 | 0.5293 | 1.0000 | 0.5293 | 0.5232 | 0.5288 | 9.5152 | 5.8479 | 0.5069 | 0.0180 | 0.0743 | 0.0110 | 0.0041 | 52 | 52 | 6 |
| DP-REFINE | 4.0000 | 1 | FRESH-RETRAIN | 0.5964 | 0.5557 | 0.4220 | 1.0000 | 0.5922 | 1.0000 | 0.5832 | 0.5914 | 1.5681 | 1.0000 | 0.5029 | 0.0128 | 0.0532 | 0.0000 | 0.0000 | 47 | 52 | 6 |
| DP-REFINE | 4.0000 | 1 | NO-UNLEARN | 0.5910 | 0.5504 | 0.4139 | 0.5761 | 0.6313 | 0.5761 | 0.5832 | 0.5673 | 697.5047 | 459.2386 | 0.5443 | 0.0214 | 0.0774 | 0.0415 | 0.0086 | 47 | 52 | 6 |
| DP-REFINE | 4.0000 | 1 | ROW-DELETE | 0.5948 | 0.5518 | 0.4160 | 0.5922 | 1.0000 | 0.5922 | 0.5832 | 0.5766 | 9.8586 | 6.1922 | 0.5438 | 0.0219 | 0.0776 | 0.0410 | 0.0090 | 47 | 52 | 6 |
| NONPRIVATE | 0.0000 | 1 | ANCHOR-DOWNDATE | 0.6118 | 0.5724 | 0.4713 | 0.6345 | 0.6345 | 0.5974 | 0.6013 | 0.5967 | 1.7873 | 13.3663 | 0.5765 | 0.0303 | 0.1065 | 0.0776 | 0.0144 | 52 | 52 | 6 |
| NONPRIVATE | 0.0000 | 1 | FRESH-RETRAIN | 0.6145 | 0.5736 | 0.4756 | 0.6032 | 0.6032 | 1.0000 | 0.6013 | 0.6030 | 0.1738 | 1.0000 | 0.4990 | 0.0159 | 0.0547 | 0.0000 | 0.0000 | 52 | 52 | 6 |
| NONPRIVATE | 0.0000 | 1 | GRAPH-DOWNDATE | 0.6195 | 0.5799 | 0.4842 | 0.6310 | 0.6310 | 0.5975 | 0.6013 | 0.5937 | 9.0752 | 60.3803 | 0.7208 | 0.0848 | 0.2583 | 0.2218 | 0.0688 | 52 | 52 | 6 |
| NONPRIVATE | 0.0000 | 1 | MATCHED-RETRAIN | 0.6145 | 0.5742 | 0.4746 | 1.0000 | 1.0000 | 0.6032 | 0.6013 | 0.5979 | 1.0000 | 7.6640 | 0.5282 | 0.0183 | 0.0701 | 0.0292 | 0.0023 | 52 | 52 | 6 |
| NONPRIVATE | 0.0000 | 1 | NO-UNLEARN | 0.6279 | 0.5789 | 0.4872 | 0.6385 | 0.6385 | 0.6016 | 0.6013 | 0.6027 | 479.4608 | 3534.3620 | 0.7208 | 0.0848 | 0.2583 | 0.2218 | 0.0688 | 52 | 52 | 6 |
| NONPRIVATE | 0.0000 | 1 | WARM-START | 0.6134 | 0.5760 | 0.4745 | 0.6315 | 0.6315 | 0.5929 | 0.6013 | 0.5981 | 1.2140 | 9.1803 | 0.5712 | 0.0267 | 0.1035 | 0.0722 | 0.0108 | 52 | 52 | 6 |
| PUBLIC | 0.0000 | 1 | FRESH-RETRAIN | 0.6077 | 0.5612 | 0.4633 | 1.0000 | 1.0000 | 1.0000 | 0.7880 | 0.7931 | 2.4100 | 1.0000 | 0.5039 | 0.0159 | 0.0627 | 0.0000 | 0.0000 | 52 | 52 | 6 |
| PUBLIC | 0.0000 | 1 | NO-UNLEARN | 0.6070 | 0.5629 | 0.4649 | 0.7092 | 0.7092 | 0.7092 | 0.7880 | 0.7071 | 713.0868 | 299.9642 | 0.5240 | 0.0266 | 0.0729 | 0.0201 | 0.0107 | 52 | 52 | 6 |
| PUBLIC | 0.0000 | 1 | ROW-DELETE | 0.6077 | 0.5612 | 0.4633 | 1.0000 | 1.0000 | 1.0000 | 0.7880 | 0.7931 | 9.8301 | 4.0557 | 0.5039 | 0.0159 | 0.0627 | 0.0000 | 0.0000 | 52 | 52 | 6 |

See base_health_summary.csv, calibration.csv, scaling_summary.csv, public_fraction_summary.csv, shift.csv, stream_attacks.csv and decision.csv for the complete tables. The run log prints the six requested tables. Scientific figures are standalone PNG files.

Missing data and failed criteria are results of this pilot; no thresholds or dataset denominators were relaxed.
