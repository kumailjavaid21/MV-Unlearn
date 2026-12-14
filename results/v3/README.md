# Multi-view unlearning pilot v3

Status: Complete

Command: `C:\Users\Kumail\AppData\Local\Programs\Python\Python311\python.exe experiments/run_pilot_v3.py`

Python `C:\Users\Kumail\AppData\Local\Programs\Python\Python311\python.exe`; versions `{'numpy': '1.26.4', 'scipy': '1.16.3', 'sklearn': '1.7.2', 'pandas': '2.3.3', 'matplotlib': '3.10.7', 'h5py': '3.15.1', 'pytest': '9.1.1'}`. CPU only; four workers, one BLAS/OpenMP thread per worker.

Stage wall clocks (seconds): `{'four': 227.81006269995123, 'MNIST-10k': 56.57980680000037, 'scaling': 9.928045300068334, 'stream': 60.152172200148925, 'NUS-WIDE': 126.40047250012867, 'capacity': 283.21651759999804, 'ALOI': 591.5388760000933}`; total timed execution: 1557.638 seconds.

Initial numerical-debug attempt (archived, not included in result tables): `{'four': 186.82338990014978}` seconds. Its runtime is included in the accumulated wall clock; table/plot regeneration occurs outside model timers.

Private master seed SHA-256 only: `b5907c947b4cab65fdea0f4b7c8946dc61d13e0aef6e7395ec2d09bea97b8fcb`. The seed is stored only in ignored private/master_seed.bin. Neither reports/CSVs nor attack code contain or read the secret. Training derives separate private HMAC-SHA256 streams for target, fresh, shadow, noise-floor and deletion-request scopes.

Limitation: the noise uses NumPy's Gaussian sampler, not a floating-point-safe DP sampler.

## Protocol

- Seeded, label-ignorant PUBLIC/TRAIN/NEVER splits are 20/60/20 percent (integer remainders go to NEVER). All z-score/TF-IDF and PCA/SVD fitting uses PUBLIC only. Dimensions above 50 use PCA(50); BBCSport uses TF-IDF/L2 then SVD(50). Radius is PUBLIC's 90th percentile norm; TRAIN and NEVER are clipped to it. PUBLIC anchor data itself is not clipped. Labels enter only evaluation; c comes from pinned dataset metadata.
- Main m=min(5c,floor(n_train/5)) is declared from metadata before feature fitting. It is fixed in deletions and shadows. The five small datasets use five seeds, 16 balanced-half shadows and ten anchor restarts; MNIST-10k and ALOI use three seeds, eight shadows and three anchor restarts.
- PUBLIC anchors are fitted once per dataset/seed on PUBLIC and frozen. Every method, FRESH included, uses the same spectral seed within a comparison. Private fits use fresh starts, Gaussian streams or grid offsets. Five independent noise-floor fits change fitting and spectral seeds; frozen PUBLIC anchors/preprocessing remain fixed protocol inputs. Pairwise noise-floor ARI and each method's mean agreement with those five fits are retained.
- Gaussian DP-Lloyd runs five iterations with add/remove sensitivity R_v for the concatenated per-anchor sums and 1 for counts. Each view/iteration spends rho/(5V), split equally across sum and count mechanisms. Counts below 5 retain the old centre; all centres are projected onto R_v. epsilon=rho+2*sqrt(rho*ln(1e5)). For K deleted records, the anchor residual-trace bound uses rho_K=K^2*rho. This is not a DP claim for remaining training points, nor for historical models/entire stream transcripts that still contained subsequently deleted points.
- DP and Q intentionally use five anchor iterations rather than an anchor-stationarity test; their converged flag describes completion of that prescribed mechanism and downstream convergence. NONPRIVATE flags additionally check its anchor Lloyd convergence. Occupied-cluster shortfalls are reported separately. The inherited 1%-effective-cluster count is descriptive and cannot be treated as a full-occupancy criterion for ALOI's 100 classes.
- Q uses five Lloyd updates from PUBLIC initialisation and a shared per-coordinate uniform grid offset per view/iteration. Its fixed-grid deletion is exact by subtracting stored sums/counts up to the first changed quantised centre, then continuing on retained data with the same offsets. Fresh Q uses new offsets. Trigger rate counts deletion requests (batch requests in the pilot, single records in the stream). This implements the specified quantised baseline; it is not a reproduction of every theorem/engineering detail in Ginart et al.
- Cross-view anchor indices are aligned by retained assignment overlap/Hungarian matching. Sparse per-view rows and cached Bv.T@Bu matrices permit exact deleted-row subtraction. Alignment is rerun, fusion is warm-started, and S0 is assembled from the cross-view matrices. Thus a weight change need not reconstruct every row or scan n*m*m work.
- Fusion optimises the smoothed robust graph-disagreement objective on a V-by-V Gram matrix, using weight tolerance 1e-11 and smoothing trace(Gram)*1e-10. S0 and labels are tested against from-scratch rebuilding. Floating-point exactness means the stated 1e-8/1e-6 numerical tolerances, not bitwise identity of every floating value.
- Canonical sufficient statistics round each sparse rank-one product to units of 1e-13 and sum/subtract in int64. This makes rebuilt and downdated cross matrices identical despite non-associative floating addition. The per-entry error is bounded by 0.5e-13*n, below 1e-8 for every dataset. A small deterministic Gram-space polish makes fusion independent of warm-start stopping history. The first floating-statistic attempt exposed degenerate-eigenspace label differences and is preserved in attempts/floating_cross_v1; only the corrected version enters results.
- Spectral clustering uses the top c normalised-adjacency eigenvectors and spectral KMeans(n_init=20). Labels use weighted anchor votes as in v2. Both training and query rows also use the same normalised b@anchor-eigenvector embedding for the released spectral-margin statistic.
- Nonprivate fidelity uses matched initialisation (deleted initial points replaced by nearest retained points); Q fidelity uses the original PUBLIC initialisation/offsets. PUBLIC/DP headline fidelity follows the requested comparison to own fresh retraining. Conditional same-anchor fidelity is retained separately. Every strategy's privacy reference is its own FRESH with new data-touching randomness. Full v2 columns remain present; fuzzy-only errors are blank for graph models.
- Profiles separate anchor fitting, alignment, row/cross-statistic construction, fusion/iteration count, eigendecomposition, spectral KMeans and label assignment. Timers exclude loading, preprocessing, shadow calibration, and attacks; seed/cache operations and model copying are included in the measured method call. Public anchor setup is cached and shared like preprocessing.

## Attack and calibration

- The shadow pool is TRAIN union NEVER, paired random halves so every point is IN in exactly half. Spectral seeds follow the fixed comparison seed. Per-point IN/OUT means and globally pooled per-feature IN/OUT residual variances use the v2 fixed-variance LiRA rule (minimum variance 1e-6). Numerically constant features are treated as exactly constant to avoid artificial round-off evidence.
- Anchor attack uses mean_v log nearest-anchor distance. Full attack adds mean_v log sixth-nearest distance, log largest consensus-row entry, and the second-minus-first distance to released spectral centroids after the common sample embedding. Scores sum feature log-likelihood ratios; no post-hoc AUC sign reversal is made.
- Main calibration averages own-FRESH AUC over all seeds and random 5%/10% cells for each dataset/strategy/hyperparameter/attack. Passing is abs(mean-.5)<=.05. Pending or failing cells are marked in all applicable tables; failing cells remain in raw outputs but are excluded from every headline mean. Calibration failure is a reported result, not a reason to stop.
- Random controls are seeded NEVER subsets. Adversarial deletion and controls use the same smallest top-two membership-gap rule. TPR is the maximum empirical ROC TPR at FPR <=1%/5%, without interpolation. Small control groups have coarse FPR resolution. Paired excess AUC/TPR subtract the exact same setting/seed's own-FRESH value.

## Base health

| dataset | strategy | rho | g_scale | calibration_status | anchor_calibration_status | acc | nmi | ari | occupied_clusters | effective_clusters | max_membership | converged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ALOI | DP | 0.0500 | 0.0000 | calibrated | calibrated | 0.0314 | 0.0979 | 0.0046 | 4.0000 | 2.3333 | 0.4939 | 1.0000 |
| ALOI | DP | 0.2500 | 0.0000 | calibrated | calibrated | 0.0575 | 0.1633 | 0.0057 | 8.3333 | 5.6667 | 0.4814 | 1.0000 |
| ALOI | DP | 1.0000 | 0.0000 | calibrated | calibrated | 0.1359 | 0.3837 | 0.0250 | 21.3333 | 12.3333 | 0.3281 | 1.0000 |
| ALOI | DP | 4.0000 | 0.0000 | calibrated | calibrated | 0.2578 | 0.5114 | 0.0392 | 57.3333 | 19.0000 | 0.3483 | 1.0000 |
| ALOI | NONPRIVATE | 0.0000 | 0.0000 | calibrated | calibrated | 0.7082 | 0.8294 | 0.6016 | 100.0000 | 44.3333 | 0.5048 | 1.0000 |
| ALOI | PUBLIC | 0.0000 | 0.0000 | calibrated | calibrated | 0.6999 | 0.8142 | 0.5137 | 99.3333 | 43.6667 | 0.4753 | 1.0000 |
| ALOI | Q | 0.0000 | 0.1000 | calibrated | calibrated | 0.6971 | 0.8203 | 0.5769 | 100.0000 | 44.3333 | 0.4874 | 1.0000 |
| ALOI | Q | 0.0000 | 0.3000 | calibrated | calibrated | 0.6906 | 0.8177 | 0.5813 | 99.3333 | 47.6667 | 0.4787 | 1.0000 |
| BBCSport | DP | 0.0500 | 0.0000 | calibrated | calibrated | 0.3595 | 0.0068 | 0.0009 | 1.8000 | 1.0000 | 0.8413 | 1.0000 |
| BBCSport | DP | 0.2500 | 0.0000 | calibrated | calibrated | 0.3589 | 0.0012 | 0.0001 | 1.2000 | 1.0000 | 0.9099 | 1.0000 |
| BBCSport | DP | 1.0000 | 0.0000 | calibrated | calibrated | 0.3589 | 0.0012 | 0.0000 | 1.2000 | 1.0000 | 0.9389 | 1.0000 |
| BBCSport | DP | 4.0000 | 0.0000 | calibrated | calibrated | 0.3583 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.9580 | 1.0000 |
| BBCSport | NONPRIVATE | 0.0000 | 0.0000 | calibrated | uncalibrated | 0.4209 | 0.1413 | 0.0442 | 5.0000 | 2.4000 | 0.9588 | 1.0000 |
| BBCSport | PUBLIC | 0.0000 | 0.0000 | calibrated | calibrated | 0.3761 | 0.0627 | 0.0099 | 4.0000 | 2.6000 | 0.8841 | 1.0000 |
| BBCSport | Q | 0.0000 | 0.1000 | uncalibrated | uncalibrated | 0.5779 | 0.4197 | 0.2236 | 5.0000 | 4.8000 | 0.7887 | 1.0000 |
| BBCSport | Q | 0.0000 | 0.3000 | calibrated | uncalibrated | 0.5006 | 0.3203 | 0.1136 | 5.0000 | 4.4000 | 0.8295 | 1.0000 |
| Caltech101-7 | DP | 0.0500 | 0.0000 | calibrated | calibrated | 0.5367 | 0.0055 | 0.0027 | 1.6000 | 1.0000 | 0.6459 | 1.0000 |
| Caltech101-7 | DP | 0.2500 | 0.0000 | calibrated | calibrated | 0.6837 | 0.2847 | 0.3339 | 2.2000 | 2.0000 | 0.5466 | 1.0000 |
| Caltech101-7 | DP | 1.0000 | 0.0000 | calibrated | calibrated | 0.7251 | 0.4621 | 0.5148 | 3.2000 | 3.2000 | 0.4712 | 1.0000 |
| Caltech101-7 | DP | 4.0000 | 0.0000 | calibrated | calibrated | 0.6360 | 0.4474 | 0.4440 | 4.4000 | 4.2000 | 0.4771 | 1.0000 |
| Caltech101-7 | NONPRIVATE | 0.0000 | 0.0000 | calibrated | calibrated | 0.5529 | 0.5439 | 0.4253 | 7.0000 | 7.0000 | 0.6352 | 1.0000 |
| Caltech101-7 | PUBLIC | 0.0000 | 0.0000 | calibrated | calibrated | 0.5321 | 0.4969 | 0.3802 | 7.0000 | 6.8000 | 0.5899 | 1.0000 |
| Caltech101-7 | Q | 0.0000 | 0.1000 | calibrated | calibrated | 0.5367 | 0.5358 | 0.4084 | 7.0000 | 7.0000 | 0.6043 | 1.0000 |
| Caltech101-7 | Q | 0.0000 | 0.3000 | calibrated | calibrated | 0.5262 | 0.5040 | 0.3854 | 7.0000 | 7.0000 | 0.5987 | 1.0000 |
| Handwritten | DP | 0.0500 | 0.0000 | calibrated | calibrated | 0.1405 | 0.0573 | 0.0064 | 2.4000 | 1.8000 | 0.5087 | 1.0000 |
| Handwritten | DP | 0.2500 | 0.0000 | calibrated | calibrated | 0.2155 | 0.2790 | 0.0879 | 2.4000 | 2.4000 | 0.4573 | 1.0000 |
| Handwritten | DP | 1.0000 | 0.0000 | calibrated | calibrated | 0.4455 | 0.5361 | 0.3098 | 6.2000 | 5.6000 | 0.3626 | 1.0000 |
| Handwritten | DP | 4.0000 | 0.0000 | calibrated | calibrated | 0.7788 | 0.7920 | 0.6825 | 9.2000 | 9.0000 | 0.4349 | 1.0000 |
| Handwritten | NONPRIVATE | 0.0000 | 0.0000 | calibrated | calibrated | 0.8420 | 0.8439 | 0.7836 | 10.0000 | 10.0000 | 0.6765 | 1.0000 |
| Handwritten | PUBLIC | 0.0000 | 0.0000 | calibrated | calibrated | 0.8625 | 0.8423 | 0.7869 | 10.0000 | 10.0000 | 0.6343 | 1.0000 |
| Handwritten | Q | 0.0000 | 0.1000 | calibrated | calibrated | 0.8633 | 0.8383 | 0.7850 | 10.0000 | 10.0000 | 0.6611 | 1.0000 |
| Handwritten | Q | 0.0000 | 0.3000 | calibrated | calibrated | 0.8897 | 0.8550 | 0.8101 | 10.0000 | 10.0000 | 0.6579 | 1.0000 |
| MNIST-10k | DP | 0.0500 | 0.0000 | calibrated | calibrated | 0.2851 | 0.2075 | 0.0838 | 7.0000 | 5.0000 | 0.4079 | 1.0000 |
| MNIST-10k | DP | 0.2500 | 0.0000 | calibrated | calibrated | 0.6691 | 0.6082 | 0.4890 | 10.0000 | 10.0000 | 0.5000 | 1.0000 |
| MNIST-10k | DP | 1.0000 | 0.0000 | calibrated | calibrated | 0.7747 | 0.6848 | 0.6171 | 10.0000 | 10.0000 | 0.6104 | 1.0000 |
| MNIST-10k | DP | 4.0000 | 0.0000 | calibrated | calibrated | 0.8397 | 0.7266 | 0.6982 | 10.0000 | 10.0000 | 0.6402 | 1.0000 |
| MNIST-10k | NONPRIVATE | 0.0000 | 0.0000 | calibrated | calibrated | 0.8211 | 0.7237 | 0.6805 | 10.0000 | 10.0000 | 0.6615 | 1.0000 |
| MNIST-10k | PUBLIC | 0.0000 | 0.0000 | calibrated | calibrated | 0.8318 | 0.7192 | 0.6861 | 10.0000 | 10.0000 | 0.6384 | 1.0000 |
| MNIST-10k | Q | 0.0000 | 0.1000 | calibrated | calibrated | 0.8373 | 0.7274 | 0.6930 | 10.0000 | 10.0000 | 0.6482 | 1.0000 |
| MNIST-10k | Q | 0.0000 | 0.3000 | calibrated | calibrated | 0.8201 | 0.7102 | 0.6660 | 10.0000 | 10.0000 | 0.6420 | 1.0000 |
| NUS-WIDE | DP | 0.0500 | 0.0000 | calibrated | calibrated | 0.0897 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.7246 | 1.0000 |
| NUS-WIDE | DP | 0.2500 | 0.0000 | calibrated | calibrated | 0.1010 | 0.0122 | 0.0023 | 1.6000 | 1.4000 | 0.6263 | 1.0000 |
| NUS-WIDE | DP | 1.0000 | 0.0000 | calibrated | calibrated | 0.1137 | 0.0253 | 0.0078 | 2.0000 | 1.8000 | 0.5918 | 1.0000 |
| NUS-WIDE | DP | 4.0000 | 0.0000 | calibrated | calibrated | 0.1426 | 0.0695 | 0.0113 | 6.0000 | 4.4000 | 0.4685 | 1.0000 |
| NUS-WIDE | NONPRIVATE | 0.0000 | 0.0000 | calibrated | calibrated | 0.2126 | 0.1170 | 0.0419 | 12.0000 | 11.4000 | 0.3920 | 1.0000 |
| NUS-WIDE | PUBLIC | 0.0000 | 0.0000 | calibrated | calibrated | 0.2000 | 0.1038 | 0.0345 | 11.2000 | 9.8000 | 0.3908 | 1.0000 |
| NUS-WIDE | Q | 0.0000 | 0.1000 | calibrated | calibrated | 0.2014 | 0.1112 | 0.0339 | 11.8000 | 11.0000 | 0.4041 | 1.0000 |
| NUS-WIDE | Q | 0.0000 | 0.3000 | calibrated | calibrated | 0.1996 | 0.1132 | 0.0330 | 12.0000 | 10.8000 | 0.3941 | 1.0000 |
| OutdoorScene | DP | 0.0500 | 0.0000 | calibrated | calibrated | 0.2057 | 0.0909 | 0.0297 | 1.8000 | 1.6000 | 0.6110 | 1.0000 |
| OutdoorScene | DP | 0.2500 | 0.0000 | calibrated | calibrated | 0.3694 | 0.3252 | 0.1767 | 3.4000 | 3.4000 | 0.4501 | 1.0000 |
| OutdoorScene | DP | 1.0000 | 0.0000 | calibrated | calibrated | 0.4371 | 0.3857 | 0.2459 | 4.4000 | 4.4000 | 0.4392 | 1.0000 |
| OutdoorScene | DP | 4.0000 | 0.0000 | calibrated | calibrated | 0.5315 | 0.4619 | 0.3114 | 7.0000 | 6.6000 | 0.4514 | 1.0000 |
| OutdoorScene | NONPRIVATE | 0.0000 | 0.0000 | calibrated | calibrated | 0.6578 | 0.5451 | 0.4485 | 8.0000 | 8.0000 | 0.5345 | 1.0000 |
| OutdoorScene | PUBLIC | 0.0000 | 0.0000 | calibrated | calibrated | 0.5618 | 0.4861 | 0.3546 | 8.0000 | 7.8000 | 0.5126 | 1.0000 |
| OutdoorScene | Q | 0.0000 | 0.1000 | calibrated | calibrated | 0.6210 | 0.5319 | 0.4263 | 8.0000 | 7.8000 | 0.5186 | 1.0000 |
| OutdoorScene | Q | 0.0000 | 0.3000 | calibrated | calibrated | 0.6270 | 0.5300 | 0.4195 | 8.0000 | 8.0000 | 0.5344 | 1.0000 |

## Calibration

| dataset | strategy | rho | g_scale | n_anchors | attack | fresh_auc | fresh_tpr_at_1fpr | n_seeds | n_cells | calibrated | calibration_status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ALOI | DP | 0.0500 | 0.0000 | 500 | anchor | 0.5000 | 0.0134 | 3 | 6 | True | calibrated |
| ALOI | DP | 0.0500 | 0.0000 | 500 | full | 0.5104 | 0.0129 | 3 | 6 | True | calibrated |
| ALOI | DP | 0.2500 | 0.0000 | 500 | anchor | 0.5046 | 0.0121 | 3 | 6 | True | calibrated |
| ALOI | DP | 0.2500 | 0.0000 | 500 | full | 0.5065 | 0.0123 | 3 | 6 | True | calibrated |
| ALOI | DP | 1.0000 | 0.0000 | 500 | anchor | 0.5063 | 0.0136 | 3 | 6 | True | calibrated |
| ALOI | DP | 1.0000 | 0.0000 | 500 | full | 0.4988 | 0.0113 | 3 | 6 | True | calibrated |
| ALOI | DP | 4.0000 | 0.0000 | 500 | anchor | 0.5056 | 0.0113 | 3 | 6 | True | calibrated |
| ALOI | DP | 4.0000 | 0.0000 | 500 | full | 0.5154 | 0.0121 | 3 | 6 | True | calibrated |
| ALOI | NONPRIVATE | 0.0000 | 0.0000 | 500 | anchor | 0.4959 | 0.0123 | 3 | 6 | True | calibrated |
| ALOI | NONPRIVATE | 0.0000 | 0.0000 | 500 | full | 0.5058 | 0.0134 | 3 | 6 | True | calibrated |
| ALOI | PUBLIC | 0.0000 | 0.0000 | 500 | anchor | 0.5000 | 0.0000 | 3 | 6 | True | calibrated |
| ALOI | PUBLIC | 0.0000 | 0.0000 | 500 | full | 0.4795 | 0.0072 | 3 | 6 | True | calibrated |
| ALOI | Q | 0.0000 | 0.1000 | 500 | anchor | 0.4907 | 0.0077 | 3 | 6 | True | calibrated |
| ALOI | Q | 0.0000 | 0.1000 | 500 | full | 0.5046 | 0.0147 | 3 | 6 | True | calibrated |
| ALOI | Q | 0.0000 | 0.3000 | 500 | anchor | 0.4940 | 0.0118 | 3 | 6 | True | calibrated |
| ALOI | Q | 0.0000 | 0.3000 | 500 | full | 0.5067 | 0.0149 | 3 | 6 | True | calibrated |
| BBCSport | DP | 0.0500 | 0.0000 | 25 | anchor | 0.5232 | 0.0396 | 5 | 10 | True | calibrated |
| BBCSport | DP | 0.0500 | 0.0000 | 25 | full | 0.5219 | 0.0553 | 5 | 10 | True | calibrated |
| BBCSport | DP | 0.2500 | 0.0000 | 25 | anchor | 0.4972 | 0.0778 | 5 | 10 | True | calibrated |
| BBCSport | DP | 0.2500 | 0.0000 | 25 | full | 0.5416 | 0.0775 | 5 | 10 | True | calibrated |
| BBCSport | DP | 1.0000 | 0.0000 | 25 | anchor | 0.5089 | 0.0553 | 5 | 10 | True | calibrated |
| BBCSport | DP | 1.0000 | 0.0000 | 25 | full | 0.4577 | 0.0496 | 5 | 10 | True | calibrated |
| BBCSport | DP | 4.0000 | 0.0000 | 25 | anchor | 0.5259 | 0.0676 | 5 | 10 | True | calibrated |
| BBCSport | DP | 4.0000 | 0.0000 | 25 | full | 0.4678 | 0.0428 | 5 | 10 | True | calibrated |
| BBCSport | NONPRIVATE | 0.0000 | 0.0000 | 25 | anchor | 0.4224 | 0.0186 | 5 | 10 | False | uncalibrated |
| BBCSport | NONPRIVATE | 0.0000 | 0.0000 | 25 | full | 0.5400 | 0.0498 | 5 | 10 | True | calibrated |
| BBCSport | PUBLIC | 0.0000 | 0.0000 | 25 | anchor | 0.5000 | 0.0000 | 5 | 10 | True | calibrated |
| BBCSport | PUBLIC | 0.0000 | 0.0000 | 25 | full | 0.5101 | 0.0525 | 5 | 10 | True | calibrated |
| BBCSport | Q | 0.0000 | 0.1000 | 25 | anchor | 0.4096 | 0.0153 | 5 | 10 | False | uncalibrated |
| BBCSport | Q | 0.0000 | 0.1000 | 25 | full | 0.4481 | 0.0155 | 5 | 10 | False | uncalibrated |
| BBCSport | Q | 0.0000 | 0.3000 | 25 | anchor | 0.4378 | 0.0093 | 5 | 10 | False | uncalibrated |
| BBCSport | Q | 0.0000 | 0.3000 | 25 | full | 0.4899 | 0.0093 | 5 | 10 | True | calibrated |
| Caltech101-7 | DP | 0.0500 | 0.0000 | 35 | anchor | 0.5106 | 0.0159 | 5 | 10 | True | calibrated |
| Caltech101-7 | DP | 0.0500 | 0.0000 | 35 | full | 0.5027 | 0.0261 | 5 | 10 | True | calibrated |
| Caltech101-7 | DP | 0.2500 | 0.0000 | 35 | anchor | 0.4975 | 0.0114 | 5 | 10 | True | calibrated |
| Caltech101-7 | DP | 0.2500 | 0.0000 | 35 | full | 0.5323 | 0.0159 | 5 | 10 | True | calibrated |
| Caltech101-7 | DP | 1.0000 | 0.0000 | 35 | anchor | 0.5233 | 0.0227 | 5 | 10 | True | calibrated |
| Caltech101-7 | DP | 1.0000 | 0.0000 | 35 | full | 0.4631 | 0.0114 | 5 | 10 | True | calibrated |
| Caltech101-7 | DP | 4.0000 | 0.0000 | 35 | anchor | 0.5096 | 0.0261 | 5 | 10 | True | calibrated |
| Caltech101-7 | DP | 4.0000 | 0.0000 | 35 | full | 0.5439 | 0.0273 | 5 | 10 | True | calibrated |
| Caltech101-7 | NONPRIVATE | 0.0000 | 0.0000 | 35 | anchor | 0.4877 | 0.0250 | 5 | 10 | True | calibrated |
| Caltech101-7 | NONPRIVATE | 0.0000 | 0.0000 | 35 | full | 0.4882 | 0.0125 | 5 | 10 | True | calibrated |
| Caltech101-7 | PUBLIC | 0.0000 | 0.0000 | 35 | anchor | 0.5000 | 0.0000 | 5 | 10 | True | calibrated |
| Caltech101-7 | PUBLIC | 0.0000 | 0.0000 | 35 | full | 0.5030 | 0.0148 | 5 | 10 | True | calibrated |
| Caltech101-7 | Q | 0.0000 | 0.1000 | 35 | anchor | 0.4783 | 0.0080 | 5 | 10 | True | calibrated |
| Caltech101-7 | Q | 0.0000 | 0.1000 | 35 | full | 0.4907 | 0.0080 | 5 | 10 | True | calibrated |
| Caltech101-7 | Q | 0.0000 | 0.3000 | 35 | anchor | 0.4758 | 0.0148 | 5 | 10 | True | calibrated |
| Caltech101-7 | Q | 0.0000 | 0.3000 | 35 | full | 0.4858 | 0.0034 | 5 | 10 | True | calibrated |
| Handwritten | DP | 0.0500 | 0.0000 | 50 | anchor | 0.4620 | 0.0158 | 5 | 10 | True | calibrated |
| Handwritten | DP | 0.0500 | 0.0000 | 50 | full | 0.4803 | 0.0192 | 5 | 10 | True | calibrated |
| Handwritten | DP | 0.2500 | 0.0000 | 50 | anchor | 0.4939 | 0.0117 | 5 | 10 | True | calibrated |
| Handwritten | DP | 0.2500 | 0.0000 | 50 | full | 0.4953 | 0.0150 | 5 | 10 | True | calibrated |
| Handwritten | DP | 1.0000 | 0.0000 | 50 | anchor | 0.4676 | 0.0233 | 5 | 10 | True | calibrated |
| Handwritten | DP | 1.0000 | 0.0000 | 50 | full | 0.4755 | 0.0283 | 5 | 10 | True | calibrated |
| Handwritten | DP | 4.0000 | 0.0000 | 50 | anchor | 0.5112 | 0.0108 | 5 | 10 | True | calibrated |
| Handwritten | DP | 4.0000 | 0.0000 | 50 | full | 0.4913 | 0.0083 | 5 | 10 | True | calibrated |
| Handwritten | NONPRIVATE | 0.0000 | 0.0000 | 50 | anchor | 0.5361 | 0.0133 | 5 | 10 | True | calibrated |
| Handwritten | NONPRIVATE | 0.0000 | 0.0000 | 50 | full | 0.5198 | 0.0133 | 5 | 10 | True | calibrated |
| Handwritten | PUBLIC | 0.0000 | 0.0000 | 50 | anchor | 0.5000 | 0.0000 | 5 | 10 | True | calibrated |
| Handwritten | PUBLIC | 0.0000 | 0.0000 | 50 | full | 0.4880 | 0.0125 | 5 | 10 | True | calibrated |
| Handwritten | Q | 0.0000 | 0.1000 | 50 | anchor | 0.5166 | 0.0108 | 5 | 10 | True | calibrated |
| Handwritten | Q | 0.0000 | 0.1000 | 50 | full | 0.5168 | 0.0167 | 5 | 10 | True | calibrated |
| Handwritten | Q | 0.0000 | 0.3000 | 50 | anchor | 0.5268 | 0.0225 | 5 | 10 | True | calibrated |
| Handwritten | Q | 0.0000 | 0.3000 | 50 | full | 0.5179 | 0.0183 | 5 | 10 | True | calibrated |
| MNIST-10k | DP | 0.0500 | 0.0000 | 50 | anchor | 0.4920 | 0.0103 | 3 | 6 | True | calibrated |
| MNIST-10k | DP | 0.0500 | 0.0000 | 50 | full | 0.5001 | 0.0136 | 3 | 6 | True | calibrated |
| MNIST-10k | DP | 0.2500 | 0.0000 | 50 | anchor | 0.5018 | 0.0125 | 3 | 6 | True | calibrated |
| MNIST-10k | DP | 0.2500 | 0.0000 | 50 | full | 0.5039 | 0.0133 | 3 | 6 | True | calibrated |
| MNIST-10k | DP | 1.0000 | 0.0000 | 50 | anchor | 0.4777 | 0.0092 | 3 | 6 | True | calibrated |
| MNIST-10k | DP | 1.0000 | 0.0000 | 50 | full | 0.4863 | 0.0139 | 3 | 6 | True | calibrated |
| MNIST-10k | DP | 4.0000 | 0.0000 | 50 | anchor | 0.4980 | 0.0078 | 3 | 6 | True | calibrated |
| MNIST-10k | DP | 4.0000 | 0.0000 | 50 | full | 0.4927 | 0.0125 | 3 | 6 | True | calibrated |
| MNIST-10k | NONPRIVATE | 0.0000 | 0.0000 | 50 | anchor | 0.4993 | 0.0136 | 3 | 6 | True | calibrated |
| MNIST-10k | NONPRIVATE | 0.0000 | 0.0000 | 50 | full | 0.5016 | 0.0097 | 3 | 6 | True | calibrated |
| MNIST-10k | PUBLIC | 0.0000 | 0.0000 | 50 | anchor | 0.5000 | 0.0000 | 3 | 6 | True | calibrated |
| MNIST-10k | PUBLIC | 0.0000 | 0.0000 | 50 | full | 0.4942 | 0.0161 | 3 | 6 | True | calibrated |
| MNIST-10k | Q | 0.0000 | 0.1000 | 50 | anchor | 0.5144 | 0.0156 | 3 | 6 | True | calibrated |
| MNIST-10k | Q | 0.0000 | 0.1000 | 50 | full | 0.5020 | 0.0158 | 3 | 6 | True | calibrated |
| MNIST-10k | Q | 0.0000 | 0.3000 | 50 | anchor | 0.5030 | 0.0150 | 3 | 6 | True | calibrated |
| MNIST-10k | Q | 0.0000 | 0.3000 | 50 | full | 0.4995 | 0.0167 | 3 | 6 | True | calibrated |
| NUS-WIDE | DP | 0.0500 | 0.0000 | 60 | anchor | 0.4909 | 0.0181 | 5 | 10 | True | calibrated |
| NUS-WIDE | DP | 0.0500 | 0.0000 | 60 | full | 0.5126 | 0.0132 | 5 | 10 | True | calibrated |
| NUS-WIDE | DP | 0.2500 | 0.0000 | 60 | anchor | 0.5254 | 0.0125 | 5 | 10 | True | calibrated |
| NUS-WIDE | DP | 0.2500 | 0.0000 | 60 | full | 0.5128 | 0.0250 | 5 | 10 | True | calibrated |
| NUS-WIDE | DP | 1.0000 | 0.0000 | 60 | anchor | 0.4978 | 0.0181 | 5 | 10 | True | calibrated |
| NUS-WIDE | DP | 1.0000 | 0.0000 | 60 | full | 0.4882 | 0.0174 | 5 | 10 | True | calibrated |
| NUS-WIDE | DP | 4.0000 | 0.0000 | 60 | anchor | 0.4697 | 0.0167 | 5 | 10 | True | calibrated |
| NUS-WIDE | DP | 4.0000 | 0.0000 | 60 | full | 0.4944 | 0.0153 | 5 | 10 | True | calibrated |
| NUS-WIDE | NONPRIVATE | 0.0000 | 0.0000 | 60 | anchor | 0.5192 | 0.0146 | 5 | 10 | True | calibrated |
| NUS-WIDE | NONPRIVATE | 0.0000 | 0.0000 | 60 | full | 0.5365 | 0.0167 | 5 | 10 | True | calibrated |
| NUS-WIDE | PUBLIC | 0.0000 | 0.0000 | 60 | anchor | 0.5000 | 0.0000 | 5 | 10 | True | calibrated |
| NUS-WIDE | PUBLIC | 0.0000 | 0.0000 | 60 | full | 0.4774 | 0.0187 | 5 | 10 | True | calibrated |
| NUS-WIDE | Q | 0.0000 | 0.1000 | 60 | anchor | 0.5128 | 0.0181 | 5 | 10 | True | calibrated |
| NUS-WIDE | Q | 0.0000 | 0.1000 | 60 | full | 0.5194 | 0.0118 | 5 | 10 | True | calibrated |
| NUS-WIDE | Q | 0.0000 | 0.3000 | 60 | anchor | 0.4994 | 0.0104 | 5 | 10 | True | calibrated |
| NUS-WIDE | Q | 0.0000 | 0.3000 | 60 | full | 0.5008 | 0.0118 | 5 | 10 | True | calibrated |
| OutdoorScene | DP | 0.0500 | 0.0000 | 40 | anchor | 0.4954 | 0.0211 | 5 | 10 | True | calibrated |
| OutdoorScene | DP | 0.0500 | 0.0000 | 40 | full | 0.4771 | 0.0173 | 5 | 10 | True | calibrated |
| OutdoorScene | DP | 0.2500 | 0.0000 | 40 | anchor | 0.5285 | 0.0167 | 5 | 10 | True | calibrated |
| OutdoorScene | DP | 0.2500 | 0.0000 | 40 | full | 0.5159 | 0.0192 | 5 | 10 | True | calibrated |
| OutdoorScene | DP | 1.0000 | 0.0000 | 40 | anchor | 0.4851 | 0.0068 | 5 | 10 | True | calibrated |
| OutdoorScene | DP | 1.0000 | 0.0000 | 40 | full | 0.4917 | 0.0112 | 5 | 10 | True | calibrated |
| OutdoorScene | DP | 4.0000 | 0.0000 | 40 | anchor | 0.4916 | 0.0111 | 5 | 10 | True | calibrated |
| OutdoorScene | DP | 4.0000 | 0.0000 | 40 | full | 0.4935 | 0.0087 | 5 | 10 | True | calibrated |
| OutdoorScene | NONPRIVATE | 0.0000 | 0.0000 | 40 | anchor | 0.4854 | 0.0074 | 5 | 10 | True | calibrated |
| OutdoorScene | NONPRIVATE | 0.0000 | 0.0000 | 40 | full | 0.4922 | 0.0093 | 5 | 10 | True | calibrated |
| OutdoorScene | PUBLIC | 0.0000 | 0.0000 | 40 | anchor | 0.5000 | 0.0000 | 5 | 10 | True | calibrated |
| OutdoorScene | PUBLIC | 0.0000 | 0.0000 | 40 | full | 0.4965 | 0.0087 | 5 | 10 | True | calibrated |
| OutdoorScene | Q | 0.0000 | 0.1000 | 40 | anchor | 0.4981 | 0.0142 | 5 | 10 | True | calibrated |
| OutdoorScene | Q | 0.0000 | 0.1000 | 40 | full | 0.5065 | 0.0173 | 5 | 10 | True | calibrated |
| OutdoorScene | Q | 0.0000 | 0.3000 | 40 | anchor | 0.5086 | 0.0111 | 5 | 10 | True | calibrated |
| OutdoorScene | Q | 0.0000 | 0.3000 | 40 | full | 0.5214 | 0.0130 | 5 | 10 | True | calibrated |

## Headline (FULL attack; random 5%/10%; calibrated cells only)

| strategy | rho | g_scale | method | fidelity | fidelity_ari_matched | fidelity_ari | noise_floor_ari | fidelity_vs_noise | speedup_vs_np_matched | speedup_vs_own_fresh | lira_auc | tpr_at_1fpr | tpr_at_5fpr | excess_auc_vs_fresh | excess_tpr_at_1fpr | trigger_rate | n_eligible | n_total | n_datasets | calibration_status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DP | 0.0500 | 0.0000 | FRESH-RETRAIN | 1.0000 | 0.3770 | 1.0000 | 0.4420 | 0.4554 | 0.7114 | 1.0000 | 0.5002 | 0.0237 | 0.0607 | 0.0000 | 0.0000 | 0.0000 | 62 | 62 | 7 | calibrated subset |
| DP | 0.0500 | 0.0000 | NO-UNLEARN | 0.3626 | 0.7307 | 0.3626 | 0.4420 | 0.3799 | 755.3038 | 1185.4064 | 0.5084 | 0.0168 | 0.0566 | 0.0082 | -0.0069 | 0.0000 | 62 | 62 | 7 | calibrated subset |
| DP | 0.0500 | 0.0000 | ROW-DELETE | 0.3770 | 1.0000 | 0.3770 | 0.4420 | 0.4113 | 4.2942 | 6.0722 | 0.5051 | 0.0175 | 0.0587 | 0.0049 | -0.0062 | 0.0000 | 62 | 62 | 7 | calibrated subset |
| DP | 0.2500 | 0.0000 | FRESH-RETRAIN | 1.0000 | 0.3491 | 1.0000 | 0.3861 | 0.3728 | 0.7052 | 1.0000 | 0.5168 | 0.0271 | 0.0691 | 0.0000 | 0.0000 | 0.0000 | 62 | 62 | 7 | calibrated subset |
| DP | 0.2500 | 0.0000 | NO-UNLEARN | 0.3243 | 0.7763 | 0.3243 | 0.3861 | 0.3795 | 774.2096 | 1213.8159 | 0.5081 | 0.0263 | 0.0721 | -0.0087 | -0.0008 | 0.0000 | 62 | 62 | 7 | calibrated subset |
| DP | 0.2500 | 0.0000 | ROW-DELETE | 0.3491 | 1.0000 | 0.3491 | 0.3861 | 0.3727 | 4.2505 | 6.1639 | 0.5076 | 0.0261 | 0.0703 | -0.0092 | -0.0010 | 0.0000 | 62 | 62 | 7 | calibrated subset |
| DP | 1.0000 | 0.0000 | FRESH-RETRAIN | 1.0000 | 0.3993 | 1.0000 | 0.4264 | 0.4198 | 0.7115 | 1.0000 | 0.4786 | 0.0214 | 0.0494 | 0.0000 | 0.0000 | 0.0000 | 62 | 62 | 7 | calibrated subset |
| DP | 1.0000 | 0.0000 | NO-UNLEARN | 0.4141 | 0.6928 | 0.4141 | 0.4264 | 0.4158 | 763.5962 | 1173.2617 | 0.4888 | 0.0172 | 0.0578 | 0.0103 | -0.0042 | 0.0000 | 62 | 62 | 7 | calibrated subset |
| DP | 1.0000 | 0.0000 | ROW-DELETE | 0.3993 | 1.0000 | 0.3993 | 0.4264 | 0.4092 | 4.2931 | 6.1002 | 0.4944 | 0.0167 | 0.0555 | 0.0159 | -0.0047 | 0.0000 | 62 | 62 | 7 | calibrated subset |
| DP | 4.0000 | 0.0000 | FRESH-RETRAIN | 1.0000 | 0.5308 | 1.0000 | 0.4950 | 0.4952 | 0.7154 | 1.0000 | 0.4993 | 0.0189 | 0.0621 | 0.0000 | 0.0000 | 0.0000 | 62 | 62 | 7 | calibrated subset |
| DP | 4.0000 | 0.0000 | NO-UNLEARN | 0.5428 | 0.8129 | 0.5428 | 0.4950 | 0.5307 | 781.7339 | 1194.1474 | 0.5025 | 0.0185 | 0.0575 | 0.0032 | -0.0004 | 0.0000 | 62 | 62 | 7 | calibrated subset |
| DP | 4.0000 | 0.0000 | ROW-DELETE | 0.5308 | 1.0000 | 0.5308 | 0.4950 | 0.5188 | 4.4193 | 6.2368 | 0.5036 | 0.0191 | 0.0589 | 0.0043 | 0.0002 | 0.0000 | 62 | 62 | 7 | calibrated subset |
| NONPRIVATE | 0.0000 | 0.0000 | ANCHOR-DOWNDATE | 0.6862 | 0.6862 | 0.5757 | 0.5931 | 0.5875 | 1.6130 | 9.8263 | 0.5397 | 0.0237 | 0.0810 | 0.0266 | 0.0051 | 0.0000 | 62 | 62 | 7 | calibrated subset |
| NONPRIVATE | 0.0000 | 0.0000 | FRESH-RETRAIN | 0.5698 | 0.5698 | 1.0000 | 0.5931 | 0.5880 | 0.1935 | 1.0000 | 0.5131 | 0.0186 | 0.0591 | 0.0000 | 0.0000 | 0.0000 | 62 | 62 | 7 | calibrated subset |
| NONPRIVATE | 0.0000 | 0.0000 | GRAPH-DOWNDATE | 0.6760 | 0.6760 | 0.5730 | 0.5931 | 0.5908 | 4.0569 | 22.9554 | 0.6344 | 0.0611 | 0.1746 | 0.1213 | 0.0424 | 0.0000 | 62 | 62 | 7 | calibrated subset |
| NONPRIVATE | 0.0000 | 0.0000 | MATCHED-RETRAIN | 1.0000 | 1.0000 | 0.5698 | 0.5931 | 0.5908 | 1.0000 | 6.1848 | 0.5181 | 0.0224 | 0.0694 | 0.0050 | 0.0038 | 0.0000 | 62 | 62 | 7 | calibrated subset |
| NONPRIVATE | 0.0000 | 0.0000 | NO-UNLEARN | 0.6270 | 0.6270 | 0.5600 | 0.5931 | 0.5736 | 577.2448 | 3723.4738 | 0.6373 | 0.0687 | 0.1878 | 0.1242 | 0.0500 | 0.0000 | 62 | 62 | 7 | calibrated subset |
| NONPRIVATE | 0.0000 | 0.0000 | WARM-START | 0.6792 | 0.6792 | 0.5720 | 0.5931 | 0.5814 | 1.1549 | 7.0443 | 0.5337 | 0.0258 | 0.0791 | 0.0206 | 0.0071 | 0.0000 | 62 | 62 | 7 | calibrated subset |
| PUBLIC | 0.0000 | 0.0000 | FRESH-RETRAIN | 1.0000 | 1.0000 | 1.0000 | 0.8579 | 0.8373 | 2.0540 | 1.0000 | 0.4934 | 0.0195 | 0.0616 | 0.0000 | 0.0000 | 0.0000 | 62 | 62 | 7 | calibrated subset |
| PUBLIC | 0.0000 | 0.0000 | NO-UNLEARN | 0.7313 | 0.7313 | 0.7313 | 0.8579 | 0.7378 | 747.3411 | 367.0737 | 0.5273 | 0.0279 | 0.0733 | 0.0339 | 0.0083 | 0.0000 | 62 | 62 | 7 | calibrated subset |
| PUBLIC | 0.0000 | 0.0000 | ROW-DELETE | 1.0000 | 1.0000 | 1.0000 | 0.8579 | 0.8373 | 4.3188 | 2.0521 | 0.4934 | 0.0195 | 0.0616 | 0.0000 | 0.0000 | 0.0000 | 62 | 62 | 7 | calibrated subset |
| Q | 0.0000 | 0.1000 | FRESH-RETRAIN | 0.5902 | 0.5902 | 1.0000 | 0.5895 | 0.5858 | 0.7718 | 1.0000 | 0.5072 | 0.0139 | 0.0601 | 0.0000 | 0.0000 | 0.0000 | 52 | 62 | 6 | calibrated subset |
| Q | 0.0000 | 0.1000 | NO-UNLEARN | 0.6644 | 0.6644 | 0.5911 | 0.5895 | 0.5920 | 253.0554 | 392.5783 | 0.6495 | 0.0635 | 0.1804 | 0.1423 | 0.0496 | 0.0000 | 52 | 62 | 6 | calibrated subset |
| Q | 0.0000 | 0.1000 | Q-DELETE | 1.0000 | 1.0000 | 0.5902 | 0.5895 | 0.5896 | 1.0346 | 1.3545 | 0.5067 | 0.0213 | 0.0624 | -0.0004 | 0.0074 | 1.0000 | 52 | 62 | 6 | calibrated subset |
| Q | 0.0000 | 0.3000 | FRESH-RETRAIN | 0.5599 | 0.5599 | 1.0000 | 0.5678 | 0.5727 | 0.7399 | 1.0000 | 0.5031 | 0.0121 | 0.0579 | 0.0000 | 0.0000 | 0.0000 | 62 | 62 | 7 | calibrated subset |
| Q | 0.0000 | 0.3000 | NO-UNLEARN | 0.6394 | 0.6394 | 0.5636 | 0.5678 | 0.5679 | 256.0009 | 410.5474 | 0.6402 | 0.0779 | 0.1730 | 0.1370 | 0.0659 | 0.0000 | 62 | 62 | 7 | calibrated subset |
| Q | 0.0000 | 0.3000 | Q-DELETE | 1.0000 | 1.0000 | 0.5599 | 0.5678 | 0.5650 | 0.9877 | 1.3556 | 0.5098 | 0.0219 | 0.0620 | 0.0067 | 0.0099 | 1.0000 | 62 | 62 | 7 | calibrated subset |

## Reductions, skips and health failures

- Health exceptions: 122 fits with nonconvergence or fewer occupied sample clusters than c. Every row is in health_failures.csv; all base fits remain in base_health.csv.
- Runtime forecast: `{'per_context_median_seconds': 46.540082699852064, 'remaining_seconds': {'MNIST-10k': 174.52531012444524, 'scaling': 93.08016539970413, 'stream': 279.2404961991124, 'NUS-WIDE': 87.26265506222262, 'capacity': 558.4809923982248, 'ALOI': 2268.829031617788}, 'total_seconds': 3689.2287135014485, 'budget_seconds': 28800}`

Only the pinned dataset repository was used for network access. No package was installed. V1/v2 preservation is checked against preservation.json, including all existing result/cache files.

## Individual base-health exceptions

| dataset | seed | strategy | rho | g_scale | occupied_clusters | converged | calibration_status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ALOI | 0 | PUBLIC | 0.0000 | 0.0000 | 99 | True | calibrated |
| ALOI | 0 | DP | 0.0500 | 0.0000 | 5 | True | calibrated |
| ALOI | 0 | DP | 0.2500 | 0.0000 | 5 | True | calibrated |
| ALOI | 0 | DP | 1.0000 | 0.0000 | 24 | True | calibrated |
| ALOI | 0 | DP | 4.0000 | 0.0000 | 56 | True | calibrated |
| ALOI | 0 | Q | 0.0000 | 0.3000 | 99 | True | calibrated |
| ALOI | 1 | PUBLIC | 0.0000 | 0.0000 | 99 | True | calibrated |
| ALOI | 1 | DP | 0.0500 | 0.0000 | 3 | True | calibrated |
| ALOI | 1 | DP | 0.2500 | 0.0000 | 13 | True | calibrated |
| ALOI | 1 | DP | 1.0000 | 0.0000 | 18 | True | calibrated |
| ALOI | 1 | DP | 4.0000 | 0.0000 | 56 | True | calibrated |
| ALOI | 2 | DP | 0.0500 | 0.0000 | 4 | True | calibrated |
| ALOI | 2 | DP | 0.2500 | 0.0000 | 7 | True | calibrated |
| ALOI | 2 | DP | 1.0000 | 0.0000 | 22 | True | calibrated |
| ALOI | 2 | DP | 4.0000 | 0.0000 | 60 | True | calibrated |
| ALOI | 2 | Q | 0.0000 | 0.3000 | 99 | True | calibrated |
| BBCSport | 0 | PUBLIC | 0.0000 | 0.0000 | 2 | True | calibrated |
| BBCSport | 0 | DP | 0.0500 | 0.0000 | 1 | True | calibrated |
| BBCSport | 0 | DP | 0.2500 | 0.0000 | 1 | True | calibrated |
| BBCSport | 0 | DP | 1.0000 | 0.0000 | 1 | True | calibrated |
| BBCSport | 0 | DP | 4.0000 | 0.0000 | 1 | True | calibrated |
| BBCSport | 1 | PUBLIC | 0.0000 | 0.0000 | 3 | True | calibrated |
| BBCSport | 1 | DP | 0.2500 | 0.0000 | 1 | True | calibrated |
| BBCSport | 1 | DP | 1.0000 | 0.0000 | 1 | True | calibrated |
| BBCSport | 1 | DP | 4.0000 | 0.0000 | 1 | True | calibrated |
| BBCSport | 2 | DP | 0.0500 | 0.0000 | 1 | True | calibrated |
| BBCSport | 2 | DP | 0.2500 | 0.0000 | 1 | True | calibrated |
| BBCSport | 2 | DP | 1.0000 | 0.0000 | 2 | True | calibrated |
| BBCSport | 2 | DP | 4.0000 | 0.0000 | 1 | True | calibrated |
| BBCSport | 3 | DP | 0.0500 | 0.0000 | 1 | True | calibrated |
| BBCSport | 3 | DP | 0.2500 | 0.0000 | 1 | True | calibrated |
| BBCSport | 3 | DP | 1.0000 | 0.0000 | 1 | True | calibrated |
| BBCSport | 3 | DP | 4.0000 | 0.0000 | 1 | True | calibrated |
| BBCSport | 4 | DP | 0.0500 | 0.0000 | 1 | True | calibrated |
| BBCSport | 4 | DP | 0.2500 | 0.0000 | 2 | True | calibrated |
| BBCSport | 4 | DP | 1.0000 | 0.0000 | 1 | True | calibrated |
| BBCSport | 4 | DP | 4.0000 | 0.0000 | 1 | True | calibrated |
| Caltech101-7 | 0 | DP | 0.0500 | 0.0000 | 1 | True | calibrated |
| Caltech101-7 | 0 | DP | 0.2500 | 0.0000 | 2 | True | calibrated |
| Caltech101-7 | 0 | DP | 1.0000 | 0.0000 | 4 | True | calibrated |
| Caltech101-7 | 0 | DP | 4.0000 | 0.0000 | 5 | True | calibrated |
| Caltech101-7 | 1 | DP | 0.0500 | 0.0000 | 1 | True | calibrated |
| Caltech101-7 | 1 | DP | 0.2500 | 0.0000 | 2 | True | calibrated |
| Caltech101-7 | 1 | DP | 1.0000 | 0.0000 | 2 | True | calibrated |
| Caltech101-7 | 1 | DP | 4.0000 | 0.0000 | 3 | True | calibrated |
| Caltech101-7 | 2 | DP | 0.0500 | 0.0000 | 2 | True | calibrated |
| Caltech101-7 | 2 | DP | 0.2500 | 0.0000 | 3 | True | calibrated |
| Caltech101-7 | 2 | DP | 1.0000 | 0.0000 | 4 | True | calibrated |
| Caltech101-7 | 2 | DP | 4.0000 | 0.0000 | 5 | True | calibrated |
| Caltech101-7 | 3 | DP | 0.0500 | 0.0000 | 2 | True | calibrated |
| Caltech101-7 | 3 | DP | 0.2500 | 0.0000 | 2 | True | calibrated |
| Caltech101-7 | 3 | DP | 1.0000 | 0.0000 | 3 | True | calibrated |
| Caltech101-7 | 3 | DP | 4.0000 | 0.0000 | 4 | True | calibrated |
| Caltech101-7 | 4 | DP | 0.0500 | 0.0000 | 2 | True | calibrated |
| Caltech101-7 | 4 | DP | 0.2500 | 0.0000 | 2 | True | calibrated |
| Caltech101-7 | 4 | DP | 1.0000 | 0.0000 | 3 | True | calibrated |
| Caltech101-7 | 4 | DP | 4.0000 | 0.0000 | 5 | True | calibrated |
| Handwritten | 0 | DP | 0.0500 | 0.0000 | 1 | True | calibrated |
| Handwritten | 0 | DP | 0.2500 | 0.0000 | 3 | True | calibrated |
| Handwritten | 0 | DP | 1.0000 | 0.0000 | 7 | True | calibrated |
| Handwritten | 0 | DP | 4.0000 | 0.0000 | 9 | True | calibrated |
| Handwritten | 1 | DP | 0.0500 | 0.0000 | 6 | True | calibrated |
| Handwritten | 1 | DP | 0.2500 | 0.0000 | 2 | True | calibrated |
| Handwritten | 1 | DP | 1.0000 | 0.0000 | 7 | True | calibrated |
| Handwritten | 2 | DP | 0.0500 | 0.0000 | 2 | True | calibrated |
| Handwritten | 2 | DP | 0.2500 | 0.0000 | 3 | True | calibrated |
| Handwritten | 2 | DP | 1.0000 | 0.0000 | 5 | True | calibrated |
| Handwritten | 2 | DP | 4.0000 | 0.0000 | 9 | True | calibrated |
| Handwritten | 3 | DP | 0.0500 | 0.0000 | 2 | True | calibrated |
| Handwritten | 3 | DP | 0.2500 | 0.0000 | 2 | True | calibrated |
| Handwritten | 3 | DP | 1.0000 | 0.0000 | 6 | True | calibrated |
| Handwritten | 3 | DP | 4.0000 | 0.0000 | 8 | True | calibrated |
| Handwritten | 4 | DP | 0.0500 | 0.0000 | 1 | True | calibrated |
| Handwritten | 4 | DP | 0.2500 | 0.0000 | 2 | True | calibrated |
| Handwritten | 4 | DP | 1.0000 | 0.0000 | 6 | True | calibrated |
| MNIST-10k | 0 | DP | 0.0500 | 0.0000 | 7 | True | calibrated |
| MNIST-10k | 1 | DP | 0.0500 | 0.0000 | 8 | True | calibrated |
| MNIST-10k | 2 | DP | 0.0500 | 0.0000 | 6 | True | calibrated |
| NUS-WIDE | 0 | PUBLIC | 0.0000 | 0.0000 | 11 | True | calibrated |
| NUS-WIDE | 0 | DP | 0.0500 | 0.0000 | 1 | True | calibrated |
| NUS-WIDE | 0 | DP | 0.2500 | 0.0000 | 1 | True | calibrated |
| NUS-WIDE | 0 | DP | 1.0000 | 0.0000 | 2 | True | calibrated |
| NUS-WIDE | 0 | DP | 4.0000 | 0.0000 | 7 | True | calibrated |
| NUS-WIDE | 0 | Q | 0.0000 | 0.1000 | 11 | True | calibrated |
| NUS-WIDE | 1 | DP | 0.0500 | 0.0000 | 1 | True | calibrated |
| NUS-WIDE | 1 | DP | 0.2500 | 0.0000 | 2 | True | calibrated |
| NUS-WIDE | 1 | DP | 1.0000 | 0.0000 | 3 | True | calibrated |
| NUS-WIDE | 1 | DP | 4.0000 | 0.0000 | 6 | True | calibrated |
| NUS-WIDE | 2 | PUBLIC | 0.0000 | 0.0000 | 11 | True | calibrated |
| NUS-WIDE | 2 | DP | 0.0500 | 0.0000 | 1 | True | calibrated |
| NUS-WIDE | 2 | DP | 0.2500 | 0.0000 | 2 | True | calibrated |
| NUS-WIDE | 2 | DP | 1.0000 | 0.0000 | 2 | True | calibrated |
| NUS-WIDE | 2 | DP | 4.0000 | 0.0000 | 5 | True | calibrated |
| NUS-WIDE | 3 | PUBLIC | 0.0000 | 0.0000 | 11 | True | calibrated |
| NUS-WIDE | 3 | DP | 0.0500 | 0.0000 | 1 | True | calibrated |
| NUS-WIDE | 3 | DP | 0.2500 | 0.0000 | 2 | True | calibrated |
| NUS-WIDE | 3 | DP | 1.0000 | 0.0000 | 2 | True | calibrated |
| NUS-WIDE | 3 | DP | 4.0000 | 0.0000 | 5 | True | calibrated |
| NUS-WIDE | 4 | PUBLIC | 0.0000 | 0.0000 | 11 | True | calibrated |
| NUS-WIDE | 4 | DP | 0.0500 | 0.0000 | 1 | True | calibrated |
| NUS-WIDE | 4 | DP | 0.2500 | 0.0000 | 1 | True | calibrated |
| NUS-WIDE | 4 | DP | 1.0000 | 0.0000 | 1 | True | calibrated |
| NUS-WIDE | 4 | DP | 4.0000 | 0.0000 | 7 | True | calibrated |
| OutdoorScene | 0 | DP | 0.0500 | 0.0000 | 2 | True | calibrated |
| OutdoorScene | 0 | DP | 0.2500 | 0.0000 | 3 | True | calibrated |
| OutdoorScene | 0 | DP | 1.0000 | 0.0000 | 5 | True | calibrated |
| OutdoorScene | 0 | DP | 4.0000 | 0.0000 | 7 | True | calibrated |
| OutdoorScene | 1 | DP | 0.0500 | 0.0000 | 2 | True | calibrated |
| OutdoorScene | 1 | DP | 0.2500 | 0.0000 | 3 | True | calibrated |
| OutdoorScene | 1 | DP | 1.0000 | 0.0000 | 5 | True | calibrated |
| OutdoorScene | 1 | DP | 4.0000 | 0.0000 | 7 | True | calibrated |
| OutdoorScene | 2 | DP | 0.0500 | 0.0000 | 2 | True | calibrated |
| OutdoorScene | 2 | DP | 0.2500 | 0.0000 | 4 | True | calibrated |
| OutdoorScene | 2 | DP | 1.0000 | 0.0000 | 4 | True | calibrated |
| OutdoorScene | 2 | DP | 4.0000 | 0.0000 | 7 | True | calibrated |
| OutdoorScene | 3 | DP | 0.0500 | 0.0000 | 2 | True | calibrated |
| OutdoorScene | 3 | DP | 0.2500 | 0.0000 | 3 | True | calibrated |
| OutdoorScene | 3 | DP | 1.0000 | 0.0000 | 5 | True | calibrated |
| OutdoorScene | 4 | DP | 0.0500 | 0.0000 | 1 | True | calibrated |
| OutdoorScene | 4 | DP | 0.2500 | 0.0000 | 4 | True | calibrated |
| OutdoorScene | 4 | DP | 1.0000 | 0.0000 | 3 | True | calibrated |
| OutdoorScene | 4 | DP | 4.0000 | 0.0000 | 6 | True | calibrated |

Fit records with converged=False: 122. The exact records are retained in fit_failures.csv; bounded L=1 updates are intentionally included rather than silently marked converged.


The DP accounting applies to the specified released model, not to the research diagnostics, true-label utility evaluations, private caches, or wall-clock side channels.

## Verified dataset provenance

Pinned source commit: `03ead31e6538322e4e0701c3c28a01595c1a015d`.
- ALOI.mat: `881eadc282966c16bb3b6b4cd795f851301fe78d5a8cda16d72e0808703ea105`
- BBCSport.mat: `98dbf2c405c132cc7e6558fd5da904626e7069915c510392e71baeaf4925d708`
- Caltech101-7.mat: `47ad154415474857dcc9ab9a03b507705cd96f821c5c889e7fa576e505cea78e`
- Handwritten.mat: `6092a69891afa22785bffd5a4348f52d49a764aa5d40751ec2c4dc0f6ed48a44`
- MNIST-10k.mat: `57b9fc39779df618a62ad0d0000c765630a9a655d97bc54ac91624e3108fa177`
- NUS-WIDE.mat: `f1171f38374ea3645975de25ebc4b71f077a4365270906d6aadfc76118b7cf84`
- OutdoorScene.mat: `dbe0406747008da96b88e9c3bfda166369acd883c92d93704ac1c458ab3b0498`

## Scaling

MNIST-10k, seeds 0–2, nested TRAIN subsets of 1000/2000/4000/6000; 5% random deletion; fixed m=5c=50. PUBLIC preprocessing is frozen. PUBLIC and DP rho=1 use ROW-DELETE; both Q grid scales are included. Timings include all algorithm work and use the same fixed spectral seed. Scaling is timing-only and does not fit new attack calibrations.


## Deletion stream

Handwritten and MNIST-10k, seeds 0–2, 50 seeded single-record requests. Every strategy is served without refreshing frozen anchors; Q continues on its fixed grids when triggered, and the nonprivate matched reference restarts from stored original initialisation with cumulative deleted initial points replaced. After request 50 both attacks compare the deleted records with 50 distinct NEVER controls matched to their original-model ambiguity gaps by minimum-cost assignment. Full per-request latency and rho_K=K²rho accounting are in stream.csv; final paired attack metrics are also in stream_attacks.csv. Bounds concern the final postdeletion model, not the historical transcript.


## Capacity sweep

NONPRIVATE on the five small datasets, five seeds, m in {2c,5c,10c,20c} capped at floor(n_train/5), duplicates removed. NO-UNLEARN and fresh full-output attacks use paired 5%/10% random deletions and controls. The m=5c cells reuse the identical main experiment. The lowest-capacity point is v2 MVFCM with c centres, reselected training-only m and v3 PUBLIC preprocessing/clipping; its original two-feature fuzzy LiRA is identified separately. Capacity calibration is checked independently at each model/capacity; uncalibrated cells are marked in capacity.csv and shown with open markers. No capacity cells enter the main calibrated headline mean.


## Decision

| criterion | passed | observed | threshold | notes |
| --- | --- | --- | --- | --- |
| C1 | False | 108/112 calibration cells pass | Every dataset/strategy/attack fresh AUC in [0.45,0.55] | Missing datasets or uncalibrated cells prevent a pass. |
| C2 | False | 3/7 datasets; ALOI:5.13x, BBCSport:1.91x, Caltech101-7:7.82x, Handwritten:2.88x, MNIST-10k:1.94x, NUS-WIDE:4.46x, OutdoorScene:7.26x | >=5x fresh TPR on >=4 of 7 datasets | Only calibrated FULL-attack cells count; both-zero TPR is not evidence of leakage. |
| C3-PUBLIC | True | excess AUC=0.000000; TPR ratio=1.000000; eligible cells=62 | excess AUC<=0.02 AND TPR<=1.5x own fresh | Pooled calibrated headline cells only. |
| C3-DP-rho1 | True | excess AUC=0.015867; TPR ratio=0.780277; eligible cells=62 | excess AUC<=0.02 AND TPR<=1.5x own fresh | Pooled calibrated headline cells only. |
| C3-Q-g0.1 | False | excess AUC=-0.000432; TPR ratio=1.536507; eligible cells=52 | excess AUC<=0.02 AND TPR<=1.5x own fresh | Pooled calibrated headline cells only. |
| C3-Q-g0.3 | False | excess AUC=0.006678; TPR ratio=1.817762; eligible cells=62 | excess AUC<=0.02 AND TPR<=1.5x own fresh | Pooled calibrated headline cells only. |
| C3 | False | 2/4 strategy/grid checks pass | All four C3 checks pass | — |
| C4-PUBLIC | True | macro mean ACC loss=0.021619; ALOI:+0.0082, BBCSport:+0.0448, Caltech101-7:+0.0208, Handwritten:-0.0205, MNIST-10k:-0.0107, NUS-WIDE:+0.0126, OutdoorScene:+0.0960 | Macro mean NONPRIVATE ACC minus PUBLIC <=0.03 across all 7 datasets | The brief does not specify PUBLIC pooling. C4 uses the macro mean and also reports the stricter per-dataset diagnostic separately. Utility alone is not privacy evidence. |
| D-PUBLIC-per-dataset | False | 5/7 datasets individually within 0.03 | All 7 individually within 0.03 | Diagnostic only; not an additional C4 gate. |
| C4-DP-rho1 | False | 2/7 datasets; ALOI:+0.5723, BBCSport:+0.0620, Caltech101-7:-0.1722, Handwritten:+0.3965, MNIST-10k:+0.0464, NUS-WIDE:+0.0989, OutdoorScene:+0.2207 | <0.05 ACC loss on >=4 of 7 datasets | — |
| C4 | False | PUBLIC=True; DP qualifying datasets=2/7 | Both C4 utility checks pass | — |
| C5 | False | scaling per-strategy/n medians={"('DP', 4000)": 4.8217, "('DP', 6000)": 9.5566, "('PUBLIC', 4000)": 4.9606, "('PUBLIC', 6000)": 9.3746}; stream median ratios=[('PUBLIC', 7.445303342877894), ('DP', 7.625595016073404)] | ROW >=10x at n=4000 and 6000; pooled median stream latency >=20x lower | PUBLIC and DP rho=1 both required. Timing evidence remains descriptive when attack calibration fails. |
