# Multi-view unlearning pilot v3

Status: First four datasets complete; forecast recorded

Command: `C:\Users\Kumail\AppData\Local\Programs\Python\Python311\python.exe experiments/run_pilot_v3.py --phase four`

Python `C:\Users\Kumail\AppData\Local\Programs\Python\Python311\python.exe`; versions `{'numpy': '1.26.4', 'scipy': '1.16.3', 'sklearn': '1.7.2', 'pandas': '2.3.3', 'matplotlib': '3.10.7', 'h5py': '3.15.1', 'pytest': '9.1.1'}`. CPU only; four workers, one BLAS/OpenMP thread per worker.

Stage wall clocks (seconds): `{'four': 186.82338990014978}`; total timed execution: 189.263 seconds.

Private master seed SHA-256 only: `b5907c947b4cab65fdea0f4b7c8946dc61d13e0aef6e7395ec2d09bea97b8fcb`. The seed is stored only in ignored private/master_seed.bin. Neither reports/CSVs nor attack code contain or read the secret. Training derives separate private HMAC-SHA256 streams for target, fresh, shadow, noise-floor and deletion-request scopes.

Limitation: the noise uses NumPy's Gaussian sampler, not a floating-point-safe DP sampler.

## Protocol

- Seeded, label-ignorant PUBLIC/TRAIN/NEVER splits are 20/60/20 percent (integer remainders go to NEVER). All z-score/TF-IDF and PCA/SVD fitting uses PUBLIC only. Dimensions above 50 use PCA(50); BBCSport uses TF-IDF/L2 then SVD(50). Radius is PUBLIC's 90th percentile norm; TRAIN and NEVER are clipped to it. PUBLIC anchor data itself is not clipped. Labels enter only evaluation; c comes from pinned dataset metadata.
- Main m=min(5c,floor(n_train/5)) is declared from metadata before feature fitting. It is fixed in deletions and shadows. The five small datasets use five seeds, 16 balanced-half shadows and ten anchor restarts; MNIST-10k and ALOI use three seeds, eight shadows and three anchor restarts.
- PUBLIC anchors are fitted once per dataset/seed on PUBLIC and frozen. Every method, FRESH included, uses the same spectral seed within a comparison. Private fits use fresh starts, Gaussian streams or grid offsets. Five independent noise-floor fits change fitting and spectral seeds; frozen PUBLIC anchors/preprocessing remain fixed protocol inputs. Pairwise noise-floor ARI and each method's mean agreement with those five fits are retained.
- Gaussian DP-Lloyd runs five iterations with add/remove sensitivity R_v for the concatenated per-anchor sums and 1 for counts. Each view/iteration spends rho/(5V), split equally across sum and count mechanisms. Counts below 5 retain the old centre; all centres are projected onto R_v. epsilon=rho+2*sqrt(rho*ln(1e5)). For K deleted records, the anchor residual-trace bound uses rho_K=K^2*rho. This is not a DP claim for remaining training points, nor for historical models/entire stream transcripts that still contained subsequently deleted points.
- Q uses five Lloyd updates from PUBLIC initialisation and a shared per-coordinate uniform grid offset per view/iteration. Its fixed-grid deletion is exact by subtracting stored sums/counts up to the first changed quantised centre, then continuing on retained data with the same offsets. Fresh Q uses new offsets. Trigger rate counts deletion requests (batch requests in the pilot, single records in the stream). This implements the specified quantised baseline; it is not a reproduction of every theorem/engineering detail in Ginart et al.
- Cross-view anchor indices are aligned by retained assignment overlap/Hungarian matching. Sparse per-view rows and cached Bv.T@Bu matrices permit exact deleted-row subtraction. Alignment is rerun, fusion is warm-started, and S0 is assembled from the cross-view matrices. Thus a weight change need not reconstruct every row or scan n*m*m work.
- Fusion optimises the smoothed robust graph-disagreement objective on a V-by-V Gram matrix, using weight tolerance 1e-11 and smoothing trace(Gram)*1e-10. S0 and labels are tested against from-scratch rebuilding. Floating-point exactness means the stated 1e-8/1e-6 numerical tolerances, not bitwise identity of every floating value.
- Spectral clustering uses the top c normalised-adjacency eigenvectors and spectral KMeans(n_init=20). Labels use weighted anchor votes as in v2. Both training and query rows also use the same normalised b@anchor-eigenvector embedding for the released spectral-margin statistic.
- Nonprivate fidelity uses matched initialisation (deleted initial points replaced by nearest retained points); Q fidelity uses the original PUBLIC initialisation/offsets. PUBLIC/DP headline fidelity follows the requested comparison to own fresh retraining. Conditional same-anchor fidelity is retained separately. Every strategy's privacy reference is its own FRESH with new data-touching randomness. Full v2 columns remain present; fuzzy-only errors are blank for graph models.
- Profiles separate anchor fitting, alignment, row/cross-statistic construction, fusion/iteration count, eigendecomposition, spectral KMeans and label assignment. Timers exclude loading, preprocessing, shadow calibration, and attacks; seed/cache operations and model copying are included in the measured method call. Public anchor setup is cached and shared like preprocessing.

## Attack and calibration

- The shadow pool is TRAIN union NEVER, paired random halves so every point is IN in exactly half. Spectral seeds follow the fixed comparison seed. Per-point IN/OUT means and globally pooled per-feature IN/OUT residual variances use the v2 fixed-variance LiRA rule (minimum variance 1e-6). Numerically constant features are treated as exactly constant to avoid artificial round-off evidence.
- Anchor attack uses mean_v log nearest-anchor distance. Full attack adds mean_v log sixth-nearest distance, log largest consensus-row entry, and the second-minus-first distance to released spectral centroids after the common sample embedding. Scores sum feature log-likelihood ratios; no post-hoc AUC sign reversal is made.
- Main calibration averages own-FRESH AUC over all seeds and random 5%/10% cells for each dataset/strategy/hyperparameter/attack. Passing is abs(mean-.5)<=.05. Pending or failing cells are marked in all applicable tables; failing cells remain in raw outputs but are excluded from every headline mean. Calibration failure is a reported result, not a reason to stop.
- Random controls are seeded NEVER subsets. Adversarial deletion and controls use the same smallest top-two membership-gap rule. TPR is the maximum empirical ROC TPR at FPR <=1%/5%, without interpolation. Small control groups have coarse FPR resolution. Paired excess AUC/TPR subtract the exact same setting/seed's own-FRESH value.

## Base health

| dataset | strategy | rho | g_scale | calibration_status | acc | nmi | ari | occupied_clusters | effective_clusters | max_membership | converged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BBCSport | DP | 0.0500 | 0.0000 | calibrated | 0.3595 | 0.0068 | 0.0009 | 1.8000 | 1.0000 | 0.8413 | 1.0000 |
| BBCSport | DP | 0.2500 | 0.0000 | calibrated | 0.3589 | 0.0012 | 0.0001 | 1.2000 | 1.0000 | 0.9099 | 1.0000 |
| BBCSport | DP | 1.0000 | 0.0000 | calibrated | 0.3589 | 0.0012 | 0.0000 | 1.2000 | 1.0000 | 0.9389 | 1.0000 |
| BBCSport | DP | 4.0000 | 0.0000 | calibrated | 0.3583 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.9581 | 1.0000 |
| BBCSport | NONPRIVATE | 0.0000 | 0.0000 | calibrated | 0.4209 | 0.1413 | 0.0442 | 5.0000 | 2.4000 | 0.9588 | 1.0000 |
| BBCSport | PUBLIC | 0.0000 | 0.0000 | calibrated | 0.3761 | 0.0627 | 0.0099 | 4.0000 | 2.6000 | 0.8841 | 1.0000 |
| BBCSport | Q | 0.0000 | 0.1000 | uncalibrated | 0.5779 | 0.4197 | 0.2236 | 5.0000 | 4.8000 | 0.7887 | 1.0000 |
| BBCSport | Q | 0.0000 | 0.3000 | calibrated | 0.5086 | 0.3377 | 0.1260 | 5.0000 | 4.4000 | 0.8156 | 1.0000 |
| Caltech101-7 | DP | 0.0500 | 0.0000 | calibrated | 0.5367 | 0.0055 | 0.0027 | 1.6000 | 1.0000 | 0.6459 | 1.0000 |
| Caltech101-7 | DP | 0.2500 | 0.0000 | calibrated | 0.6837 | 0.2847 | 0.3339 | 2.2000 | 2.0000 | 0.5466 | 1.0000 |
| Caltech101-7 | DP | 1.0000 | 0.0000 | calibrated | 0.7251 | 0.4621 | 0.5148 | 3.2000 | 3.2000 | 0.4712 | 1.0000 |
| Caltech101-7 | DP | 4.0000 | 0.0000 | calibrated | 0.6360 | 0.4474 | 0.4440 | 4.4000 | 4.2000 | 0.4771 | 1.0000 |
| Caltech101-7 | NONPRIVATE | 0.0000 | 0.0000 | calibrated | 0.5529 | 0.5439 | 0.4253 | 7.0000 | 7.0000 | 0.6352 | 1.0000 |
| Caltech101-7 | PUBLIC | 0.0000 | 0.0000 | calibrated | 0.5321 | 0.4969 | 0.3802 | 7.0000 | 6.8000 | 0.5899 | 1.0000 |
| Caltech101-7 | Q | 0.0000 | 0.1000 | calibrated | 0.5367 | 0.5358 | 0.4084 | 7.0000 | 7.0000 | 0.6043 | 1.0000 |
| Caltech101-7 | Q | 0.0000 | 0.3000 | calibrated | 0.5262 | 0.5040 | 0.3854 | 7.0000 | 7.0000 | 0.5987 | 1.0000 |
| Handwritten | DP | 0.0500 | 0.0000 | calibrated | 0.1405 | 0.0573 | 0.0064 | 2.4000 | 1.8000 | 0.5087 | 1.0000 |
| Handwritten | DP | 0.2500 | 0.0000 | calibrated | 0.2155 | 0.2790 | 0.0879 | 2.4000 | 2.4000 | 0.4573 | 1.0000 |
| Handwritten | DP | 1.0000 | 0.0000 | calibrated | 0.4455 | 0.5361 | 0.3098 | 6.2000 | 5.6000 | 0.3626 | 1.0000 |
| Handwritten | DP | 4.0000 | 0.0000 | calibrated | 0.7788 | 0.7920 | 0.6825 | 9.2000 | 9.0000 | 0.4349 | 1.0000 |
| Handwritten | NONPRIVATE | 0.0000 | 0.0000 | calibrated | 0.8420 | 0.8439 | 0.7836 | 10.0000 | 10.0000 | 0.6765 | 1.0000 |
| Handwritten | PUBLIC | 0.0000 | 0.0000 | calibrated | 0.8625 | 0.8423 | 0.7869 | 10.0000 | 10.0000 | 0.6343 | 1.0000 |
| Handwritten | Q | 0.0000 | 0.1000 | calibrated | 0.8633 | 0.8383 | 0.7850 | 10.0000 | 10.0000 | 0.6611 | 1.0000 |
| Handwritten | Q | 0.0000 | 0.3000 | calibrated | 0.8897 | 0.8550 | 0.8101 | 10.0000 | 10.0000 | 0.6579 | 1.0000 |
| OutdoorScene | DP | 0.0500 | 0.0000 | calibrated | 0.2057 | 0.0909 | 0.0297 | 1.8000 | 1.6000 | 0.6110 | 1.0000 |
| OutdoorScene | DP | 0.2500 | 0.0000 | calibrated | 0.3694 | 0.3252 | 0.1767 | 3.4000 | 3.4000 | 0.4501 | 1.0000 |
| OutdoorScene | DP | 1.0000 | 0.0000 | calibrated | 0.4406 | 0.3951 | 0.2674 | 4.6000 | 4.6000 | 0.4388 | 1.0000 |
| OutdoorScene | DP | 4.0000 | 0.0000 | calibrated | 0.5237 | 0.4536 | 0.3102 | 6.8000 | 6.4000 | 0.4544 | 1.0000 |
| OutdoorScene | NONPRIVATE | 0.0000 | 0.0000 | calibrated | 0.6578 | 0.5451 | 0.4485 | 8.0000 | 8.0000 | 0.5345 | 1.0000 |
| OutdoorScene | PUBLIC | 0.0000 | 0.0000 | calibrated | 0.5618 | 0.4861 | 0.3546 | 8.0000 | 7.8000 | 0.5126 | 1.0000 |
| OutdoorScene | Q | 0.0000 | 0.1000 | calibrated | 0.6210 | 0.5319 | 0.4263 | 8.0000 | 7.8000 | 0.5186 | 1.0000 |
| OutdoorScene | Q | 0.0000 | 0.3000 | calibrated | 0.6270 | 0.5300 | 0.4195 | 8.0000 | 8.0000 | 0.5344 | 1.0000 |

## Calibration

| dataset | strategy | rho | g_scale | n_anchors | attack | fresh_auc | fresh_tpr_at_1fpr | n_seeds | n_cells | calibrated | calibration_status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BBCSport | DP | 0.0500 | 0.0000 | 25 | anchor | 0.5232 | 0.0396 | 5 | 10 | True | calibrated |
| BBCSport | DP | 0.0500 | 0.0000 | 25 | full | 0.5219 | 0.0553 | 5 | 10 | True | calibrated |
| BBCSport | DP | 0.2500 | 0.0000 | 25 | anchor | 0.4972 | 0.0778 | 5 | 10 | True | calibrated |
| BBCSport | DP | 0.2500 | 0.0000 | 25 | full | 0.5447 | 0.0775 | 5 | 10 | True | calibrated |
| BBCSport | DP | 1.0000 | 0.0000 | 25 | anchor | 0.5089 | 0.0553 | 5 | 10 | True | calibrated |
| BBCSport | DP | 1.0000 | 0.0000 | 25 | full | 0.4569 | 0.0496 | 5 | 10 | True | calibrated |
| BBCSport | DP | 4.0000 | 0.0000 | 25 | anchor | 0.5259 | 0.0676 | 5 | 10 | True | calibrated |
| BBCSport | DP | 4.0000 | 0.0000 | 25 | full | 0.4853 | 0.0428 | 5 | 10 | True | calibrated |
| BBCSport | NONPRIVATE | 0.0000 | 0.0000 | 25 | anchor | 0.4224 | 0.0186 | 5 | 10 | False | uncalibrated |
| BBCSport | NONPRIVATE | 0.0000 | 0.0000 | 25 | full | 0.5400 | 0.0498 | 5 | 10 | True | calibrated |
| BBCSport | PUBLIC | 0.0000 | 0.0000 | 25 | anchor | 0.5000 | 0.0000 | 5 | 10 | True | calibrated |
| BBCSport | PUBLIC | 0.0000 | 0.0000 | 25 | full | 0.5171 | 0.0525 | 5 | 10 | True | calibrated |
| BBCSport | Q | 0.0000 | 0.1000 | 25 | anchor | 0.4096 | 0.0153 | 5 | 10 | False | uncalibrated |
| BBCSport | Q | 0.0000 | 0.1000 | 25 | full | 0.4497 | 0.0155 | 5 | 10 | False | uncalibrated |
| BBCSport | Q | 0.0000 | 0.3000 | 25 | anchor | 0.4378 | 0.0093 | 5 | 10 | False | uncalibrated |
| BBCSport | Q | 0.0000 | 0.3000 | 25 | full | 0.4883 | 0.0093 | 5 | 10 | True | calibrated |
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
| OutdoorScene | DP | 0.0500 | 0.0000 | 40 | anchor | 0.4954 | 0.0211 | 5 | 10 | True | calibrated |
| OutdoorScene | DP | 0.0500 | 0.0000 | 40 | full | 0.4771 | 0.0173 | 5 | 10 | True | calibrated |
| OutdoorScene | DP | 0.2500 | 0.0000 | 40 | anchor | 0.5285 | 0.0167 | 5 | 10 | True | calibrated |
| OutdoorScene | DP | 0.2500 | 0.0000 | 40 | full | 0.5159 | 0.0192 | 5 | 10 | True | calibrated |
| OutdoorScene | DP | 1.0000 | 0.0000 | 40 | anchor | 0.4851 | 0.0068 | 5 | 10 | True | calibrated |
| OutdoorScene | DP | 1.0000 | 0.0000 | 40 | full | 0.4917 | 0.0112 | 5 | 10 | True | calibrated |
| OutdoorScene | DP | 4.0000 | 0.0000 | 40 | anchor | 0.4916 | 0.0111 | 5 | 10 | True | calibrated |
| OutdoorScene | DP | 4.0000 | 0.0000 | 40 | full | 0.4891 | 0.0087 | 5 | 10 | True | calibrated |
| OutdoorScene | NONPRIVATE | 0.0000 | 0.0000 | 40 | anchor | 0.4854 | 0.0074 | 5 | 10 | True | calibrated |
| OutdoorScene | NONPRIVATE | 0.0000 | 0.0000 | 40 | full | 0.4922 | 0.0093 | 5 | 10 | True | calibrated |
| OutdoorScene | PUBLIC | 0.0000 | 0.0000 | 40 | anchor | 0.5000 | 0.0000 | 5 | 10 | True | calibrated |
| OutdoorScene | PUBLIC | 0.0000 | 0.0000 | 40 | full | 0.4965 | 0.0087 | 5 | 10 | True | calibrated |
| OutdoorScene | Q | 0.0000 | 0.1000 | 40 | anchor | 0.4981 | 0.0142 | 5 | 10 | True | calibrated |
| OutdoorScene | Q | 0.0000 | 0.1000 | 40 | full | 0.5068 | 0.0161 | 5 | 10 | True | calibrated |
| OutdoorScene | Q | 0.0000 | 0.3000 | 40 | anchor | 0.5086 | 0.0111 | 5 | 10 | True | calibrated |
| OutdoorScene | Q | 0.0000 | 0.3000 | 40 | full | 0.5196 | 0.0117 | 5 | 10 | True | calibrated |

## Headline (FULL attack; random 5%/10%; calibrated cells only)

| strategy | rho | g_scale | method | fidelity | fidelity_ari_matched | fidelity_ari | noise_floor_ari | fidelity_vs_noise | speedup_vs_np_matched | speedup_vs_own_fresh | lira_auc | tpr_at_1fpr | tpr_at_5fpr | excess_auc_vs_fresh | excess_tpr_at_1fpr | trigger_rate | n_eligible | n_total | n_datasets | calibration_status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DP | 0.0500 | 0.0000 | FRESH-RETRAIN | 1.0000 | 0.2912 | 1.0000 | 0.4137 | 0.4219 | 0.7407 | 1.0000 | 0.4955 | 0.0295 | 0.0640 | 0.0000 | 0.0000 | 0.0000 | 40 | 40 | 4 | calibrated subset |
| DP | 0.0500 | 0.0000 | NO-UNLEARN | 0.2744 | 0.6894 | 0.2744 | 0.4137 | 0.3107 | 544.1047 | 717.3832 | 0.5064 | 0.0179 | 0.0554 | 0.0109 | -0.0116 | 0.0000 | 40 | 40 | 4 | calibrated subset |
| DP | 0.0500 | 0.0000 | ROW-DELETE | 0.2912 | 1.0000 | 0.2912 | 0.4137 | 0.3598 | 2.7007 | 3.5707 | 0.5012 | 0.0193 | 0.0610 | 0.0057 | -0.0101 | 0.0000 | 40 | 40 | 4 | calibrated subset |
| DP | 0.2500 | 0.0000 | FRESH-RETRAIN | 1.0000 | 0.3068 | 1.0000 | 0.4240 | 0.3963 | 0.7435 | 1.0000 | 0.5221 | 0.0319 | 0.0707 | 0.0000 | 0.0000 | 0.0000 | 40 | 40 | 4 | calibrated subset |
| DP | 0.2500 | 0.0000 | NO-UNLEARN | 0.3260 | 0.8160 | 0.3260 | 0.4240 | 0.4018 | 543.3364 | 728.4727 | 0.5093 | 0.0328 | 0.0767 | -0.0128 | 0.0009 | 0.0000 | 40 | 40 | 4 | calibrated subset |
| DP | 0.2500 | 0.0000 | ROW-DELETE | 0.3068 | 1.0000 | 0.3068 | 0.4240 | 0.3972 | 2.6823 | 3.5476 | 0.5100 | 0.0325 | 0.0744 | -0.0121 | 0.0006 | 0.0000 | 40 | 40 | 4 | calibrated subset |
| DP | 1.0000 | 0.0000 | FRESH-RETRAIN | 1.0000 | 0.4454 | 1.0000 | 0.4951 | 0.4825 | 0.7425 | 1.0000 | 0.4718 | 0.0251 | 0.0496 | 0.0000 | 0.0000 | 0.0000 | 40 | 40 | 4 | calibrated subset |
| DP | 1.0000 | 0.0000 | NO-UNLEARN | 0.4650 | 0.8118 | 0.4650 | 0.4951 | 0.5117 | 551.2419 | 726.1051 | 0.4863 | 0.0208 | 0.0565 | 0.0145 | -0.0043 | 0.0000 | 40 | 40 | 4 | calibrated subset |
| DP | 1.0000 | 0.0000 | ROW-DELETE | 0.4454 | 1.0000 | 0.4454 | 0.4951 | 0.4958 | 2.7733 | 3.6541 | 0.4966 | 0.0193 | 0.0546 | 0.0248 | -0.0058 | 0.0000 | 40 | 40 | 4 | calibrated subset |
| DP | 4.0000 | 0.0000 | FRESH-RETRAIN | 1.0000 | 0.6210 | 1.0000 | 0.5790 | 0.5818 | 0.7383 | 1.0000 | 0.5024 | 0.0218 | 0.0633 | 0.0000 | 0.0000 | 0.0000 | 40 | 40 | 4 | calibrated subset |
| DP | 4.0000 | 0.0000 | NO-UNLEARN | 0.6263 | 0.8710 | 0.6263 | 0.5790 | 0.6174 | 573.4255 | 761.0456 | 0.5005 | 0.0193 | 0.0577 | -0.0019 | -0.0025 | 0.0000 | 40 | 40 | 4 | calibrated subset |
| DP | 4.0000 | 0.0000 | ROW-DELETE | 0.6206 | 0.9949 | 0.6206 | 0.5790 | 0.6098 | 2.7520 | 3.6569 | 0.5046 | 0.0193 | 0.0566 | 0.0021 | -0.0024 | 0.0000 | 40 | 40 | 4 | calibrated subset |
| NONPRIVATE | 0.0000 | 0.0000 | ANCHOR-DOWNDATE | 0.7651 | 0.7651 | 0.6177 | 0.6430 | 0.6351 | 1.4662 | 11.9860 | 0.5412 | 0.0262 | 0.0826 | 0.0312 | 0.0049 | 0.0000 | 40 | 40 | 4 | calibrated subset |
| NONPRIVATE | 0.0000 | 0.0000 | FRESH-RETRAIN | 0.6126 | 0.6126 | 1.0000 | 0.6430 | 0.6408 | 0.1258 | 1.0000 | 0.5101 | 0.0212 | 0.0622 | 0.0000 | 0.0000 | 0.0000 | 40 | 40 | 4 | calibrated subset |
| NONPRIVATE | 0.0000 | 0.0000 | GRAPH-DOWNDATE | 0.7480 | 0.7480 | 0.6226 | 0.6430 | 0.6399 | 2.7107 | 22.4416 | 0.6366 | 0.0657 | 0.1704 | 0.1265 | 0.0444 | 0.0000 | 40 | 40 | 4 | calibrated subset |
| NONPRIVATE | 0.0000 | 0.0000 | MATCHED-RETRAIN | 1.0000 | 1.0000 | 0.6126 | 0.6430 | 0.6423 | 1.0000 | 8.1050 | 0.5185 | 0.0253 | 0.0749 | 0.0084 | 0.0041 | 0.0000 | 40 | 40 | 4 | calibrated subset |
| NONPRIVATE | 0.0000 | 0.0000 | NO-UNLEARN | 0.6783 | 0.6783 | 0.6016 | 0.6430 | 0.6141 | 392.5127 | 3189.9818 | 0.6352 | 0.0747 | 0.1808 | 0.1252 | 0.0535 | 0.0000 | 40 | 40 | 4 | calibrated subset |
| NONPRIVATE | 0.0000 | 0.0000 | WARM-START | 0.7553 | 0.7553 | 0.6186 | 0.6430 | 0.6290 | 1.1466 | 9.3344 | 0.5331 | 0.0285 | 0.0806 | 0.0231 | 0.0073 | 0.0000 | 40 | 40 | 4 | calibrated subset |
| PUBLIC | 0.0000 | 0.0000 | FRESH-RETRAIN | 1.0000 | 1.0000 | 1.0000 | 0.9275 | 0.9134 | 1.8044 | 1.0000 | 0.5012 | 0.0221 | 0.0682 | 0.0000 | 0.0000 | 0.0000 | 40 | 40 | 4 | calibrated subset |
| PUBLIC | 0.0000 | 0.0000 | NO-UNLEARN | 0.8226 | 0.8226 | 0.8226 | 0.9275 | 0.8274 | 544.5335 | 295.9504 | 0.5290 | 0.0306 | 0.0749 | 0.0278 | 0.0085 | 0.0000 | 40 | 40 | 4 | calibrated subset |
| PUBLIC | 0.0000 | 0.0000 | ROW-DELETE | 0.9987 | 0.9987 | 0.9987 | 0.9275 | 0.9126 | 2.7408 | 1.4882 | 0.4995 | 0.0205 | 0.0666 | -0.0017 | -0.0016 | 0.0000 | 40 | 40 | 4 | calibrated subset |
| Q | 0.0000 | 0.1000 | FRESH-RETRAIN | 0.6742 | 0.6742 | 1.0000 | 0.6694 | 0.6711 | 0.7923 | 1.0000 | 0.5048 | 0.0136 | 0.0577 | 0.0000 | 0.0000 | 0.0000 | 30 | 40 | 3 | calibrated subset |
| Q | 0.0000 | 0.1000 | NO-UNLEARN | 0.7496 | 0.7496 | 0.6843 | 0.6694 | 0.6769 | 263.2405 | 320.0802 | 0.6704 | 0.0672 | 0.1937 | 0.1656 | 0.0537 | 0.0000 | 30 | 40 | 3 | calibrated subset |
| Q | 0.0000 | 0.1000 | Q-DELETE | 1.0000 | 1.0000 | 0.6742 | 0.6694 | 0.6703 | 1.1171 | 1.4156 | 0.5094 | 0.0248 | 0.0644 | 0.0047 | 0.0112 | 1.0000 | 30 | 40 | 3 | calibrated subset |
| Q | 0.0000 | 0.3000 | FRESH-RETRAIN | 0.6142 | 0.6142 | 1.0000 | 0.6309 | 0.6345 | 0.7467 | 1.0000 | 0.5029 | 0.0107 | 0.0546 | 0.0000 | 0.0000 | 0.0000 | 40 | 40 | 4 | calibrated subset |
| Q | 0.0000 | 0.3000 | NO-UNLEARN | 0.7027 | 0.7027 | 0.6147 | 0.6309 | 0.6291 | 241.9640 | 316.3238 | 0.6567 | 0.0931 | 0.1993 | 0.1538 | 0.0824 | 0.0000 | 40 | 40 | 4 | calibrated subset |
| Q | 0.0000 | 0.3000 | Q-DELETE | 1.0000 | 1.0000 | 0.6142 | 0.6309 | 0.6234 | 1.0601 | 1.4267 | 0.5109 | 0.0279 | 0.0636 | 0.0080 | 0.0173 | 1.0000 | 40 | 40 | 4 | calibrated subset |

## Reductions, skips and health failures

- Health exceptions: 79 fits with nonconvergence or fewer occupied sample clusters than c. Every row is in health_failures.csv; all base fits remain in base_health.csv.
- Runtime forecast: `{'per_context_median_seconds': 37.595322750043124, 'remaining_seconds': {'MNIST-10k': 140.98246031266171, 'scaling': 75.19064550008625, 'stream': 225.57193650025874, 'NUS-WIDE': 70.49123015633086, 'capacity': 451.1438730005175, 'ALOI': 1832.7719840646023}, 'total_seconds': 2982.975519434607, 'budget_seconds': 28800}`

Only the pinned dataset repository was used for network access. No package was installed. V1/v2 preservation is checked against preservation.json, including all existing result/cache files.
