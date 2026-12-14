# Multi-view unlearning pilot v2

Status: Complete: pilot, scaling, and MATLAB RCAGL comparison

Command: `C:\Users\Kumail\AppData\Local\Programs\Python\Python311\python.exe experiments/run_pilot_v2.py --workers 4`

Python: `C:\Users\Kumail\AppData\Local\Programs\Python\Python311\python.exe`. CPU workers: 4; one BLAS/OpenMP thread per worker.

Library versions: `{'numpy': '1.26.4', 'scipy': '1.16.3', 'sklearn': '1.7.2', 'pandas': '2.3.3', 'matplotlib': '3.10.7', 'h5py': '3.15.1', 'pytest': '9.1.1'}`.

Validation: 46 pytest tests passed; 2980 pilot rows, 120 scaling rows, 240 RCAGL trials and 20 selected baselines audited; all 54 pre-existing v1 file hashes unchanged.

Rows: 2980; shadows per model/dataset/seed: 16; seeds: 0–4.

Full-run wall clock: 916.265 seconds; original health preparation: 44.174 seconds. Phase times are in run_manifest.json.

## Base health (mean over seeds; m values list the training-only choices)

| dataset | model | acc | nmi | ari | chosen_m | effective_clusters | max_membership | converged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BBCSport | MVAG | 0.5890 | 0.4762 | 0.3116 | — | 4.2000 | 0.8508 | True |
| BBCSport | MVFCM | 0.6915 | 0.6075 | 0.5022 | 1.05,1.1 | 4.6000 | 0.6922 | True |
| BBCSport | RCAGL | 0.7871 | 0.6809 | 0.5872 | — | 5.0000 | — | True |
| Caltech101-7 | MVAG | 0.5942 | 0.5778 | 0.4737 | — | 7.0000 | 0.7647 | True |
| Caltech101-7 | MVFCM | 0.3462 | 0.3226 | 0.2161 | 1.5 | 7.0000 | 0.5540 | True |
| Caltech101-7 | RCAGL | 0.9120 | 0.7753 | 0.8772 | — | 7.0000 | — | True |
| Handwritten | MVAG | 0.8396 | 0.8696 | 0.8060 | — | 10.0000 | 0.8048 | True |
| Handwritten | MVFCM | 0.6474 | 0.6629 | 0.5231 | 2 | 10.0000 | 0.7351 | True |
| Handwritten | RCAGL | 0.9019 | 0.8274 | 0.7964 | — | 10.0000 | — | True |
| OutdoorScene | MVAG | 0.6251 | 0.5586 | 0.4514 | — | 8.0000 | 0.6325 | True |
| OutdoorScene | MVFCM | 0.4327 | 0.3714 | 0.2533 | 1.2 | 8.0000 | 0.5259 | True |
| OutdoorScene | RCAGL | 0.5580 | 0.4172 | 0.3365 | — | 8.0000 | — | True |

## Headline: random deletion at 5% and 10% only

| model | method | budget | fidelity_ari_matched | noise_floor_ari | speedup | speedup_matched | mia_auc | lira_auc | tpr_at_1fpr | tpr_at_5fpr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MVAG | ANCHOR-DOWNDATE | 1 | 0.8081 | 0.6554 | 9.1108 | 1.1471 | 0.5621 | 0.5519 | 0.0642 | 0.1587 |
| MVAG | ANCHOR-DOWNDATE | 3 | 0.8012 | 0.6554 | 7.0650 | 0.8794 | 0.5637 | 0.5496 | 0.0628 | 0.1557 |
| MVAG | FRESH-RETRAIN | 0 | 0.6661 | 0.6554 | 1.0000 | 0.1296 | 0.5989 | 0.4253 | 0.0201 | 0.0573 |
| MVAG | GRAPH-DOWNDATE | 0 | 0.8261 | 0.6554 | 19.9092 | 2.5651 | 0.6424 | 0.8809 | 0.4542 | 0.6656 |
| MVAG | MATCHED-RETRAIN | 0 | 1.0000 | 0.6554 | 7.9135 | 1.0000 | 0.5663 | 0.4883 | 0.0452 | 0.1027 |
| MVAG | NO-UNLEARN | 0 | 0.7765 | 0.6554 | 627.9661 | 82.1394 | 0.6542 | 0.8809 | 0.4542 | 0.6660 |
| MVAG | WARM-START | 0 | 0.8077 | 0.6554 | 8.1008 | 1.0299 | 0.5648 | 0.5493 | 0.0632 | 0.1552 |
| MVFCM | FRESH-RETRAIN | 0 | 0.8204 | 0.8490 | 1.0000 | 1.0743 | 0.6006 | 0.4750 | 0.0147 | 0.0495 |
| MVFCM | MATCHED-RETRAIN | 0 | 1.0000 | 0.8490 | 1.1484 | 1.0000 | 0.5989 | 0.4824 | 0.0174 | 0.0503 |
| MVFCM | NO-UNLEARN | 0 | 0.8973 | 0.8490 | 299.6926 | 281.7367 | 0.6007 | 0.4877 | 0.0198 | 0.0504 |
| MVFCM | STAT-DOWNDATE | 1 | 0.9041 | 0.8490 | 43.8907 | 42.5424 | 0.6020 | 0.4818 | 0.0201 | 0.0504 |
| MVFCM | STAT-DOWNDATE | 3 | 0.9119 | 0.8490 | 21.5488 | 20.1785 | 0.6024 | 0.4806 | 0.0193 | 0.0502 |
| MVFCM | STAT-DOWNDATE | 5 | 0.9158 | 0.8490 | 14.0735 | 12.7401 | 0.6024 | 0.4805 | 0.0200 | 0.0498 |
| MVFCM | WARM-START | 0 | 0.9352 | 0.8490 | 4.9040 | 3.9241 | 0.5990 | 0.4758 | 0.0161 | 0.0470 |

speedup retains v1 semantics (fresh-retrain time / method time); speedup_matched uses matched-retrain time. The speed/fidelity plots use the matched denominator. A fresh fit uses ten anchor initialisations, whereas matched and warm fits use one specified initialisation. Both ratios are needed to separate this cost from deletion work. Summary.csv gives means and sample SD per dataset/condition across five seeds. Adversarial results are separate.

## Interpretation of the headline measurements

- MVFCM STAT-DOWNDATE budget=3: mean matched ARI 0.9119, fresh-solution noise floor 0.8490; median speed-up vs matched retraining 16.52x (mean 20.18x). Mean LiRA AUC 0.4806 vs matched reference 0.4824.
- MVAG ANCHOR-DOWNDATE budget=1: mean matched ARI 0.8081, fresh-solution noise floor 0.6554; median speed-up vs matched retraining 1.13x (mean 1.15x). Mean LiRA AUC 0.5519 vs matched reference 0.4883.
- MVAG ANCHOR-DOWNDATE budget=3: mean matched ARI 0.8012, fresh-solution noise floor 0.6554; median speed-up vs matched retraining 0.81x (mean 0.88x). Mean LiRA AUC 0.5496 vs matched reference 0.4883.
- MVAG GRAPH-DOWNDATE: mean matched ARI 0.8261, fresh-solution noise floor 0.6554; median speed-up vs matched retraining 2.66x (mean 2.57x). Mean LiRA AUC 0.8809 vs matched reference 0.4883.
- These are empirical comparisons, not a deletion/privacy guarantee. AUC below 0.5 is retained with the predefined IN-minus-OUT score orientation; it is not post-hoc flipped. Matched references can still differ from warm-start local optima. Health failures, convergence flags, per-dataset variation, and uncertainty should be read with the pooled means.

## Protocol and scope

- v1 source and results are preserved. v1_preservation.json hashes the pre-existing files; preservation is checked at the end. New modules are under v2/ and all new measurements under results/v2/. No installation or deletion is performed.
- The same seeded 80/20 split as v1 is used. Numeric views are training-z-scored then reduced to 50 PCA components when dimensionality exceeds 50. BBCSport uses training-fitted TF-IDF/L2 then 50-component TruncatedSVD. PCA/SVD is explicitly seeded. The transformed coordinates are frozen for target methods and attacker shadows. The scope is clusterer unlearning, not unlearning preprocessing.
- m is selected separately within each dataset/seed training split, never using labels or held-out data: largest value in {1.05,1.1,1.2,1.3,1.5,2} meeting confidence >1.5/c and all c clusters having >=1% argmax assignments. Per-split selection avoids using one split's holdout to tune another. If none qualifies, m=1.05 is run and the health failure is retained explicitly.
- MVFCM stops at relative objective change <1e-7 OR max membership change <1e-5, with 1000 iterations maximum. The full fuzzifier search and every model fit have convergence, iteration count, and final objective diagnostics.
- MVAG uses ten explicit seeded k-means++/Lloyd restarts per view, retaining the winning initial centres, and spectral KMeans n_init=20. To make averaging independently fitted graphs meaningful, anchors are aligned across views by Hungarian overlap of hard assignments. The corresponding initial centres are permuted as well. Matched/warm fits preserve that indexing.
- Auto-weighting minimises sum_v sqrt(||Bv-B||_F^2 + 1e-12) by iterated weighted consensus: w_v proportional to 1/sqrt(per-view squared graph disagreement + 1e-12). This explicitly defines the graph loss. Fusion stops at relative objective/weight change tolerance 1e-7, max 200. Final objective for MVAG is this graph-fusion objective; anchor inertia and component iterations are recorded separately.
- Fresh retrain recomputes its starts. Matched retrain reuses the stored winning original initial centres and spectral seed. Any deleted initial sample is replaced by its nearest retained point separately in each view. The original number of anchors is frozen within each deletion comparison (including shadows), so a deletion does not change graph dimension. Matched retrain really refits even for zero deletion.
- The noise floor is mean pairwise ARI of five fresh solutions on identical retained data: the same-seed fresh reference plus four new explicit seeds. It is an empirical agreement level, not a mathematical lower bound on achievable fidelity.
- Membership errors and centre shifts retain their v1 applicability to MVFCM; the corresponding MVAG entries are blank. MVAG fidelity uses label ARI, and graph-update correctness is checked directly against reconstructed S0.
- Anchor downdating subtracts hard-assignment sums/counts. Safe assignments are skipped when largest Euclidean centre motion is below half the nearest/second-nearest distance gap; conservative bounds propagate across Lloyd steps. n_rechecked counts unique retained samples checked across views; n_recheck_evaluations counts repeated distance evaluations. Empty anchors are deterministically reseeded using farthest retained points.
- Adaptive-neighbour weights also depend on the sixth distance. Graph-row certification caches seven neighbours and bounds possible entry into the first six; rows with affected neighbours or uncertified gaps are recomputed. S0 removes deleted/changed old row contributions and adds new contributions. Relearning view weights can change every consensus row, so n_graph_rows can exceed n_view_graph_rows.
- Large-L equality to matched retrain is tested on a well-separated, no-tie synthetic case. Different KMeans starts can converge to different local optima; absence of ties alone does not guarantee equality on arbitrary data. We also test bounded Lloyd refinement against a full Lloyd implementation and graph updates against exact reconstruction.
- View deletion refits references on surviving views; cached graph methods drop the view and update fusion/spectral clustering. View-deletion membership attacks are undefined because no records are deleted. NO-UNLEARN keeps original outputs and is marked not optimised (converged=False, iterations=0).
- Method timers include copies, retained-row selection, and model updates. Data/preprocessing, noise-floor replicas, attacks, plotting, and process scheduling are excluded. Four independent CPU jobs run concurrently; absolute submillisecond timings are approximate. Scaling uses the same worker settings.

## Online LiRA and simple attack

- Per the clarified instruction, the shadow pool contains ALL samples, including controls. Target models only fit the original 80% pool; shadow membership never modifies a target. Sixteen random-half shadows use the same frozen preprocessing, chosen m and anchor count. Random halves are paired with their complements so each point has exactly eight IN and eight OUT observations (for odd pool sizes, half sizes differ by one).
- For each point, separate IN and OUT means are fitted. Each feature has one globally pooled IN residual variance and one OUT residual variance (minimum 1e-6). Fuzzy features are log nearest-centre distance and logit maximum membership; graph features are log nearest-anchor distance. The Gaussian score sums independent feature log-likelihood ratios, IN minus OUT. Target scores are not flipped or retrained using evaluation membership labels.
- LiRA AUC and TPR use all selected deleted/control points; TPR is the largest empirical ROC TPR at FPR <=1% or <=5%, without interpolation. Small control sets cannot resolve these FPRs finely. The v1 logistic attack still trains on half the pairs and evaluates on the other half.
- Random controls are a seeded equal-size subset of never-seen points. Adversarial controls use the same smallest top-two membership gap rule on original-model never-seen memberships; those results are kept separate. The 1% rates are diagnostic and excluded from headline tables/plots.
- Shadow count decision: 16 shadows; conservative 4-worker runtime forecast 916.6s, compared with 3×v1=1745.4s.

## Health exceptions / skipped work

No admissible m was found for the following training splits. Their m=1.05 fallback remains visible; no healthy-model claim is made.

| dataset | seed | chosen_m | effective_clusters |
| --- | --- | --- | --- |
| BBCSport | 2 | 1.0500 | 4 |
| BBCSport | 4 | 1.0500 | 4 |

- Scene15.mat absent.

## Dataset checksums

- Handwritten.mat: `6092a69891afa22785bffd5a4348f52d49a764aa5d40751ec2c4dc0f6ed48a44`
- BBCSport.mat: `98dbf2c405c132cc7e6558fd5da904626e7069915c510392e71baeaf4925d708`
- Caltech101-7.mat: `47ad154415474857dcc9ab9a03b507705cd96f821c5c889e7fa576e505cea78e`
- OutdoorScene.mat: `dbe0406747008da96b88e9c3bfda166369acd883c92d93704ac1c458ab3b0498`

## Scaling check

Largest available dataset: OutdoorScene. Training sizes: [500, 1000, 2000, 2150]. Five seeds, 5% random deletion; 120 timing rows.

Preprocessing and m use the original 80% training fit and are frozen. Subsets are seeded and nested. The anchor count is min(200,floor(n/5)) for each training size, then held fixed within that deletion comparison. STAT uses T=3; ANCHOR uses L=1 and L=3. scaling_results.csv retains speed-up denominators for both fresh and matched retraining. scaling.png uses the matched denominator.


## Stage B: MATLAB check

Rerun command from the project root: `matlab -batch "run('matlab/run_rcagl_v2.m')"`.

Existing reference commit: `1a1fa1c866e901ee13f8906cb74fb7c8567fd3c5`. Reference files are not edited.

RCAGL used the identical saved preprocessed training matrices and split indices from jobs/*/preprocessed.mat. Its internal mapstd remains part of the unchanged reference algorithm. The demo grid (anchors c,2c,3c; lambda 1,100,1000,1e6) is preserved; best ACC is selected as in the demo. This is label-based tuning and is disclosed. Every trial is retained in rcagl_grid.csv.

The reference resets its RNG to 12 internally, limiting independent seed variation. R2024b graph compatibility is supplied by our wrapper, outside third_party.

| dataset | model | acc | nmi | ari | chosen_m | effective_clusters | max_membership | converged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BBCSport | MVAG | 0.5890 | 0.4762 | 0.3116 |  | 4.2000 | 0.8508 | True |
| BBCSport | MVFCM | 0.6915 | 0.6075 | 0.5022 | 1.05,1.1 | 4.6000 | 0.6922 | True |
| BBCSport | RCAGL | 0.7871 | 0.6809 | 0.5872 |  | 5.0000 | nan | True |
| Caltech101-7 | MVAG | 0.5942 | 0.5778 | 0.4737 |  | 7.0000 | 0.7647 | True |
| Caltech101-7 | MVFCM | 0.3462 | 0.3226 | 0.2161 | 1.5 | 7.0000 | 0.5540 | True |
| Caltech101-7 | RCAGL | 0.9120 | 0.7753 | 0.8772 |  | 7.0000 | nan | True |
| Handwritten | MVAG | 0.8396 | 0.8696 | 0.8060 |  | 10.0000 | 0.8048 | True |
| Handwritten | MVFCM | 0.6474 | 0.6629 | 0.5231 | 2 | 10.0000 | 0.7351 | True |
| Handwritten | RCAGL | 0.9019 | 0.8274 | 0.7964 |  | 10.0000 | nan | True |
| OutdoorScene | MVAG | 0.6251 | 0.5586 | 0.4514 |  | 8.0000 | 0.6325 | True |
| OutdoorScene | MVFCM | 0.4327 | 0.3714 | 0.2533 | 1.2 | 8.0000 | 0.5259 | True |
| OutdoorScene | RCAGL | 0.5580 | 0.4172 | 0.3365 |  | 8.0000 | nan | True |

Stage B check wall clock: 222.384 seconds.

