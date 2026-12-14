# Multi-view unlearning pilot

Status: Stage A complete; all tests passed

Command: `C:\Users\Kumail\AppData\Local\Programs\Python\Python311\python.exe experiments/run_pilot.py`

Python: `C:\Users\Kumail\AppData\Local\Programs\Python\Python311\python.exe`; versions: `{'numpy': '1.26.4', 'scipy': '1.16.3', 'sklearn': '1.7.2', 'pandas': '2.3.3', 'matplotlib': '3.10.7', 'h5py': '3.15.1', 'pytest': '9.1.1'}`.

CPU only; BLAS/OpenMP threads: 1. Seeds: [0, 1, 2, 3, 4].

Started (UTC): 2026-12-03T09:20:34.102007+00:00; Stage A wall clock: 581.815 seconds. Stage B invocation timing is reported separately below.

Rows completed: 2140; datasets: ['Handwritten', 'BBCSport', 'Caltech101-7', 'OutdoorScene'].

Validation: 29 pytest tests passed after Stage A; complete 2140-row artifact audit passed.

## Findings

- MVFCM STAT-DOWNDATE T=3: median sample-deletion speed-up 20.29x; mean ARI to fresh retraining 0.8169. Mean random-deletion MIA AUC 0.4815, compared with RETRAIN 0.4642.
- MVAG GRAPH-DOWNDATE: median sample-deletion speed-up 23.29x; mean ARI to fresh retraining 0.2508. Mean random-deletion MIA AUC 0.7668, compared with RETRAIN 0.5194.
- Near-uniform fuzzy memberships occurred for: BBCSport, OutdoorScene. Their hard labels are sensitive to numerical differences; inspect membership error alongside ARI.
- These measurements do not establish near-equivalence to fresh retraining for every condition. Dataset-level mean/SD and every seed are retained in the CSVs.

## Protocol

- One seeded 80/20 split per dataset/seed. Preprocessing is fitted only on the 80% training partition, then frozen for every method. This pilot unlearns the clusterer, not preprocessing. Remaining quality uses ground truth only for evaluation and the supplied cluster count.
- Random and smallest top-two membership-gap deletions at 1%, 5%, 10% of training rows (rounded to nearest integer). Each view is also removed in turn. Full sample counts are used; no subsampling.
- RETRAIN uses a fresh fit with the original seed. Fuzzy WARM-START uses old retained memberships and weights for up to 300 iterations; STAT-DOWNDATE uses exact subtracted sufficient statistics for at most 1, 3, or 5 iterations. All use m=p=2, tolerance 1e-6.
- Anchor selection uses seeded KMeans (n_init=1, max_iter=300), m=min(200,floor(n/5)), and five adaptive neighbours. The spectral KMeans uses n_init=10. Anchor WARM-START refits anchors from old centres; when m shrinks, the first m old centres initialise them. GRAPH-DOWNDATE fixes the original anchors, as requested, even when retraining would choose fewer anchors.
- Anchor consensus averages per-view graphs in their seeded anchor index order, per the specified construction. S0 is the raw B.T diag(B1)^-1 B. A sample contribution is stored factorised as b_i and its row sum; the spectral degree is recomputed after exact subtraction. The normalised adjacency uses the largest c eigenvectors (equivalent to the smallest normalised-Laplacian eigenvectors).
- NO-UNLEARN preserves the original solution and drops sample outputs. On view deletion its original labels and memberships persist; centre fidelity compares only surviving views. Other methods see only surviving views.
- Method time uses perf_counter and includes model copies, row selection, and the requested update; excludes loading, preprocessing, deletion selection, quality metrics, attack training, and plotting. Original fit times are baseline rows. Speed-up uses the corresponding setting/seed RETRAIN time.
- Fuzzy cluster alignment uses Hungarian matching on hard-label contingency. Centre shift averages Euclidean centre movement over clusters and surviving views. Summary standard deviations are sample SD over seeds. The compact table and plots pool datasets/settings; use summary.csv for individual conditions.

## Membership inference limits

- Attack features are maximum membership and nearest-centre distance. For MVAG, memberships are cluster votes over anchors, distance is the square root of the average per-view nearest-anchor squared distance, and the third feature is the requested sum of normalised anchor affinities (constant one, hence uninformative).
- Logistic regression uses no class labels. Deleted points and a seeded equal-size subset of never-seen points form disjoint train/test pairs; half the pairs train the attack. All methods share pair selection and split seeds. CSV records pair counts. View deletion and baseline have no deleted records: their MIA is undefined (blank).
- At 1% deletion, BBCSport has only four deleted records and two test pairs. Individual AUC values are very noisy. Adversarial selection can distinguish the selected deleted population from random never-seen controls even after retraining; RETRAIN AUC is the empirical reference, not a guaranteed 0.5.
- Speed/fidelity and attack scores are empirical results, not an unlearning/privacy guarantee. Fuzzy collapse is visible in effective_clusters and max_membership; high fidelity to a collapsed model does not imply good clustering.

## Dataset provenance

Source: https://github.com/ChuanbinZhang/Multi-view-datasets
Pinned commit: `03ead31e6538322e4e0701c3c28a01595c1a015d` (partial clone; only four requested blobs checked out).

| File | SHA-256 |
|---|---|
| Handwritten.mat | `6092a69891afa22785bffd5a4348f52d49a764aa5d40751ec2c4dc0f6ed48a44` |
| BBCSport.mat | `98dbf2c405c132cc7e6558fd5da904626e7069915c510392e71baeaf4925d708` |
| Caltech101-7.mat | `47ad154415474857dcc9ab9a03b507705cd96f821c5c889e7fa576e505cea78e` |
| OutdoorScene.mat | `dbe0406747008da96b88e9c3bfda166369acd883c92d93704ac1c458ab3b0498` |

## Mean results pooled across deletion conditions

```text
model         method  budget    acc  fidelity_ari   speedup  mia_auc
 MVAG GRAPH-DOWNDATE       0 0.5345        0.3510   26.7580   0.8347
 MVAG     NO-UNLEARN       0 0.5274        0.2806  148.2152   0.8421
 MVAG        RETRAIN       0 0.5497        1.0000    1.0000   0.5477
 MVAG     WARM-START       0 0.5299        0.3511    2.5556   0.6197
MVFCM     NO-UNLEARN       0 0.5156        0.7593 6734.3259   0.6534
MVFCM        RETRAIN       0 0.4990        1.0000    1.0000   0.6110
MVFCM  STAT-DOWNDATE       1 0.5210        0.7939   84.4982   0.6411
MVFCM  STAT-DOWNDATE       3 0.5128        0.8014   41.3793   0.6408
MVFCM  STAT-DOWNDATE       5 0.5072        0.8122   29.2059   0.6408
MVFCM     WARM-START       0 0.5019        0.8380    8.4655   0.6442
```

## Original fitting times (seconds)

```text
                        mean       std
dataset      model                    
BBCSport     MVAG   0.154070  0.002831
             MVFCM  0.040340  0.002697
Caltech101-7 MVAG   0.905121  0.101521
             MVFCM  3.369000  0.186435
Handwritten  MVAG   0.268502  0.015505
             MVFCM  0.242918  0.052406
OutdoorScene MVAG   0.691444  0.034854
             MVFCM  0.169743  0.015888
```

## Skipped / optional work

- Scene15.mat not supplied.
- Stage B comparison unavailable: Statistics and Machine Learning Toolbox is unavailable: the reference kmeans call requires it.

Stage B details, if run, are in STAGE_B.md; that file is also included below when available.

## Stage B: RCAGL

Reference: https://github.com/Tracesource/RCAGL; commit `1a1fa1c866e901ee13f8906cb74fb7c8567fd3c5`. Reference code was not edited.

Command: `matlab -batch "run('matlab/run_rcagl.m')"`.

MATLAB process exit code: 1; Stage B wall clock: 9.089 seconds.

Stage B could not run: Statistics and Machine Learning Toolbox is unavailable: the reference kmeans call requires it. Nothing was installed. No RCAGL scores are claimed.

The earlier wrapper attempt also found Parallel Computing Toolbox unavailable; wrapper detection was corrected and that log is retained in rcagl_attempt1_parallel_toolbox.log. RCAGL itself was never edited.

The wrapper follows the demo grid anchors=[c,2c,3c], lambda=[1,100,1000,1e6], selects the best ACC as in the demo, and saves every trial. It uses the five saved Stage A splits. The reference internally resets the RNG to 12, so the five requested wrapper seeds are not five independent internal KMeans seeds.

| Dataset | Method | ACC | NMI | ARI |
| --- | --- | --- | --- | --- |
| Handwritten | RCAGL | Unavailable | Unavailable | Unavailable |
| Handwritten | Python MVAG | 0.6310 ± 0.0823 | 0.5334 ± 0.0362 | 0.4490 ± 0.0540 |
| BBCSport | RCAGL | Unavailable | Unavailable | Unavailable |
| BBCSport | Python MVAG | 0.4814 ± 0.0598 | 0.2312 ± 0.0446 | 0.1965 ± 0.0769 |
| Caltech101-7 | RCAGL | Unavailable | Unavailable | Unavailable |
| Caltech101-7 | Python MVAG | 0.4198 ± 0.0471 | 0.2638 ± 0.0523 | 0.1998 ± 0.0642 |
| OutdoorScene | RCAGL | Unavailable | Unavailable | Unavailable |
| OutdoorScene | Python MVAG | 0.5513 ± 0.0416 | 0.3776 ± 0.0324 | 0.3005 ± 0.0380 |

rcagl_baseline.csv contains the header only; there are no completed RCAGL measurements. Rerun the exact MATLAB command after the required toolbox becomes available. Stage A results remain complete.

Stage B final invocation wall clock (clone already present): 9.099 seconds.

