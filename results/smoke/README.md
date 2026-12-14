# Multi-view unlearning pilot

Status: Stage A complete; all tests passed

Command: `C:\Users\Kumail\AppData\Local\Programs\Python\Python311\python.exe experiments/run_pilot.py --datasets BBCSport --seeds 0 --output results/smoke`

Python: `C:\Users\Kumail\AppData\Local\Programs\Python\Python311\python.exe`; versions: `{'numpy': '1.26.4', 'scipy': '1.16.3', 'sklearn': '1.7.2', 'pandas': '2.3.3', 'matplotlib': '3.10.7', 'h5py': '3.15.1', 'pytest': '9.1.1'}`.

CPU only; BLAS/OpenMP threads: 1. Seeds: [0].

Started (UTC): 2026-12-03T09:20:02.971565+00:00; total wall clock: 5.946 seconds.

Rows completed: 82; datasets: ['BBCSport'].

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

model         method  budget    acc  fidelity_ari  speedup  mia_auc
 MVAG GRAPH-DOWNDATE       0 0.5380        0.2270  19.1685   0.9855
 MVAG     NO-UNLEARN       0 0.5176        0.1421 232.4940   0.9377
 MVAG        RETRAIN       0 0.5365        1.0000   1.0000   0.5537
 MVAG     WARM-START       0 0.5195        0.2203   1.9426   0.4928
MVFCM     NO-UNLEARN       0 0.8432        0.5231 549.7940   0.6071
MVFCM        RETRAIN       0 0.6746        1.0000   1.0000   0.6098
MVFCM  STAT-DOWNDATE       1 0.8409        0.5060   5.5881   0.7472
MVFCM  STAT-DOWNDATE       3 0.8409        0.5060   5.6201   0.7472
MVFCM  STAT-DOWNDATE       5 0.8409        0.5060   5.7281   0.7472
MVFCM     WARM-START       0 0.8409        0.5060   4.7842   0.7472

## Original fitting times (seconds)

                    mean  std
dataset  model               
BBCSport MVAG   0.190703  NaN
         MVFCM  0.038948  NaN

## Skipped / optional work

- Scene15.mat not supplied.
- Stage B optional; not requested for this command.

Stage B details, if run, are in STAGE_B.md; that file is also included below when available.
