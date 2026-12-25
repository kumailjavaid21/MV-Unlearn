# MV-Unlearn v9.1 — one-thread k-means

**Result: PASS.** Every pinned audit is bitwise equal to a cold fit in its own process at 1, 4 and 8 OpenMP threads (72/72).

## 1.1 Pin (`v9_1/pin.py`)
`pinned()` replaces `sklearn.cluster.KMeans.fit` at run time with a wrapper that runs inside `threadpool_limits(1, user_api='openmp')`; this covers the anchor k-means (`v3/anchors.kmeans_fit`) and the spectral k-means (`v5/graph.downstream`), which both call `KMeans.fit`. No frozen file is edited.
Coverage test (`pin_test.json`, `pin_coverage.csv`): the inner solvers `_kmeans_single_lloyd/_elkan` were wrapped to record the active OpenMP thread count. Over all 144 audit runs: pinned 1,566 solves, **0** not on one thread; free 1,566 solves, 1,044 on more than one thread (all solves in the 4- and 8-thread runs).

## 1.2 Repeatability (`repeatability.csv`; distinct results in 12 repeats, fresh process per thread count)

| Input | free t=1 | free t=4 | free t=8 | pinned t=1/4/8 |
|---|---|---|---|---|
| synthetic spectral m=200 | 1 | 1 | 1 | 1/1/1 |
| synthetic spectral m=620 | 1 | 3 | 3 | 1/1/1 |
| synthetic spectral m=1000 | 1 | 8 | 8 | 1/1/1 |
| synthetic reservoir 1000 rows (k=200) | 1 | 8 | 9 | 1/1/1 |
| synthetic reservoir 3100 rows (k=620) | 1 | 7 | 12 | 1/1/1 |
| real spectral MNIST-10k m=200 | 1 | 1 | 1 | 1/1/1 |
| real spectral NUS-WIDE-OBJ m=620 | 1 | 3 | 3 | 1/1/1 |
| real spectral ALOI m=1000 | 1 | 9 | 8 | 1/1/1 |
| real reservoir MNIST-10k 1000 rows (m=200) | 1 | 7 | 8 | 1/1/1 |
| real reservoir NUS-WIDE-OBJ 3100 rows (m=620) | 1 | 9 | 12 | 1/1/1 |

Real inputs: seed 0; spectral = KEYED-RANDOM+DI embedding with the frozen spectral seed and settings; reservoir = RESERVOIR+SELF r=5m view-0 reservoir rows through `kmeans_fit`. Spectral k-means with m ≤ 256 rows is repeatable without the pin, as expected (one 256-row block).

## 1.3 Audits (`audits.csv`, `mismatches.csv`)
MNIST-10k, Reuters, NUS-WIDE-OBJ, ALOI × PUBLIC, KEYED-RANDOM+DI, RESERVOIR+SELF (r=5m) × seeds 0, 1; 1% batch; every component as in v9 F2/A1 (T limbs, S0, spectrum, centres, labels, rows, NEVER labels, LiRA features, preprocessing).

| Mode | t=1 | t=4 | t=8 |
|---|---|---|---|
| free | 24/24 | 10/24 | 10/24 |
| pinned | **24/24** | **24/24** | **24/24** |

Free failures at 4 and 8 threads: RESERVOIR+SELF 8/8 cases (anchors and everything downstream); PUBLIC 3 and KEYED-RANDOM+DI 3 (NUS-WIDE-OBJ and ALOI, m = 620 and 1000), where the only differing components are `spectral_kmeans_centres` and `lira_full_features` (labels equal). 552 mismatched component rows in total, all free.

## 1.4 Cost (`cost_requests.csv`, `cost_summary.csv`; NUS-WIDE-OBJ seed 0, 8 threads, 50 single deletions, one process at a time)

| Method | free | pinned |
|---|---|---|
| PUBLIC | 149.0 ms | 135.8 ms |
| RESERVOIR+SELF r=5m (13 hits) | 1,398.9 ms | 1,394.3 ms |

The pin adds no measurable cost.

## Protected files
See `protected_check.json` (snapshot before: 29,936 files, 45.6 GB; whole project except `v9_1/`, `results/v9_1/`, `__pycache__`).
