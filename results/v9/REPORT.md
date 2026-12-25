# MV-Unlearn v9 — keyed anchors and SELF-PREP: run report

Facts and numbers only. All tables are in this folder; code in `v9/`.

## What ran

| Step | Status |
|---|---|
| Protected snapshot before work (28,522 files, 44.4 GB; whole project except `v9/`, `results/v9/`, `__pycache__`) | done |
| Reference self-test (`v9/mv_keyed_reference.py`) | 240/240 states equal to a cold fit |
| Sanity check, MNIST-10k seed 0 (`sanity.csv`) | 4/4 frozen ACC reproduced exactly: NONPRIVATE+PUBLIC-PREP 0.881333, PUBLIC 0.841167, RANDOM+DI 0.737833, RESERVOIR+DI r=5m 0.869500 |
| Unit tests (`tests.log`) | all pass: KEYED 48/48 states equal to cold with duplicated records, insertions and a dispatcher rebuild; SELF-PREP transform 0 differing rows of 727,105 (Handwritten, Reuters, NUS-WIDE-OBJ); every RESERVOIR+DI/SELF and PUBLIC hit/miss/insert path equal to cold |
| Smoke tests, all packages (`smoke/`) | ran; found one harness bug (D, see Deviations) |
| Packages A, B, C, D, E, F1, F2 | all complete, nothing skipped except the A2 SPARE cells below |

## Package A — exactness (STOP rule not triggered)

| Part | Cases | Components compared | Bitwise equal |
|---|---|---|---|
| A1 coverage (9 datasets; KEYED-RANDOM+DI, RESERVOIR+DI r=5m, RESERVOIR+SELF r=5m; PUBLIC on Caltech101-7, OutdoorScene, NUS-WIDE, ALOI; 3 seeds, 2 for YouTubeFace; single hit, single miss where they exist, 1%, 5%) | 348 | 29,982 | 29,982 |
| A2 adaptive (Handwritten, MNIST-10k, Reuters, NUS-WIDE-OBJ; KEYED, RESERVOIR+SELF; TARGET/CLUSTER/BOUNDARY/SPARE; 3 seeds; 10 steps) | 930 | 81,480 | 81,480 |
| A3 mixed insert/delete (same datasets; KEYED, RESERVOIR+SELF, PUBLIC; 3 seeds; 400 ops; audits at 50/100/200/400) | 144 | 12,408 | 12,408 |
| **Total** | **1,422** | **123,870** | **123,870 (0 mismatches)** |

Components per case: anchor ids/reservoir membership, anchor coordinates, permutations, every integer block T (both 32-bit limbs), fusion weights, S0, degrees, eigenvalues, raw eigenvectors, embedding, spectral centres and labels, retained ids and labels, gathered rows (index and weight, per view), NEVER labels, LiRA anchor/full features, constants; plus every preprocessing parameter for SELF-PREP.

Skipped: A2 SPARE for RESERVOIR+SELF on Handwritten, all 3 seeds (r = 1000 exceeds the SPARE floor max(2m, 0.3·n_train) = 400, so non-reservoir deletions cannot reach it). A3 RESERVOIR+SELF on Handwritten: every one of the 400 operations is a reservoir hit (r ≥ retained count).

**A4 history independence** (seed 0, 20 histories; distinct released-state hashes):

| Dataset | KEYED-RANDOM+DI | RESERVOIR+SELF | PUBLIC | frozen coupled RANDOM+DI |
|---|---|---|---|---|
| Handwritten | 1 | 1 | 1 | 20 |
| MNIST-10k | 1 | 1 | 1 | 20 |
| NUS-WIDE-OBJ | 1 | 1 | 1 | 20 |
| Reuters | 1 | 1 | 1 | **1** |

Reuters coupled RANDOM gives 1, not "many": none of the 100 deleted records is one of its m=120 anchors (checked), so no history draws a replacement.

**A5** (MNIST-10k SPARE, 200 secrets, m=200, 1,800 retained): original anchors surviving — (i) KEYED after the adaptive deletions 200.0 (min 200); (ii) cold fit, same secret 200.0, identical to (i) in 200/200 runs; (iii) cold fit, fresh secret 22.3 mean (13–35), identical to (i) in 0/200; (iv) coupled RANDOM 200.0. The guarantee is equality with retraining under the same key, not under a fresh key.

**A6** (200,000 secrets, n=60, m=12; null calibrated by 200 NumPy-generator replicates): single-id χ² = 41.52 (df 59), simulated p = 0.721, pass; pair χ² = 1,617.70 (df 1,769), simulated p = 0.761, pass.

## Package B — utility

Seeds: 10 per standard dataset, 5 for YouTubeFace. `B_utility_seeds.csv` holds 340 new fits (KEYED 85, RESERVOIR+SELF 85 at each r, RESERVOIR+DI 40 at r=5m and 45 at r=10m); frozen cells are joined from v6.1, v7 and v8 E4.

ACC mean difference, RESERVOIR+SELF minus NONPRIVATE+PUBLIC-PREP (points):

| r | Cal101-7 | Handwr. | Outdoor | NUS-WIDE | MNIST | ALOI | Reuters | NUS-OBJ | YTF |
|---|---|---|---|---|---|---|---|---|---|
| 5m | +1.8 | −0.8 | **−5.7** | +0.1 | −1.4 | +0.9 | **−5.0** | +0.7 | −2.7 |
| 10m | −0.8 | −0.7 | −1.3 | +0.6 | −0.7 | +0.4 | −4.5 | +0.5 | −1.9 |

`near_full` (r/n_train > 0.5): at 5m Caltech101-7 (0.79), Handwritten (0.83), NUS-WIDE (0.83), ALOI (0.77); at 10m also OutdoorScene. Full contrasts (exact Wilcoxon, Holm over the 8 standard datasets, HL 95% intervals) in `B_contrasts.csv`.

**Targets** (`B_targets.json`):

| Target | r=5m | r=10m |
|---|---|---|
| B-T1 macro gap ≥ −2 points, all 8 | −1.16 **pass** | −0.84 **pass** |
| B-T1, non-`near_full` only | −2.84 **fail** (MNIST, NUS-OBJ, Outdoor, Reuters) | −1.59 **pass** (MNIST, NUS-OBJ, Reuters) |
| B-T2 no dataset below −5 points | **fail** (OutdoorScene −5.66, Reuters −5.02) | **pass** (worst Reuters −4.52) |
| B-T3 SELF beats DI on Reuters + NUS-OBJ + YTF (pre-registered at 5m) | +2.66 **pass** (Reuters +1.25, NUS-OBJ +0.30, YTF +6.44) | +3.23 (descriptive) |

As expected from the prototype, DI-PREP is better than SELF-PREP on Caltech101-7 (−5.1 at 5m, −3.9 at 10m) and NUS-WIDE (−1.0, −0.8); also OutdoorScene at 5m (−1.3). KEYED-RANDOM+DI minus frozen RANDOM+DI: between −0.1 and +2.3 points on every dataset.

## Package C — deletion time (single process, single-threaded, nothing else running)

Mean single-request latency (ms), 5 seeds × 50 frozen requests:

| Dataset | PUBLIC | KEYED | coupled RANDOM | RES+DI 5m | SELF 5m | SELF 10m | matched NONPRIVATE |
|---|---|---|---|---|---|---|---|
| Handwritten | 9.5 | 11.2 | 11.8 | 1,392 | 1,467 | 1,949 | 120 |
| MNIST-10k | 5.5 | 6.8 | 6.2 | 53 | 58 | 180 | 308 |
| Reuters | 3.8 | 5.3 | 4.8 | 23 | 63 | 140 | 1,005 |
| NUS-WIDE-OBJ | 117 | 112 | 120 | 1,159 | 1,185 | 3,042 | 6,848 |
| YouTubeFace | 118 | 116 | 119 | 587 | 642 | 1,511 | 36,003 |

- Speed-up over matched retraining — KEYED: 10.7× (Handwritten), 45×, 188×, 61×, 310× (YouTubeFace); RESERVOIR+SELF r=5m: 0.08× (Handwritten, slower than retraining: 79% hits), 5.3×, 16×, 5.8×, 56×.
- KEYED vs coupled RANDOM (cost of canonical ordering): differences −8.1 ms (NUS-WIDE-OBJ) to +0.6 ms (MNIST-10k) per request; per-hit phase times in `C_breakdown.csv` (`canonical_order_seconds`).
- Hit breakdowns (prep fit, transform, anchor k-means, alignment, rows, T, Psi): `C_breakdown.csv`.
- Scaling (YouTubeFace subsets 7,500 → 60,899; 3 seeds): log-log slope KEYED −0.015 [−0.028, −0.003]; RESERVOIR+SELF −0.366 [−0.476, −0.237] (exhaustive seed bootstrap); SELF hit fraction 0.41 → 0.20 → 0.08 → 0.07.
- Insertions (50 per seed, 5 seeds): MNIST-10k PUBLIC 5.2 ms, KEYED 6.0, SELF 55.5 (hit 0.20); NUS-WIDE-OBJ PUBLIC 132.8, KEYED 124.9, SELF 1,113 (hit 0.19).
- Cost model relative error (mean): RESERVOIR+DI −2.6%, RESERVOIR+SELF 5m −0.3%, 10m −3.0%; KEYED +27.8%, coupled RANDOM +19.4% (T_hit from the 5% batch overstates a single anchor hit).

## Package D — SISA

- Utility: 320 fits (8 datasets × 10 seeds × s ∈ {5, 10} × PUBLIC/DI-PREP), 0 infeasible. Mean ACC over the 8 datasets: PUBLIC-PREP 0.530 (s=5), 0.498 (s=10); DI-PREP 0.520, 0.494.
- Audit: 32 cells (8 datasets, seed 0, both preps, both s, 20 sequential deletions each): 70,880 component comparisons, 0 unequal.
- Time, mean single request with relabelling (without) in ms — YouTubeFace s=5 PUBLIC 18,357 (11,469), s=10 13,551 (6,304); NUS-WIDE-OBJ s=5 6,085 (4,003), s=10 2,685 (1,560); Reuters 583–825; MNIST-10k 133–299; Handwritten 90–180. Speed-up over matched retraining: 1.1×–2.9× on NUS-WIDE-OBJ/YouTubeFace; KEYED is 24–56× (NUS-WIDE-OBJ) and 107–158× (YouTubeFace) faster than SISA.

## Package E — membership audit of RESERVOIR+SELF (r=5m, frozen v7 LiRA protocol)

All 8 dataset × rate cells calibrated (FRESH AUC 0.495–0.505, CI covers 0.5). Unlearned excess AUC −0.007 to +0.003, every 95% interval covers 0; excess TPR@1% FPR −0.003 to +0.001. NO-UNLEARN excess AUC: Handwritten +0.32/+0.34, OutdoorScene +0.23/+0.23, MNIST-10k +0.06/+0.06, Reuters +0.03/+0.02 (rates 5%/10%). `E_privacy.csv` uses the column layout of `results/final/T04_privacy.csv`.

## Package F — numerics

**F1** (PUBLIC anchors, 5 seeds, 1,000 sequential single deletions): integer blocks bitwise equal to the cold fit at 1/10/100/1,000 deletions in 60/60 checkpoints. Float64 blocks: bitwise equal 1/60 (Reuters, after 1 deletion); largest S0 difference 1.7e-13; changed training labels 0 on MNIST-10k and Reuters, up to 1,306 of about 18,000 on NUS-WIDE-OBJ. Time per deletion float vs int: MNIST 6.2–6.8 vs 6.5–6.6 ms; Reuters 4.4–4.8 vs 4.7–5.3; NUS-WIDE-OBJ 105–113 vs 126–133.

**F2** (12 cases × 4 stacks: 1, 4, 8 BLAS/OpenMP threads; second env NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1):
- Unlearned = cold, bitwise, within stack: 40/48 cases. **All 8 failures are RESERVOIR+SELF at 4 and 8 threads** (T blocks, S0, sometimes fusion weights differ; preprocessing, reservoir and labels equal).
- Cause (`F2_kmeans_determinism.json`): scikit-learn's multithreaded k-means is not run-to-run deterministic — identical repeat fits 5/5 at 1 thread, 0/5 at 4 threads. Exactness of every k-means refit path (RESERVOIR+DI/SELF, NONPRIVATE) therefore requires single-threaded OpenMP. All A–E runs used single threads.
- Across stacks vs 1-thread reference: PUBLIC and KEYED — T equal, S0 difference 0, labels agree 100% in every stack, including the new environment. RESERVOIR+SELF — equal in the new environment; at 4/8 threads S0 differs by ≤ 5.0e-12, preprocessing by ≤ 4.9e-13, labels agree 100%.

## Deviations from the prompt

1. **Compute cap**: estimate 15.6 h vs 16 h cap; the user lifted the cap ("run it completely", `budget_authorization.json`). Nothing was cut. Total wall time from the first protected hash to this report ≈ 15.2 h (`compute_log.jsonl`, stage logs).
2. **Key banks**: no frozen reservoir bank exists for Caltech101-7, NUS-WIDE, ALOI, or NUS-WIDE-OBJ seeds 5–9; those cells use v9-derived banks (never stored). All other cells reuse frozen v7/v8 banks read-only, so they pair with v7/v8.
3. **Timing of PUBLIC and RESERVOIR+DI** in C uses v9 wrappers that call the frozen `CompactGraph` update functions; coupled RANDOM uses the frozen v8.2 stream (`RentalGraph`) unchanged.
4. **DI cold reference** receives the per-record DI rows from the frozen context (DI is a fixed per-record map), not a recomputation from raw.
5. **SELF-PREP**: the PUBLIC-PREP class is fitted on raw reservoir rows; projections, row norms and the reservoir radius use row-wise Numba kernels (row-independent by test).
6. **Rules the prompt left open**: A2 TARGET for the reservoir = for each released anchor in order, the nearest retained record in view 0 (ties by id), 5 per step; CLUSTER = public-seed draw from the largest released cluster; BOUNDARY ties by id; SPARE draws non-members by public seed. B-T3 "together" = mean over the three datasets of per-dataset mean differences. SISA reference set = shard 0's aligned anchors; shard input ordered by record id; audit on 8 standard datasets, seed 0.
7. **Harness bug found and fixed in smoke**: SISA shards were fitted in storage order while the cold reference used id order (240 smoke mismatches); fixed before the full run, which shows 0.
8. Two probe-script bugs (estimate only) fixed; the first probe was stopped by the host for low RAM and rerun at the user's request.

## Protected files, secrets, package

See `protected_check.json` (expected: no change), `MANIFEST.csv`, and the secret scan result in the final message. No git commit, push, figures or manuscript text.

**Final checks (2026-12-24 20:04 UTC):** protected files 28,522 before and after, 0 modified / 0 removed / 0 added (`protected_check.json`). Package `results/MVUnlearn_v9_package.zip`: 91 members, 8.5 MB, no secrets, key banks, raw data, pickles, `.npy/.npz` or files over 50 MB; secret scan (master seed, all v9 HMAC secrets incl. 200,000 A6 secrets, raw bytes and hex) found 0 occurrences.
