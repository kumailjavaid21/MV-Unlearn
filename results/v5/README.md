# Multi-view unlearning pilot v5

Command: `C:\Users\Kumail\AppData\Local\Programs\Python\Python311\python.exe experiments/run_pilot_v5.py --phase report`. Full cached rerun: `python experiments/run_pilot_v5.py`. Python: `C:\Users\Kumail\AppData\Local\Programs\Python\Python311\python.exe`. Versions: `{'numpy': '1.26.4', 'scipy': '1.16.3', 'sklearn': '1.7.2', 'pandas': '2.3.3', 'matplotlib': '3.10.7', 'pytest': '9.1.1', 'numba': '0.63.1'}`.

CPU only, four worker processes, one BLAS/OpenMP thread per worker. Nothing installed. No network used. No pre-existing file was deleted.

All 4532 protected v1-v4 source/data/result files match preservation.json. V1-v4 entry points and outputs remain runnable and unchanged. Stage wall clocks (seconds): `{'stage0_data': 4.53699370007962, 'stages1_3_core': 8.931175300152972, 'stage4_scaling': 2831.897729404038, 'stage5_main': 1369.6764652000275, 'stage6_lsc': 2189.9276259890758, 'stage7_capacity': 40.518124599941075, 'stage8_stream': 647.0303574998397, 'stage9_report': 33.88789649982937}`. Total execution wall time: 7266.6 seconds.
First scaling attempt duration recovered from log creation/final-write timestamps; successful cached jobs reused after Reuters transform correction.

Runtime forecast after scaling: `{'projected_total_seconds': 14217.936763720121, 'budget_seconds': 28800, 'remaining_seconds': 11327.590917616151, 'basis': 'Four times measured scaling time for remaining work; scaling includes 50 full fresh/matched/bounded refits at every nested n'}`. Reductions: `[]`.

## Data correction and checksums

NUS-WIDE-OBJ is the supplied 30,000-sample, five-view, 31-class file (65, 226, 145, 74, 129 features). The v4 specification of 26,315 samples was wrong. V5 accepts 30,000 without subsampling or changing the source file; its SHA-256 is the pre-specified b26af5c76f42df42bc45a8b7f7f4387f73f7ce4a8349ead80427b05a3ee9ac88. V4 results are preserved, including its historical shape-mismatch note.

| dataset | n_samples | dims | sha256 |
| --- | --- | --- | --- |
| Caltech101-7 | 1474 | [48, 40, 254, 1984, 512, 928] | 47ad154415474857dcc9ab9a03b507705cd96f821c5c889e7fa576e505cea78e |
| Handwritten | 2000 | [216, 76, 64, 6, 240, 47] | 6092a69891afa22785bffd5a4348f52d49a764aa5d40751ec2c4dc0f6ed48a44 |
| OutdoorScene | 2688 | [512, 432, 256, 48] | dbe0406747008da96b88e9c3bfda166369acd883c92d93704ac1c458ab3b0498 |
| NUS-WIDE | 2400 | [64, 144, 73, 128, 225] | f1171f38374ea3645975de25ebc4b71f077a4365270906d6aadfc76118b7cf84 |
| MNIST-10k | 10000 | [30, 9, 30] | 57b9fc39779df618a62ad0d0000c765630a9a655d97bc54ac91624e3108fa177 |
| ALOI | 10800 | [77, 13, 64, 125] | 881eadc282966c16bb3b6b4cd795f851301fe78d5a8cda16d72e0808703ea105 |
| Reuters | 18758 | [21531, 24892, 34251, 15506, 11547] | 2d162578af29b0506bcc23999cb37e2dfd04fe7fd2815ab4ceaa99f696c63aff |
| NUS-WIDE-OBJ | 30000 | [65, 226, 145, 74, 129] | b26af5c76f42df42bc45a8b7f7f4387f73f7ce4a8349ead80427b05a3ee9ac88 |

## Frozen protocol and preprocessing

- PUBLIC/TRAIN/NEVER are seeded, label-free 20%/60%/20% splits with v4 integer rounding. All eight datasets run. The four smaller datasets use seeds 0-4, 16 shadows and 10 anchor restarts; MNIST-10k, ALOI, Reuters and NUS-WIDE-OBJ use seeds 0-2, eight shadows and three anchor restarts. Spectral KMeans always uses three restarts and a fixed data-independent comparison seed, FRESH included.
- DI-PREP fits no data statistics: signed log1p for dense features, log1p counts for sparse text, then row L2 normalisation. Views wider than 50 multiply a Gaussian d-by-50 matrix with variance 1/50 and normalise again. Projection seeds depend only on dataset/view, not split/seed/data; they and actual dimensions are recorded in preprocessing.csv. Zero rows remain zero. The controlled benchmark keeps the same 60% TRAIN for DI and PUBLIC preps; DI never needs the reserved PUBLIC samples.
- Supplied-data clarification: the pinned Reuters sparse matrices are signed real features, with per-view minima between -8.444464 and -4.738731, not nonnegative counts. Plain log1p would be undefined. V5 extends the specified signed numeric transform to sparse nonzeros: sign(x)*log1p(abs(x)). This is exactly log1p for nonnegative counts, preserves signs and fits no statistics; the deviation from the count-only input assumption is explicit and tested. No Reuters row is dropped or shifted.
- PUBLIC-PREP exactly retains v4 PUBLIC-fitted numeric zscore/PCA or Reuters TF-IDF/L2/SVD and PUBLIC-percentile clipping. PUBLIC KMeans anchors and their Hungarian alignment are fitted on PUBLIC once and frozen. public_alignment_vs_v4.csv reports the changed PUBLIC utility and the unchanged NONPRIVATE control.
- Main RANDOM uses m=min(20c,1000,floor(n_train/5)); 5c is a diagnostic. The requested 5c/10c/20c/40c sweep is utility only (both preps); its results never select the main capacity. Baseline PUBLIC/NONPRIVATE use 5c. Scaling holds baseline m=5c even for ALOI n=2000 as in v4, while RANDOM obeys its cap at each nested n. Consequently the NUS RANDOM capacity rises from 400 at n=2000 to 620; the pre-registered slope includes this change.

## RANDOM sampling, deletion and release

- All uniform sample-anchor selections and replacements, including distribution tests, use domain-separated HMAC streams from the existing ignored private master cache. No new master seed is generated or printed. Its public SHA-256 is `b5907c947b4cab65fdea0f4b7c8946dc61d13e0aef6e7395ec2d09bea97b8fcb`. Attack scoring/selection imports no private-cache service. Split, request, projection, KMeans-start and comparison seeds remain public.
- Select distinct TRAIN indices uniformly without replacement. Anchor slot j is the same record in every view, so RANDOM needs no cross-view alignment. Selection uses a private Generator.choice stream. Each replacement uses rejection sampling over original record indices until a retained non-anchor is drawn; this is uniform over the eligible set and scans no candidate list.
- Requests are processed in their supplied order. First subtract the deleted row products. On an anchor hit, replace that slot in every view, scan distances to the new anchor, and recompute only affected per-view rows. Affected means the old slot was among the cached six nearest anchors, or the new distance wins entry to those six. Exact distance ties use the same stable slot ordering as a cold rebuild. Integer old-minus-new cross statistics are accumulated over the union of affected records. Future requested records remain eligible until their turn, exactly as specified.
- Cached row overlays and a deletion set avoid copying retained-row arrays on ordinary updates. UPDATE performs statistics, small-Gram fusion, eigendecomposition and anchor-level KMeans. It does not label retained points. LABEL gathers active rows and computes weighted anchor votes only when called. A batch defers fusion/eigen/KMeans until all its record-level statistic changes are complete, since those steps never influence replacement choices or per-view neighbours.
- PUBLIC UPDATE and RANDOM non-hit UPDATE read only deleted rows, never retained feature/row arrays. Access-guard tests enforce that property. An anchor-hit RANDOM UPDATE necessarily reads retained features and nearest caches for the explicitly requested O(n*d*V) replacement scan; applying a no-retained-read assertion to that branch would contradict R-DELETE. Per-request counters distinguish these branches.
- RANDOM anchors contain individual training feature vectors. The unlearning guarantee concerns deleted records; released RANDOM anchors provide no privacy protection for retained records. released() exports prediction/anchor/statistic state and excludes private TRAIN arrays, row caches, deletion bookkeeping and anchor indices. Private research caches retain source data for evaluation and must not be released.
- Distributional exactness concerns the final postdeletion model for the tested fixed requests. It does not erase information in historical releases that already exposed subsequently deleted sample anchors. Adversarial requests are reported separately; the headline privacy pool uses fixed seeded random requests.

## Exactness, fidelity and attacks

- All 274 deterministic real-data audits pass with identical LABEL outputs and max S0/G difference <1e-8. Main headline audits cover every dataset, both RANDOM preps, capacities 20c and diagnostic 5c, and PUBLIC; LSC and final stream audits are also in exactness.csv.

| case | n | m | runs_per_arm | n_categories | chi_square | degrees_freedom | p_value | passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed_record | 12 | 3 | 200000 | 165 | 160.6832 | 164 | 0.5586 | True |
| conditioned_anchor | 12 | 3 | 200000 | 165 | 149.2615 | 164 | 0.7888 | True |
| conditioned_nonanchor | 12 | 3 | 200000 | 165 | 154.3761 | 164 | 0.6933 | True |
| two_record_batch | 12 | 3 | 200000 | 120 | 97.4971 | 119 | 0.9256 | True |

- The four distributional comparisons each use 200,000 production-sampler update runs and 200,000 fresh samples: a fixed deletion, conditioning it to be an anchor, conditioning it to be a non-anchor, and a fixed two-record batch. A two-sample chi-square contingency test uses all possible retained anchor sets. Streams were fixed before testing and no p-value-dependent rerun is performed.
- NONPRIVATE fidelity uses matched initialization, replacing deleted initial points by nearest retained records. PUBLIC fidelity is against its own FRESH. RANDOM fidelity uses a cold rebuild with the resulting retained anchor set; fidelity to independent RANDOM FRESH and a five-fit noise floor is separately recorded. Noise-floor fits change all active fitting streams and spectral seeds while preprocessing/PUBLIC anchors remain frozen.
- LiRA and shadow-only LOSO selection follow v4. The pool is TRAIN union NEVER, with paired seeded halves. Per-point IN/OUT means and globally pooled IN/OUT residual variances use floor 1e-6. Anchor statistics are log nearest-anchor distance; full adds log sixth-neighbour distance, log largest fused-row weight and spectral-centroid margin. LSC uses reconstruction residual, code norm and embedding margin. Exact constant statistics are stabilised as in v4. Selection accepts no target membership or target model; all settings record the shared bank's LOSO AUCs and choice.
- Calibration fixes dataset/study/strategy/prep/capacity/setting/rate and averages seeds, including diagnostics, adversarial cells and stream references. Anchor/full/selected metrics are retained; every privacy decision uses selected. Headline tables expose both the all-cell pool and calibrated subset. E4 uses the pre-specified pooled random 5%/10% cells for both 20c RANDOM preps; calibration remains the separate E1 gate. Random 5c and NONPRIVATE+DI have no attack and are marked not evaluated.
- Random requests and NEVER controls are seeded. Adversarial requests and controls have the smallest original top-two membership gap. Final stream controls are distinct NEVER records matched by minimum-cost ambiguity-gap assignment. TPR is the maximum empirical TPR at FPR<=1%/5%, without interpolation. Excess metrics always subtract the same setting/seed's own FRESH.

Selected calibration: 130/138 cells pass. All failures remain in calibration.csv.

## Timing, streams, LSC and capacity law

- Scaling uses 50 independent seeded single-record requests per n/seed against one original, plus one independent 1% batch. All anchor hits count in the RANDOM mean; hit and non-hit medians are descriptive, with no forced hits or case exclusion. Ratios are matched/fresh UPDATE baselines divided by UPDATE, and total baselines divided by UPDATE+LABEL. E2 uses PUBLIC medians and RANDOM arithmetic means; slope fits use log latency versus log n. Loading, preprocessing, attacks, quality and audits are outside method timers.
- All main methods record UPDATE and LABEL separately. Full refits include anchor fitting, row construction and downstream work in UPDATE. NO-UNLEARN skips statistic changes but computes retained labels when called. Per-stage profiles and hit/recompute counters are in the raw tables. Cases resume from private local caches; no v1-v4 result is written.
- Stage 6 runs alpha=1 LSC on NUS-WIDE-OBJ only, with v4's NONPRIVATE and PUBLIC methods at random 5%/10%. lsc_five_dataset_utility.csv combines seed-mean base utility with the four unchanged v4 LSC datasets; the final macro is an equal-weight five-dataset mean. LSC UPDATE includes re-embedding and KMeans on all retained samples, as in v4; its LABEL timer only retrieves the resulting labels. LSC remains n-dependent and is separate from the MVAG UPDATE claim.
- V5 LSC statistic backend: Numba exact int64 limbs (single thread, fastmath=False). The already-installed Numba compiler accelerates the same per-row rounding and signed two-int64-limb accumulation, with fastmath and parallel execution disabled. lsc_backend_validation.csv verifies identical integer sums on all four full-size NUS targets saved by the v4 kernel. Compatible target/shadow caches were reused; interrupted CSVs are retained in lsc_numpy_attempt/. Original cached setup timings still reflect their NumPy fits; subsequent method timings use the compiled backend. The interrupted stage time remains included. If Numba is unavailable, the code falls back to the unchanged v4 NumPy kernel.
- Capacity analysis reads v3 capacity/main, v4 main selected NONPRIVATE, and v2 MVAG without new research fits. It pairs NO-UNLEARN and own FRESH per seed/rate over random 5%/10% source cells, records each source's attack, pools duplicate v3 main/sweep dataset/m cells once and keeps v3/v4 version families distinct. V2 points use its different 80% training/preprocessing/anchor/attack protocol, are hollow in the plot and do not enter Spearman correlation. Uncalibrated source cells are retained as requested.
- Stream requests are cumulative and keep global TRAIN indices stable. PUBLIC and RANDOM perform UPDATE only for each of 200 requests; LABEL and exact cold-rebuild audits run after request 200. NONPRIVATE matched retrains from its original initialization with all cumulative deletions. Final selected attacks compare all 200 deleted records with 200 matched NEVER controls.

## Results

| criterion | passed | observed | threshold | notes |
| --- | --- | --- | --- | --- |
| E1 | False | 130/138 (94.203%); maximum failures/dataset=5 | >=95% own-FRESH selected AUC in [.45,.55]; <=2 failing cells per dataset |  |
| E2 | True | NUS-WIDE-OBJ: PUBLIC median slope=0.0365, RANDOM mean slope=0.2744, MATCHED slope=1.3049; PUBLIC full ratios=257.89/705.53; RANDOM=23.85/68.41; Reuters: PUBLIC median slope=0.0678, RANDOM mean slope=0.1132, MATCHED slope=1.1026; PUBLIC full ratios=155.83/409.52; RANDOM=68.28/167.18 | Both datasets: PUBLIC median UPDATE slope<=.2; RANDOM mean UPDATE slope<=.3; MATCHED median slope>=.7; both speedups>=10x/30x | Ratios use matched/fresh UPDATE baselines; ratio of mean latencies for RANDOM, ratio of medians for PUBLIC. All 50 single requests count, including anchor hits. |
| E3 | True | macro ACC loss=0.017945; within .05 on 6/8; Caltech101-7:+0.0206, Handwritten:+0.0753, OutdoorScene:+0.0427, NUS-WIDE:-0.0121, MNIST-10k:+0.1011, ALOI:-0.0921, Reuters:+0.0248, NUS-WIDE-OBJ:-0.0167 | Macro ACC loss<=.03 and per-dataset loss<=.05 on >=6/8 datasets | Seed means first, then an equal-weight mean of all eight datasets. Main capacity 20c is fixed before utility evaluation. |
| E4 | True | 274/274 deterministic audits; distribution min p=0.558633; pooled excess AUC=0.000260; TPR ratio=1.065458 | All audits; all four p>.01; pooled R-DELETE excess AUC<=.02 and TPR ratio<=1.5 | Privacy pool: both 20c RANDOM preps, all random 5%/10% cells; calibrated-subset results are separately reported. |
| E5 | True | 6/6 NUS LSC audits; five-dataset macro ACC loss=-0.038147 | NUS LSC audits pass; five-dataset PUBLIC-LSC macro ACC loss<=.03 | Reads four v4 baseline LSC datasets at alpha=1 without rerunning or changing v4. Adds v5 NUS-WIDE-OBJ only. |
| E6 | True | rho=-0.654821; p=0.000116062; cells=29 | Spearman correlation <=-.5 over v3/v4 capacity cells | V2 is plotted as a distinct protocol and excluded from the correlation. Duplicate v3 main/sweep dataset/m cells are pooled once. |

Utility per dataset:

| dataset | NONPRIVATE+PUBLIC | PUBLIC+PUBLIC | RANDOM+DI | RANDOM+PUBLIC | NONPRIVATE+DI |
| --- | --- | --- | --- | --- | --- |
| Caltech101-7 | 0.5794 | 0.5765 | 0.5588 | 0.5609 | 0.5584 |
| Handwritten | 0.9087 | 0.8882 | 0.8333 | 0.8333 | 0.8385 |
| OutdoorScene | 0.6361 | 0.5804 | 0.5934 | 0.6324 | 0.6179 |
| NUS-WIDE | 0.2212 | 0.2008 | 0.2333 | 0.2396 | 0.2219 |
| MNIST-10k | 0.8222 | 0.8311 | 0.7211 | 0.7295 | 0.7756 |
| ALOI | 0.7020 | 0.7007 | 0.7941 | 0.8236 | 0.6314 |
| Reuters | 0.3389 | 0.3263 | 0.3141 | 0.5293 | 0.3319 |
| NUS-WIDE-OBJ | 0.1189 | 0.1387 | 0.1356 | 0.1357 | 0.1332 |

Five-dataset LSC utility:

| dataset | NONPRIVATE | PUBLIC | public_loss |
| --- | --- | --- | --- |
| Handwritten | 0.1667 | 0.2838 | -0.1172 |
| MNIST-10k | 0.3647 | 0.4205 | -0.0558 |
| NUS-WIDE-OBJ | 0.0668 | 0.0694 | -0.0026 |
| OutdoorScene | 0.1824 | 0.2195 | -0.0371 |
| Reuters | 0.3544 | 0.3325 | 0.0219 |

Capacity correlation:

| spearman_rho | p_value | n_cells | passed | pooling |
| --- | --- | --- | --- | --- |
| -0.6548 | 0.0001 | 29 | True | Unique version-family/dataset/m; duplicate v3 main/sweep cells averaged, v2 excluded |

5 base-health rows have nonconvergence or fewer occupied clusters than requested. They remain in base_health.csv and health_failures.csv; no unhealthy fit is silently filtered. Full health, calibration, scaling and privacy tables are CSV files, and the runner prints the seven requested final tables.

All requested criteria retain their thresholds. Failures are reported results, not reasons to change sampling, capacities or seeds.
