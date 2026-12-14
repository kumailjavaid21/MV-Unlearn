# v8 MV-Unlearn experiment record

The opening snapshot in `protected_before.csv` covers the v6, v6.1 and v7 source and result trees, their versioned launchers and tests, and the Ginart clone. It follows the v7 cache junction and hashes the files at its destination. `protected_after.csv` and `protected_check.json` are written by the closing verification. The supplied Python 3.11 interpreter runs the experiments with one numerical process and one thread per numerical library. CPU, RAM, environment variables and the detected native thread pools are in `environment.json`.

`E1/sanity.csv` compares fresh MNIST-10k fits to the seed-0 ACC in `results/v7/ginart_baselines.csv`. The NONPRIVATE fit uses the frozen PUBLIC-PREP TRAIN views and the original v6 training and spectral seeds. The PUBLIC fit reuses frozen anchors and permutations and rebuilds the entire TRAIN graph. Both ACC comparisons matched exactly.

## E1 audit protocol

- All updates invoke the v7 deletion code. TRAIN and NEVER views and record IDs come from the frozen job contexts under `results/v6/jobs/` or `results/v6_1/jobs/`. The audit reads the cached r=5m reservoir fits under `results/v7/cache/jobs/` and the original v6/v6.1 reference fits. It records comparisons and only aggregate key diagnostics.
- The cold PUBLIC graph uses the original frozen anchors and permutations. The cold RANDOM graph rebuilds all rows with the post-replacement slot injection, gathering each view's coordinates from the corresponding retained records. The cold RESERVOIR path refits on the retained records with the same private priorities and deterministic sorted-reservoir fits. Alignment follows each method's existing rule.
- Each audited array must match in shape, dtype, `np.array_equal`, and SHA-256 over C-order `.tobytes()`. Exact integer subtraction is used for maximum differences in integer components. The graph stores T as a signed 64-bit total per entry. The audit compares its signed high limb and unsigned low 32-bit limb separately for every ordered view pair. It also compares release constants, degree and the raw eigenvectors as additional diagnostics.
- The audit observes the eigenvalues and raw vectors returned by the actual v7 eigensolver call. Both paths otherwise run the same v7 solver, normalization and spectral k-means. The underlying calls pass no explicit starting vector. Any detected difference is recorded before any canonicalization.
- The two single-record probes for PUBLIC use the first two v7 independent requests. For each of RANDOM and RESERVOIR, the first hit and first miss in the public deletion permutation are selected. Batches use prefixes of the same permutation. Sequential requests use the v7 stream order. Probe priority order is fixed per split before running any deletion. Each cohort is intersected with the current case, with group counts recorded per row. LiRA features are the raw v7 graph features. The anchor-only feature is column zero, as selected by `v6/attack_scores.py`. The full feature matrix contains all columns.
- For cases with fewer than 200 deletions, every actual deleted record is a probe exactly once, sorted by ascending global record ID. The retained and NEVER groups each retain 200 probes. No duplicate, padded or substituted records are used. E1 uses exact bitwise comparison, so the count changes coverage only and does not affect statistical validity.

`E1/key_diagnostics.json` identifies the eligible v7 priority streams, key representation and exact tie counts. It counts identical numeric values globally and within each bank. Transient v7 distribution-trial keys are reconstructed from their original streams. E1 reuses the original keys and releases only aggregate counts, comparison hashes and metadata.

`E1/audit_cases.csv` records the dataset, method, prep, seed, request kind, stream position, and component for each comparison. It includes cohort counts, the actual dispatcher path, dtype and shape strings, the two hashes and maximum absolute difference. `equal` requires both value and byte equality. `values_equal` exposes byte-only differences such as signed zero. `E1/audit_summary.csv` has one row per case with its actual cohort sizes and pass counts. `E1/audit_component_summary.csv` groups totals by method, component and deleted-probe count. `E1/audit_mismatches.csv` preserves every failing comparison. `E1/status.json` records the gate and active audit time.

## E1 result

E1 passed. All 29,680 component comparisons agreed bitwise across 60 cells and 420 deletion cases. This includes the 315 short cases rerun with the confirmed deleted-probe order. Both the detailed and per-case audit CSVs record `n_deleted_probes`. The initial audit and confirmed rerun took 4,743.6 seconds together. All three audit tests passed.

Private priority keys are `float64` with 64 storage bits and 53 bits of uniform resolution. The tie rule is decreasing key, then increasing global record ID. The key scan found zero exact ties across 10,732,674 draws. The LAPACK `DSYEVR` calls supply no explicit deterministic start vector. Raw eigenvectors matched bitwise in all 420 cases, so no canonical form was needed. See `E1/README.md` and `E1/key_diagnostics.json`.

The pre-confirmation audit is archived in `E1/pre_policy_confirmation/`. `checkpoint_validation.json` records the original independent comparisons. `E1/confirmed_validation.json` records the full check after the short-case rerun.

## E2 efficiency protocol

The fast adapter uses a Philox counter keyed by scope and k-means++ step. The counter contains the global record ID. Its exponential priority is fixed for the record at that step across eligible sets. Both variants keep the nine v7 corrections and the same DC width and Q parameters. See `E2/E2a_validation.json` and `E2/E2a_sampling_validation.csv` for the forward, distribution and coupling checks.

The oracle receives post-deletion anchors and permutations from each measured Q or DC update. Its timer begins at slot comparison and includes row selection, graph statistics and the downstream solve. The cold-rebuild checks occur outside both clocks. Own refits use frozen PUBLIC anchors, the updated RANDOM injection or the retained same-key reservoir. The matched and fresh NONPRIVATE references share the deletion lists. Every fifth single request and all three batches have paired refit clocks in `E2/E2d_own_refit.csv`.

E2 completed in 23,961.5 seconds. The 120 baseline cells produced 6,120 request measurements. All 240 oracle audits matched their cold rebuilds for S0 and labels. The information-matched table has 5,100 request rows, and the own-refit table has 780 paired measurements across 3,180 requests. The 80 NONPRIVATE+DI fits cover ten seeds on each of eight datasets. Their utility decomposition contains 120 paired estimates.

## E3 implementation and measurements

The v8 graph stores compact nearest-index arrays and maintains one owned deleted-ID set. It materializes a cache when its overlay depth exceeds 64 and charges that work to the triggering request. Reservoir hits still rebuild the graph. Each measured v8 request records the selected update path, numerical cost estimates when the dispatcher runs, and elapsed UPDATE. One-record and all-record label queries use the same sparse vote and are measured separately.

The E3a equivalence gate passed all 24 dataset, method and seed cells. The full released state matched v7 in all 11,872 component comparisons over 168 deletion cases. The per-component comparisons are in `E3/E3a_equivalence.csv`.

The long streams use prefixes of the public v7 stream permutation. The amortized calculation interpolates per-request reference latency linearly between positions 0, 500, 1000, 1500 and 2000. It then sums the interpolated times and compares them with training plus cumulative UPDATE. The initial PUBLIC and RANDOM costs start with their frozen anchors and measure graph construction. RESERVOIR includes building its same-key anchors.

E3b recorded 6,000 request-mode measurements. Every TOTAL equals UPDATE plus LABEL-ALL. E3c recorded 72,000 measurements from 36 streams. Across the 36,000 paired requests, v7 and v8 agreed on each hit flag, dispatcher path, retained count and reservoir size. All 20 slope estimates used three-seed bootstrap intervals.

Memory experiments use isolated subprocesses. RSS sampling starts before loading the model context and runs every 10 ms. Logical array bytes sum unique retained array objects using their reported `nbytes`, including overlay parents and learner metadata. Preprocessing evaluation cohorts and on-disk private files are excluded from that logical count. The separate tracemalloc runs measure allocator peaks and contribute no reported UPDATE timings.

E3f completed all 288 profiles. The paired RSS and tracemalloc results occupy 144 rows in `E3/E3f_memory.csv`. The resumed part of E3 took 16,639.1 seconds.

## E4 dataset

The S²MVTC authors' repository links the Drive folder that provided `YoutubeFace_sel.mat`. The pinned file is 257,143,453 bytes. Its SHA-256 is `3ff8ff6df7b849dde1e1e8ad20ae4e119b7fd9199295cfdbbc54f42137b944e2`. Inspection of the MATLAB v7.3 HDF5 view cells and label vector confirmed 101,499 records, 31 classes and five views with dimensions 64, 512, 64, 647 and 838. The source and inspection are in `E4/acquisition.json` and `E4/verified_mat_schema.json`.

E4 schedules the seven base strategies on all five seeds before the exactness, efficiency and scaling runs. It keeps the compact fitted states for reuse in the efficiency measurements. The utility table uses NONPRIVATE with PUBLIC-PREP as its paired reference. The isolated memory subprocesses fit their assigned v7 or v8 implementation independently.

E4 recorded all 35 utility fits and 21 descriptive metric summaries. The split has 20,299 PUBLIC, 60,899 TRAIN and 20,301 NEVER records, with 620 anchors and 3,100 reservoir records. All 1,105 bitwise component comparisons passed across the 15 deletion cases.

E4 completed all 1,300 efficiency requests and all 25 matched-and-fresh retraining pairs. The scaling and memory coverage is listed in `results/final/package_coverage.csv`.

## Final-data checks

The final folder reports the available measured cells. `results/final/package_coverage.csv` records the completed and requested counts. Package logs and `compute_accounting.json` record elapsed time and any stop condition. On 2026-12-11 the user increased the shared compute budget from 12 to 24 hours while E2 was running. E1 and E2 time already spent counts toward the 24-hour total. See `budget_authorization.json`.

The overnight interruption ended E3f after 252 of 288 profile checkpoints. The restart reused those checkpoints and the completed E3a–E3e results. The budget charges the first E3 attempt through its recorded exit, including the interrupted profile. The idle interval before restart is excluded. At restart, 51,988.1 seconds had been charged and 34,411.9 seconds remained.

The archived 32-cell v6 dispatcher calibration and coefficients yield a median absolute relative error of 44.56% and a maximum of 258.17% when the predicted latency is compared with the measured latency of the predicted path. The expected-value checks retain these observed errors and separately record the brief's 1.7% and 6.6% values.
