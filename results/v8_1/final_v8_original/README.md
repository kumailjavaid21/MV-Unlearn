# MV-Unlearn final data package

This data package uses the paired, frozen v6, v6.1 and v7 results and the new v8 experiments.

Raw-input recomputation agreed to four significant figures on 130 of 130 sampled values.
Empty interval fields mark unavailable estimates. Infinite Hodges–Lehmann endpoints mark unbounded exact intervals. The 95% Student t summaries use one observation per seed.

Known-value checks are recorded in `known_value_checks.csv`. The observed values remain in the tables if they differ from the brief.

See `../v8/README.md`, `../v8/environment.json`, and the package status files for protocols, hardware, deviations, timing and skips.
The input and output SHA-256 inventory is `MANIFEST.csv`. Its own digest is in `../v8/final_manifest_sha256.json`.

CPU AMD Ryzen 7 9700X 8-Core Processor. RAM 33,462,759,424 bytes. The numerical experiments used one process.
Thread settings are OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1, MKL_NUM_THREADS=1, NUMEXPR_NUM_THREADS=1, NUMBA_NUM_THREADS=1, BLIS_NUM_THREADS=1, VECLIB_MAXIMUM_THREADS=1.
The authorized limit was 24 hours of total compute across the experiment and packaging stages.
The priority scan found 0 exact ties including the 811,992 new v8 keys. See `../v8/key_diagnostics_final.json`.

## Recorded package wall time

- E1 took 4743.580 seconds. Outcome pass.
- E2 took 23961.485 seconds. Outcome completed.
- E3 took 23283.048 seconds. Outcome interrupted.
- E3 took 16639.078 seconds. Outcome completed.
- E4 took 17655.281 seconds. Outcome budget_reached.

## Coverage and exceptions

- E3f resumed after an interruption. The restart reused all 252 completed profiles and charged the first attempt through its recorded exit.
- E4 reached the compute cutoff. Completed measurements are included.
- E2a provides original and fast Ginart timings under PUBLIC-PREP. E2c measures the validated fast adapter under DI-PREP.
- E4 reached the compute cutoff before completing the optional Ginart comparison.
- E4 scaling completed 2,644 of 3,000 planned request observations. See the stage log and status for the end condition.
- E4 memory completed 0 of 16 planned subprocess measurement observations. See the stage log and status for the end condition.
- `cost_error_median_pct` measured 44.5615. The brief specified 1.7.
- `cost_error_max_pct` measured 258.172. The brief specified 6.6.
The preservation result is in `../v8/protected_check.json`. The final verifier recomputes hashes from the original snapshot after all packages.
Amortized curves use measured refits at positions 0, 500, 1000, 1500 and 2000. Between checkpoints they interpolate per-request refit time linearly, then sum those times. The break-even request is the first position where the accumulated UPDATE and training cost is at most the accumulated interpolated refit cost.
PUBLIC and RANDOM training clocks for the stream comparison include cold graph construction from the pinned anchors. The RESERVOIR clock includes recomputing the same-key reservoir anchors. Train and memory clocks remain separate from the reported untraced UPDATE clocks.

## Sources

- `data/raw/large/YouTubeFace_sel_fea.mat`
- `results/v6/calibration.csv`
- `results/v6/capacity_law_cells.csv`
- `results/v6/dispatcher.json`
- `results/v6/dispatcher_calibration.csv`
- `results/v6/jobs/Handwritten_DI_50_0/context.pkl`
- `results/v6/jobs/Handwritten_PUBLIC_50_0/context.pkl`
- `results/v6/jobs/MNIST-10k_DI_50_0/context.pkl`
- `results/v6/jobs/MNIST-10k_PUBLIC_50_0/context.pkl`
- `results/v6/locality_source_v3.csv`
- `results/v6/paper/T1_datasets.csv`
- `results/v6/paper/T5_lsc_generality.csv`
- `results/v6/paper/T5_lsc_label_tuned_oracle.csv`
- `results/v6/paper/T5_lsc_unlearning.csv`
- `results/v6/pilot_results.csv`
- `results/v6/privacy.csv`
- `results/v6/scaling_v6.csv`
- `results/v6/sensitivity.csv`
- `results/v6/sota_context.csv`
- `results/v6_1/utility_base_fits.csv`
- `results/v7/exactness.csv`
- `results/v7/privacy.csv`
- `results/v7/privacy_calibration.csv`
- `results/v7/privacy_seeds.csv`
- `results/v7/public_ginart_comparison.csv`
- `results/v7/reference_utility_inference.csv`
- `results/v7/reference_utility_seeds.csv`
- `results/v7/reservoir_scaling.csv`
- `results/v7/reservoir_utility.csv`
- `results/v7/reservoir_utility_inference.csv`
- `results/v7/reservoir_utility_seeds.csv`
- `results/v7/timing_summary.csv`
- `results/v8/E1/audit_component_summary.csv`
- `results/v8/E1/audit_summary.csv`
- `results/v8/E1/status.json`
- `results/v8/E2/E2a_validation.json`
- `results/v8/E2/E2b_oracle.csv`
- `results/v8/E2/E2b_oracle_failures.csv`
- `results/v8/E2/E2c_information_matched.csv`
- `results/v8/E2/E2d_own_refit.csv`
- `results/v8/E2/E2e_nonprivate_di_seeds.csv`
- `results/v8/E2/E2e_utility_decomposition.csv`
- `results/v8/E2/checkpoints/Handwritten_0_DI_DC_fast.csv`
- `results/v8/E2/checkpoints/Handwritten_0_DI_Q_fast.csv`
- `results/v8/E2/checkpoints/Handwritten_0_PUBLIC_DC_fast.csv`
- `results/v8/E2/checkpoints/Handwritten_0_PUBLIC_DC_original.csv`
- `results/v8/E2/checkpoints/Handwritten_0_PUBLIC_Q_fast.csv`
- `results/v8/E2/checkpoints/Handwritten_0_PUBLIC_Q_original.csv`
- `results/v8/E2/checkpoints/Handwritten_1_DI_DC_fast.csv`
- `results/v8/E2/checkpoints/Handwritten_1_DI_Q_fast.csv`
- `results/v8/E2/checkpoints/Handwritten_1_PUBLIC_DC_fast.csv`
- `results/v8/E2/checkpoints/Handwritten_1_PUBLIC_DC_original.csv`
- `results/v8/E2/checkpoints/Handwritten_1_PUBLIC_Q_fast.csv`
- `results/v8/E2/checkpoints/Handwritten_1_PUBLIC_Q_original.csv`
- `results/v8/E2/checkpoints/Handwritten_2_DI_DC_fast.csv`
- `results/v8/E2/checkpoints/Handwritten_2_DI_Q_fast.csv`
- `results/v8/E2/checkpoints/Handwritten_2_PUBLIC_DC_fast.csv`
- `results/v8/E2/checkpoints/Handwritten_2_PUBLIC_DC_original.csv`
- `results/v8/E2/checkpoints/Handwritten_2_PUBLIC_Q_fast.csv`
- `results/v8/E2/checkpoints/Handwritten_2_PUBLIC_Q_original.csv`
- `results/v8/E2/checkpoints/Handwritten_3_DI_DC_fast.csv`
- `results/v8/E2/checkpoints/Handwritten_3_DI_Q_fast.csv`
- `results/v8/E2/checkpoints/Handwritten_3_PUBLIC_DC_fast.csv`
- `results/v8/E2/checkpoints/Handwritten_3_PUBLIC_DC_original.csv`
- `results/v8/E2/checkpoints/Handwritten_3_PUBLIC_Q_fast.csv`
- `results/v8/E2/checkpoints/Handwritten_3_PUBLIC_Q_original.csv`
- `results/v8/E2/checkpoints/Handwritten_4_DI_DC_fast.csv`
- `results/v8/E2/checkpoints/Handwritten_4_DI_Q_fast.csv`
- `results/v8/E2/checkpoints/Handwritten_4_PUBLIC_DC_fast.csv`
- `results/v8/E2/checkpoints/Handwritten_4_PUBLIC_DC_original.csv`
- `results/v8/E2/checkpoints/Handwritten_4_PUBLIC_Q_fast.csv`
- `results/v8/E2/checkpoints/Handwritten_4_PUBLIC_Q_original.csv`
- `results/v8/E2/checkpoints/MNIST-10k_0_DI_DC_fast.csv`
- `results/v8/E2/checkpoints/MNIST-10k_0_DI_Q_fast.csv`
- `results/v8/E2/checkpoints/MNIST-10k_0_PUBLIC_DC_fast.csv`
- `results/v8/E2/checkpoints/MNIST-10k_0_PUBLIC_DC_original.csv`
- `results/v8/E2/checkpoints/MNIST-10k_0_PUBLIC_Q_fast.csv`
- `results/v8/E2/checkpoints/MNIST-10k_0_PUBLIC_Q_original.csv`
- `results/v8/E2/checkpoints/MNIST-10k_1_DI_DC_fast.csv`
- `results/v8/E2/checkpoints/MNIST-10k_1_DI_Q_fast.csv`
- `results/v8/E2/checkpoints/MNIST-10k_1_PUBLIC_DC_fast.csv`
- `results/v8/E2/checkpoints/MNIST-10k_1_PUBLIC_DC_original.csv`
- `results/v8/E2/checkpoints/MNIST-10k_1_PUBLIC_Q_fast.csv`
- `results/v8/E2/checkpoints/MNIST-10k_1_PUBLIC_Q_original.csv`
- `results/v8/E2/checkpoints/MNIST-10k_2_DI_DC_fast.csv`
- `results/v8/E2/checkpoints/MNIST-10k_2_DI_Q_fast.csv`
- `results/v8/E2/checkpoints/MNIST-10k_2_PUBLIC_DC_fast.csv`
- `results/v8/E2/checkpoints/MNIST-10k_2_PUBLIC_DC_original.csv`
- `results/v8/E2/checkpoints/MNIST-10k_2_PUBLIC_Q_fast.csv`
- `results/v8/E2/checkpoints/MNIST-10k_2_PUBLIC_Q_original.csv`
- `results/v8/E2/checkpoints/MNIST-10k_3_DI_DC_fast.csv`
- `results/v8/E2/checkpoints/MNIST-10k_3_DI_Q_fast.csv`
- `results/v8/E2/checkpoints/MNIST-10k_3_PUBLIC_DC_fast.csv`
- `results/v8/E2/checkpoints/MNIST-10k_3_PUBLIC_DC_original.csv`
- `results/v8/E2/checkpoints/MNIST-10k_3_PUBLIC_Q_fast.csv`
- `results/v8/E2/checkpoints/MNIST-10k_3_PUBLIC_Q_original.csv`
- `results/v8/E2/checkpoints/MNIST-10k_4_DI_DC_fast.csv`
- `results/v8/E2/checkpoints/MNIST-10k_4_DI_Q_fast.csv`
- `results/v8/E2/checkpoints/MNIST-10k_4_PUBLIC_DC_fast.csv`
- `results/v8/E2/checkpoints/MNIST-10k_4_PUBLIC_DC_original.csv`
- `results/v8/E2/checkpoints/MNIST-10k_4_PUBLIC_Q_fast.csv`
- `results/v8/E2/checkpoints/MNIST-10k_4_PUBLIC_Q_original.csv`
- `results/v8/E2/checkpoints/NUS-WIDE-OBJ_0_DI_DC_fast.csv`
- `results/v8/E2/checkpoints/NUS-WIDE-OBJ_0_DI_Q_fast.csv`
- `results/v8/E2/checkpoints/NUS-WIDE-OBJ_0_PUBLIC_DC_fast.csv`
- `results/v8/E2/checkpoints/NUS-WIDE-OBJ_0_PUBLIC_DC_original.csv`
- `results/v8/E2/checkpoints/NUS-WIDE-OBJ_0_PUBLIC_Q_fast.csv`
- `results/v8/E2/checkpoints/NUS-WIDE-OBJ_0_PUBLIC_Q_original.csv`
- `results/v8/E2/checkpoints/NUS-WIDE-OBJ_1_DI_DC_fast.csv`
- `results/v8/E2/checkpoints/NUS-WIDE-OBJ_1_DI_Q_fast.csv`
- `results/v8/E2/checkpoints/NUS-WIDE-OBJ_1_PUBLIC_DC_fast.csv`
- `results/v8/E2/checkpoints/NUS-WIDE-OBJ_1_PUBLIC_DC_original.csv`
- `results/v8/E2/checkpoints/NUS-WIDE-OBJ_1_PUBLIC_Q_fast.csv`
- `results/v8/E2/checkpoints/NUS-WIDE-OBJ_1_PUBLIC_Q_original.csv`
- `results/v8/E2/checkpoints/NUS-WIDE-OBJ_2_DI_DC_fast.csv`
- `results/v8/E2/checkpoints/NUS-WIDE-OBJ_2_DI_Q_fast.csv`
- `results/v8/E2/checkpoints/NUS-WIDE-OBJ_2_PUBLIC_DC_fast.csv`
- `results/v8/E2/checkpoints/NUS-WIDE-OBJ_2_PUBLIC_DC_original.csv`
- `results/v8/E2/checkpoints/NUS-WIDE-OBJ_2_PUBLIC_Q_fast.csv`
- `results/v8/E2/checkpoints/NUS-WIDE-OBJ_2_PUBLIC_Q_original.csv`
- `results/v8/E2/checkpoints/NUS-WIDE-OBJ_3_DI_DC_fast.csv`
- `results/v8/E2/checkpoints/NUS-WIDE-OBJ_3_DI_Q_fast.csv`
- `results/v8/E2/checkpoints/NUS-WIDE-OBJ_3_PUBLIC_DC_fast.csv`
- `results/v8/E2/checkpoints/NUS-WIDE-OBJ_3_PUBLIC_DC_original.csv`
- `results/v8/E2/checkpoints/NUS-WIDE-OBJ_3_PUBLIC_Q_fast.csv`
- `results/v8/E2/checkpoints/NUS-WIDE-OBJ_3_PUBLIC_Q_original.csv`
- `results/v8/E2/checkpoints/NUS-WIDE-OBJ_4_DI_DC_fast.csv`
- `results/v8/E2/checkpoints/NUS-WIDE-OBJ_4_DI_Q_fast.csv`
- `results/v8/E2/checkpoints/NUS-WIDE-OBJ_4_PUBLIC_DC_fast.csv`
- `results/v8/E2/checkpoints/NUS-WIDE-OBJ_4_PUBLIC_DC_original.csv`
- `results/v8/E2/checkpoints/NUS-WIDE-OBJ_4_PUBLIC_Q_fast.csv`
- `results/v8/E2/checkpoints/NUS-WIDE-OBJ_4_PUBLIC_Q_original.csv`
- `results/v8/E2/checkpoints/Reuters_0_DI_DC_fast.csv`
- `results/v8/E2/checkpoints/Reuters_0_DI_Q_fast.csv`
- `results/v8/E2/checkpoints/Reuters_0_PUBLIC_DC_fast.csv`
- `results/v8/E2/checkpoints/Reuters_0_PUBLIC_DC_original.csv`
- `results/v8/E2/checkpoints/Reuters_0_PUBLIC_Q_fast.csv`
- `results/v8/E2/checkpoints/Reuters_0_PUBLIC_Q_original.csv`
- `results/v8/E2/checkpoints/Reuters_1_DI_DC_fast.csv`
- `results/v8/E2/checkpoints/Reuters_1_DI_Q_fast.csv`
- `results/v8/E2/checkpoints/Reuters_1_PUBLIC_DC_fast.csv`
- `results/v8/E2/checkpoints/Reuters_1_PUBLIC_DC_original.csv`
- `results/v8/E2/checkpoints/Reuters_1_PUBLIC_Q_fast.csv`
- `results/v8/E2/checkpoints/Reuters_1_PUBLIC_Q_original.csv`
- `results/v8/E2/checkpoints/Reuters_2_DI_DC_fast.csv`
- `results/v8/E2/checkpoints/Reuters_2_DI_Q_fast.csv`
- `results/v8/E2/checkpoints/Reuters_2_PUBLIC_DC_fast.csv`
- `results/v8/E2/checkpoints/Reuters_2_PUBLIC_DC_original.csv`
- `results/v8/E2/checkpoints/Reuters_2_PUBLIC_Q_fast.csv`
- `results/v8/E2/checkpoints/Reuters_2_PUBLIC_Q_original.csv`
- `results/v8/E2/checkpoints/Reuters_3_DI_DC_fast.csv`
- `results/v8/E2/checkpoints/Reuters_3_DI_Q_fast.csv`
- `results/v8/E2/checkpoints/Reuters_3_PUBLIC_DC_fast.csv`
- `results/v8/E2/checkpoints/Reuters_3_PUBLIC_DC_original.csv`
- `results/v8/E2/checkpoints/Reuters_3_PUBLIC_Q_fast.csv`
- `results/v8/E2/checkpoints/Reuters_3_PUBLIC_Q_original.csv`
- `results/v8/E2/checkpoints/Reuters_4_DI_DC_fast.csv`
- `results/v8/E2/checkpoints/Reuters_4_DI_Q_fast.csv`
- `results/v8/E2/checkpoints/Reuters_4_PUBLIC_DC_fast.csv`
- `results/v8/E2/checkpoints/Reuters_4_PUBLIC_DC_original.csv`
- `results/v8/E2/checkpoints/Reuters_4_PUBLIC_Q_fast.csv`
- `results/v8/E2/checkpoints/Reuters_4_PUBLIC_Q_original.csv`
- `results/v8/E2/status.json`
- `results/v8/E3/E3a_equivalence.csv`
- `results/v8/E3/E3b_latency.csv`
- `results/v8/E3/E3c_nonprivate_checkpoints.csv`
- `results/v8/E3/E3c_slopes.csv`
- `results/v8/E3/E3c_stream.csv`
- `results/v8/E3/E3d_batch_size.csv`
- `results/v8/E3/E3e_amortized.csv`
- `results/v8/E3/E3f_memory.csv`
- `results/v8/E3/E3f_memory_runs.csv`
- `results/v8/E3/E3f_status.json`
- `results/v8/E3/checkpoints/batch_Handwritten_0.csv`
- `results/v8/E3/checkpoints/batch_Handwritten_1.csv`
- `results/v8/E3/checkpoints/batch_Handwritten_2.csv`
- `results/v8/E3/checkpoints/batch_Handwritten_3.csv`
- `results/v8/E3/checkpoints/batch_Handwritten_4.csv`
- `results/v8/E3/checkpoints/batch_MNIST-10k_0.csv`
- `results/v8/E3/checkpoints/batch_MNIST-10k_1.csv`
- `results/v8/E3/checkpoints/batch_MNIST-10k_2.csv`
- `results/v8/E3/checkpoints/batch_MNIST-10k_3.csv`
- `results/v8/E3/checkpoints/batch_MNIST-10k_4.csv`
- `results/v8/E3/checkpoints/batch_NUS-WIDE-OBJ_0.csv`
- `results/v8/E3/checkpoints/batch_NUS-WIDE-OBJ_1.csv`
- `results/v8/E3/checkpoints/batch_NUS-WIDE-OBJ_2.csv`
- `results/v8/E3/checkpoints/batch_NUS-WIDE-OBJ_3.csv`
- `results/v8/E3/checkpoints/batch_NUS-WIDE-OBJ_4.csv`
- `results/v8/E3/checkpoints/batch_Reuters_0.csv`
- `results/v8/E3/checkpoints/batch_Reuters_1.csv`
- `results/v8/E3/checkpoints/batch_Reuters_2.csv`
- `results/v8/E3/checkpoints/batch_Reuters_3.csv`
- `results/v8/E3/checkpoints/batch_Reuters_4.csv`
- `results/v8/E3/checkpoints/checkpoint_retrain_NUS-WIDE-OBJ_0.csv`
- `results/v8/E3/checkpoints/checkpoint_retrain_NUS-WIDE-OBJ_1.csv`
- `results/v8/E3/checkpoints/checkpoint_retrain_NUS-WIDE-OBJ_2.csv`
- `results/v8/E3/checkpoints/checkpoint_retrain_Reuters_0.csv`
- `results/v8/E3/checkpoints/checkpoint_retrain_Reuters_1.csv`
- `results/v8/E3/checkpoints/checkpoint_retrain_Reuters_2.csv`
- `results/v8/E3/checkpoints/equivalence_Handwritten_PUBLIC_0.csv`
- `results/v8/E3/checkpoints/equivalence_Handwritten_PUBLIC_1.csv`
- `results/v8/E3/checkpoints/equivalence_Handwritten_RANDOM_0.csv`
- `results/v8/E3/checkpoints/equivalence_Handwritten_RANDOM_1.csv`
- `results/v8/E3/checkpoints/equivalence_Handwritten_RESERVOIR_0.csv`
- `results/v8/E3/checkpoints/equivalence_Handwritten_RESERVOIR_1.csv`
- `results/v8/E3/checkpoints/equivalence_MNIST-10k_PUBLIC_0.csv`
- `results/v8/E3/checkpoints/equivalence_MNIST-10k_PUBLIC_1.csv`
- `results/v8/E3/checkpoints/equivalence_MNIST-10k_RANDOM_0.csv`
- `results/v8/E3/checkpoints/equivalence_MNIST-10k_RANDOM_1.csv`
- `results/v8/E3/checkpoints/equivalence_MNIST-10k_RESERVOIR_0.csv`
- `results/v8/E3/checkpoints/equivalence_MNIST-10k_RESERVOIR_1.csv`
- `results/v8/E3/checkpoints/equivalence_NUS-WIDE-OBJ_PUBLIC_0.csv`
- `results/v8/E3/checkpoints/equivalence_NUS-WIDE-OBJ_PUBLIC_1.csv`
- `results/v8/E3/checkpoints/equivalence_NUS-WIDE-OBJ_RANDOM_0.csv`
- `results/v8/E3/checkpoints/equivalence_NUS-WIDE-OBJ_RANDOM_1.csv`
- `results/v8/E3/checkpoints/equivalence_NUS-WIDE-OBJ_RESERVOIR_0.csv`
- `results/v8/E3/checkpoints/equivalence_NUS-WIDE-OBJ_RESERVOIR_1.csv`
- `results/v8/E3/checkpoints/equivalence_Reuters_PUBLIC_0.csv`
- `results/v8/E3/checkpoints/equivalence_Reuters_PUBLIC_1.csv`
- `results/v8/E3/checkpoints/equivalence_Reuters_RANDOM_0.csv`
- `results/v8/E3/checkpoints/equivalence_Reuters_RANDOM_1.csv`
- `results/v8/E3/checkpoints/equivalence_Reuters_RESERVOIR_0.csv`
- `results/v8/E3/checkpoints/equivalence_Reuters_RESERVOIR_1.csv`
- `results/v8/E3/checkpoints/latency_Handwritten_PUBLIC_0.csv`
- `results/v8/E3/checkpoints/latency_Handwritten_PUBLIC_1.csv`
- `results/v8/E3/checkpoints/latency_Handwritten_PUBLIC_2.csv`
- `results/v8/E3/checkpoints/latency_Handwritten_PUBLIC_3.csv`
- `results/v8/E3/checkpoints/latency_Handwritten_PUBLIC_4.csv`
- `results/v8/E3/checkpoints/latency_Handwritten_RANDOM_0.csv`
- `results/v8/E3/checkpoints/latency_Handwritten_RANDOM_1.csv`
- `results/v8/E3/checkpoints/latency_Handwritten_RANDOM_2.csv`
- `results/v8/E3/checkpoints/latency_Handwritten_RANDOM_3.csv`
- `results/v8/E3/checkpoints/latency_Handwritten_RANDOM_4.csv`
- `results/v8/E3/checkpoints/latency_Handwritten_RESERVOIR_0.csv`
- `results/v8/E3/checkpoints/latency_Handwritten_RESERVOIR_1.csv`
- `results/v8/E3/checkpoints/latency_Handwritten_RESERVOIR_2.csv`
- `results/v8/E3/checkpoints/latency_Handwritten_RESERVOIR_3.csv`
- `results/v8/E3/checkpoints/latency_Handwritten_RESERVOIR_4.csv`
- `results/v8/E3/checkpoints/latency_MNIST-10k_PUBLIC_0.csv`
- `results/v8/E3/checkpoints/latency_MNIST-10k_PUBLIC_1.csv`
- `results/v8/E3/checkpoints/latency_MNIST-10k_PUBLIC_2.csv`
- `results/v8/E3/checkpoints/latency_MNIST-10k_PUBLIC_3.csv`
- `results/v8/E3/checkpoints/latency_MNIST-10k_PUBLIC_4.csv`
- `results/v8/E3/checkpoints/latency_MNIST-10k_RANDOM_0.csv`
- `results/v8/E3/checkpoints/latency_MNIST-10k_RANDOM_1.csv`
- `results/v8/E3/checkpoints/latency_MNIST-10k_RANDOM_2.csv`
- `results/v8/E3/checkpoints/latency_MNIST-10k_RANDOM_3.csv`
- `results/v8/E3/checkpoints/latency_MNIST-10k_RANDOM_4.csv`
- `results/v8/E3/checkpoints/latency_MNIST-10k_RESERVOIR_0.csv`
- `results/v8/E3/checkpoints/latency_MNIST-10k_RESERVOIR_1.csv`
- `results/v8/E3/checkpoints/latency_MNIST-10k_RESERVOIR_2.csv`
- `results/v8/E3/checkpoints/latency_MNIST-10k_RESERVOIR_3.csv`
- `results/v8/E3/checkpoints/latency_MNIST-10k_RESERVOIR_4.csv`
- `results/v8/E3/checkpoints/latency_NUS-WIDE-OBJ_PUBLIC_0.csv`
- `results/v8/E3/checkpoints/latency_NUS-WIDE-OBJ_PUBLIC_1.csv`
- `results/v8/E3/checkpoints/latency_NUS-WIDE-OBJ_PUBLIC_2.csv`
- `results/v8/E3/checkpoints/latency_NUS-WIDE-OBJ_PUBLIC_3.csv`
- `results/v8/E3/checkpoints/latency_NUS-WIDE-OBJ_PUBLIC_4.csv`
- `results/v8/E3/checkpoints/latency_NUS-WIDE-OBJ_RANDOM_0.csv`
- `results/v8/E3/checkpoints/latency_NUS-WIDE-OBJ_RANDOM_1.csv`
- `results/v8/E3/checkpoints/latency_NUS-WIDE-OBJ_RANDOM_2.csv`
- `results/v8/E3/checkpoints/latency_NUS-WIDE-OBJ_RANDOM_3.csv`
- `results/v8/E3/checkpoints/latency_NUS-WIDE-OBJ_RANDOM_4.csv`
- `results/v8/E3/checkpoints/latency_NUS-WIDE-OBJ_RESERVOIR_0.csv`
- `results/v8/E3/checkpoints/latency_NUS-WIDE-OBJ_RESERVOIR_1.csv`
- `results/v8/E3/checkpoints/latency_NUS-WIDE-OBJ_RESERVOIR_2.csv`
- `results/v8/E3/checkpoints/latency_NUS-WIDE-OBJ_RESERVOIR_3.csv`
- `results/v8/E3/checkpoints/latency_NUS-WIDE-OBJ_RESERVOIR_4.csv`
- `results/v8/E3/checkpoints/latency_Reuters_PUBLIC_0.csv`
- `results/v8/E3/checkpoints/latency_Reuters_PUBLIC_1.csv`
- `results/v8/E3/checkpoints/latency_Reuters_PUBLIC_2.csv`
- `results/v8/E3/checkpoints/latency_Reuters_PUBLIC_3.csv`
- `results/v8/E3/checkpoints/latency_Reuters_PUBLIC_4.csv`
- `results/v8/E3/checkpoints/latency_Reuters_RANDOM_0.csv`
- `results/v8/E3/checkpoints/latency_Reuters_RANDOM_1.csv`
- `results/v8/E3/checkpoints/latency_Reuters_RANDOM_2.csv`
- `results/v8/E3/checkpoints/latency_Reuters_RANDOM_3.csv`
- `results/v8/E3/checkpoints/latency_Reuters_RANDOM_4.csv`
- `results/v8/E3/checkpoints/latency_Reuters_RESERVOIR_0.csv`
- `results/v8/E3/checkpoints/latency_Reuters_RESERVOIR_1.csv`
- `results/v8/E3/checkpoints/latency_Reuters_RESERVOIR_2.csv`
- `results/v8/E3/checkpoints/latency_Reuters_RESERVOIR_3.csv`
- `results/v8/E3/checkpoints/latency_Reuters_RESERVOIR_4.csv`
- `results/v8/E3/checkpoints/stream_NUS-WIDE-OBJ_PUBLIC_0_v7.csv`
- `results/v8/E3/checkpoints/stream_NUS-WIDE-OBJ_PUBLIC_0_v8.csv`
- `results/v8/E3/checkpoints/stream_NUS-WIDE-OBJ_PUBLIC_1_v7.csv`
- `results/v8/E3/checkpoints/stream_NUS-WIDE-OBJ_PUBLIC_1_v8.csv`
- `results/v8/E3/checkpoints/stream_NUS-WIDE-OBJ_PUBLIC_2_v7.csv`
- `results/v8/E3/checkpoints/stream_NUS-WIDE-OBJ_PUBLIC_2_v8.csv`
- `results/v8/E3/checkpoints/stream_NUS-WIDE-OBJ_RANDOM_0_v7.csv`
- `results/v8/E3/checkpoints/stream_NUS-WIDE-OBJ_RANDOM_0_v8.csv`
- `results/v8/E3/checkpoints/stream_NUS-WIDE-OBJ_RANDOM_1_v7.csv`
- `results/v8/E3/checkpoints/stream_NUS-WIDE-OBJ_RANDOM_1_v8.csv`
- `results/v8/E3/checkpoints/stream_NUS-WIDE-OBJ_RANDOM_2_v7.csv`
- `results/v8/E3/checkpoints/stream_NUS-WIDE-OBJ_RANDOM_2_v8.csv`
- `results/v8/E3/checkpoints/stream_NUS-WIDE-OBJ_RESERVOIR_0_v7.csv`
- `results/v8/E3/checkpoints/stream_NUS-WIDE-OBJ_RESERVOIR_0_v8.csv`
- `results/v8/E3/checkpoints/stream_NUS-WIDE-OBJ_RESERVOIR_1_v7.csv`
- `results/v8/E3/checkpoints/stream_NUS-WIDE-OBJ_RESERVOIR_1_v8.csv`
- `results/v8/E3/checkpoints/stream_NUS-WIDE-OBJ_RESERVOIR_2_v7.csv`
- `results/v8/E3/checkpoints/stream_NUS-WIDE-OBJ_RESERVOIR_2_v8.csv`
- `results/v8/E3/checkpoints/stream_Reuters_PUBLIC_0_v7.csv`
- `results/v8/E3/checkpoints/stream_Reuters_PUBLIC_0_v8.csv`
- `results/v8/E3/checkpoints/stream_Reuters_PUBLIC_1_v7.csv`
- `results/v8/E3/checkpoints/stream_Reuters_PUBLIC_1_v8.csv`
- `results/v8/E3/checkpoints/stream_Reuters_PUBLIC_2_v7.csv`
- `results/v8/E3/checkpoints/stream_Reuters_PUBLIC_2_v8.csv`
- `results/v8/E3/checkpoints/stream_Reuters_RANDOM_0_v7.csv`
- `results/v8/E3/checkpoints/stream_Reuters_RANDOM_0_v8.csv`
- `results/v8/E3/checkpoints/stream_Reuters_RANDOM_1_v7.csv`
- `results/v8/E3/checkpoints/stream_Reuters_RANDOM_1_v8.csv`
- `results/v8/E3/checkpoints/stream_Reuters_RANDOM_2_v7.csv`
- `results/v8/E3/checkpoints/stream_Reuters_RANDOM_2_v8.csv`
- `results/v8/E3/checkpoints/stream_Reuters_RESERVOIR_0_v7.csv`
- `results/v8/E3/checkpoints/stream_Reuters_RESERVOIR_0_v8.csv`
- `results/v8/E3/checkpoints/stream_Reuters_RESERVOIR_1_v7.csv`
- `results/v8/E3/checkpoints/stream_Reuters_RESERVOIR_1_v8.csv`
- `results/v8/E3/checkpoints/stream_Reuters_RESERVOIR_2_v7.csv`
- `results/v8/E3/checkpoints/stream_Reuters_RESERVOIR_2_v8.csv`
- `results/v8/E3/status.json`
- `results/v8/E4/acquisition.json`
- `results/v8/E4/data_validation.json`
- `results/v8/E4/efficiency.csv`
- `results/v8/E4/exactness.csv`
- `results/v8/E4/retraining.csv`
- `results/v8/E4/scaling.csv`
- `results/v8/E4/summary.csv`
- `results/v8/E4/utility_seeds.csv`
- `results/v8/E4/verified_mat_schema.json`
- `results/v8/budget_authorization.json`
- `results/v8/compute_outcomes.json`
- `results/v8/environment.json`
- `results/v8/interrupted_compute_outcomes.json`
- `results/v8/key_diagnostics_final.json`
- `results/v8/protected_before.csv`

## Column dictionary

`source_file` names the row input. `source_rule` identifies its selection, join or aggregation. `run` identifies the source experiment version. Timing columns whose name ends in `_seconds` are in seconds. Memory fields ending in `_bytes` are in bytes. Accuracy, rates and fractions are unitless proportions.

### F01_audit_teaser.csv

- `dataset` means dataset identifier.
- `study` means study.
- `pipeline` means pipeline.
- `strategy` means anchor construction policy.
- `prep` means frozen PUBLIC-PREP or data-independent DI-PREP.
- `multiple` means multiple.
- `setting` means setting.
- `rate` means nominal fraction deleted.
- `method` means fit, update or comparison method.
- `attack` means attack.
- `selected_components` means selected components.
- `n_seeds` means n seeds.
- `auc` means auc.
- `tpr_at_1fpr` means tpr at 1fpr.
- `excess_auc` means excess auc.
- `auc_ci_low` means auc ci low.
- `auc_ci_high` means auc ci high.
- `tpr_at_1fpr_ci_low` means tpr at 1fpr ci low.
- `tpr_at_1fpr_ci_high` means tpr at 1fpr ci high.
- `excess_auc_ci_low` means excess auc ci low.
- `excess_auc_ci_high` means excess auc ci high.
- `excess_tpr_at_1fpr_ci_low` means excess tpr at 1fpr ci low.
- `excess_tpr_at_1fpr_ci_high` means excess tpr at 1fpr ci high.
- `headline` means headline.
- `calibrated` means FRESH AUC is between 0.45 and 0.55 and its interval covers 0.5.
- `excess_tpr_at_1fpr` means excess tpr at 1fpr.
- `source_file` means primary input file for the observation.
- `source_rule` means selection, join or aggregation applied to the inputs.
- `run` means source experiment version.
- `r_multiple` means r multiple.
- `fresh_auc` means fresh auc.
- `fresh_tpr_at_1fpr` means fresh tpr at 1fpr.
- `excess_auc_sd` means excess auc sd.
- `tpr_at_1fpr_sd` means tpr at 1fpr sd.
- `metric` means quantity described by the estimate fields.
- `mean` means arithmetic mean of seed observations, or the named point estimate.
- `sd` means sample standard deviation across seed observations.
- `n` means number of observations supporting the estimate, or sample count in the dataset inventory.
- `ci_low` means lower confidence limit for the estimate.
- `ci_high` means upper confidence limit for the estimate.
- `ci_method` means interval procedure or reason an interval is unavailable.

### F02_capacity_law.csv

- `family` means family.
- `dataset` means dataset identifier.
- `n_anchors` means anchors per view.
- `samples_per_anchor` means samples per anchor.
- `excess_auc_vs_fresh` means excess auc vs fresh.
- `anchors_per_sample` means anchors per sample.
- `mean` means arithmetic mean of seed observations, or the named point estimate.
- `sd` means sample standard deviation across seed observations.
- `n` means number of observations supporting the estimate, or sample count in the dataset inventory.
- `ci_low` means lower confidence limit for the estimate.
- `ci_high` means upper confidence limit for the estimate.
- `ci_method` means interval procedure or reason an interval is unavailable.
- `source_file` means primary input file for the observation.
- `source_rule` means selection, join or aggregation applied to the inputs.
- `run` means source experiment version.

### F03_scaling.csv

- `dataset` means dataset identifier.
- `prep` means frozen PUBLIC-PREP or data-independent DI-PREP.
- `method` means fit, update or comparison method.
- `n_train` means number of TRAIN records before deletion.
- `n_anchors` means anchors per view.
- `metric` means quantity described by the estimate fields.
- `mean` means arithmetic mean of seed observations, or the named point estimate.
- `sd` means sample standard deviation across seed observations.
- `n` means number of observations supporting the estimate, or sample count in the dataset inventory.
- `ci_low` means lower confidence limit for the estimate.
- `ci_high` means upper confidence limit for the estimate.
- `ci_method` means interval procedure or reason an interval is unavailable.
- `n_requests` means n requests.
- `source_file` means primary input file for the observation.
- `source_rule` means selection, join or aggregation applied to the inputs.
- `run` means source experiment version.

### F04_stream.csv

- `dataset` means dataset identifier.
- `seed` means public split seed index.
- `method` means fit, update or comparison method.
- `prep` means frozen PUBLIC-PREP or data-independent DI-PREP.
- `implementation` means code version under measurement.
- `position` means one-based deletion number in a stream, with checkpoint zero for its initial fit.
- `update_ms` means update ms.
- `hit` means hit.
- `path` means path.
- `n_retained` means n retained.
- `r_fraction` means initial or current reservoir occupancy divided by the corresponding TRAIN count.
- `r` means reservoir records.
- `train_seconds` means train seconds.
- `estimated_incremental` means estimated incremental.
- `estimated_rebuild` means estimated rebuild.
- `compaction_seconds` means compaction seconds.
- `rolling_mean_ms_50` means rolling mean ms 50.
- `mean` means arithmetic mean of seed observations, or the named point estimate.
- `sd` means sample standard deviation across seed observations.
- `n` means number of observations supporting the estimate, or sample count in the dataset inventory.
- `ci_low` means lower confidence limit for the estimate.
- `ci_high` means upper confidence limit for the estimate.
- `ci_method` means interval procedure or reason an interval is unavailable.
- `source_file` means primary input file for the observation.
- `source_rule` means selection, join or aggregation applied to the inputs.
- `run` means source experiment version.

### F05_sensitivity.csv

- `dataset` means dataset identifier.
- `strategy` means anchor construction policy.
- `prep` means frozen PUBLIC-PREP or data-independent DI-PREP.
- `multiple` means multiple.
- `k` means k.
- `dim` means dim.
- `design` means design.
- `metric` means quantity described by the estimate fields.
- `mean` means arithmetic mean of seed observations, or the named point estimate.
- `sd` means sample standard deviation across seed observations.
- `n` means number of observations supporting the estimate, or sample count in the dataset inventory.
- `ci_low` means lower confidence limit for the estimate.
- `ci_high` means upper confidence limit for the estimate.
- `ci_method` means interval procedure or reason an interval is unavailable.
- `source_file` means primary input file for the observation.
- `source_rule` means selection, join or aggregation applied to the inputs.
- `run` means source experiment version.

### F06_locality.csv

- `dataset` means dataset identifier.
- `seed` means public split seed index.
- `model` means model.
- `strategy` means anchor construction policy.
- `rho` means rho.
- `g_scale` means g scale.
- `n_anchors` means anchors per view.
- `epsilon` means epsilon.
- `chosen_m` means chosen m.
- `n_train` means number of TRAIN records before deletion.
- `n_never` means n never.
- `n_shadows` means n shadows.
- `setting` means setting.
- `rate` means nominal fraction deleted.
- `method` means fit, update or comparison method.
- `view` means view.
- `fraction_anchors_moved` means fraction anchors moved.
- `predicted_unchanged` means predicted unchanged.
- `observed_unchanged` means observed unchanged.
- `calibrated` means FRESH AUC is between 0.45 and 0.55 and its interval covers 0.5.
- `calibration_status` means calibration status.
- `anchor_calibration_status` means anchor calibration status.
- `mean` means arithmetic mean of seed observations, or the named point estimate.
- `sd` means sample standard deviation across seed observations.
- `n` means number of observations supporting the estimate, or sample count in the dataset inventory.
- `ci_low` means lower confidence limit for the estimate.
- `ci_high` means upper confidence limit for the estimate.
- `ci_method` means interval procedure or reason an interval is unavailable.
- `source_file` means primary input file for the observation.
- `source_rule` means selection, join or aggregation applied to the inputs.
- `run` means source experiment version.

### F07_reservoir_frontier.csv

- `dataset` means dataset identifier.
- `strategy` means anchor construction policy.
- `prep` means frozen PUBLIC-PREP or data-independent DI-PREP.
- `r_multiple` means r multiple.
- `n_anchors` means anchors per view.
- `method` means fit, update or comparison method.
- `request_type` means single request or batch-size label.
- `mean_update_ms` means mean update ms.
- `seed_mean_sd_ms` means seed mean sd ms.
- `median_update_ms` means median update ms.
- `p99_update_ms` means p99 update ms.
- `hit_fraction` means fraction of requests that touched an anchor or reservoir member under the method’s hit rule.
- `n_seeds` means n seeds.
- `n_requests` means n requests.
- `paths` means paths.
- `r` means reservoir records.
- `n_train` means number of TRAIN records before deletion.
- `acc_mean` means acc mean.
- `acc_std` means acc std.
- `metric` means quantity described by the estimate fields.
- `mean_paired_difference` means mean paired difference.
- `wilcoxon_p` means wilcoxon p.
- `n_pairs` means n pairs.
- `hl_difference` means Hodges–Lehmann paired shift in candidate-minus-reference order.
- `hl_ci_low` means lower exact signed-rank confidence limit for the paired shift.
- `hl_ci_high` means upper exact signed-rank confidence limit for the paired shift.
- `confidence` means confidence.
- `holm_p` means holm p.
- `r_fraction` means initial or current reservoir occupancy divided by the corresponding TRAIN count.
- `near_full_reservoir` means near full reservoir.
- `matched_retrain_ms` means matched retrain ms.
- `mean` means arithmetic mean of seed observations, or the named point estimate.
- `sd` means sample standard deviation across seed observations.
- `n` means number of observations supporting the estimate, or sample count in the dataset inventory.
- `ci_low` means lower confidence limit for the estimate.
- `ci_high` means upper confidence limit for the estimate.
- `ci_method` means interval procedure or reason an interval is unavailable.
- `source_file` means primary input file for the observation.
- `source_rule` means selection, join or aggregation applied to the inputs.
- `run` means source experiment version.

### F08_cost_model.csv

- `dataset` means dataset identifier.
- `strategy` means anchor construction policy.
- `multiple` means multiple.
- `rate` means nominal fraction deleted.
- `m` means anchors per view.
- `n` means number of observations supporting the estimate, or sample count in the dataset inventory.
- `b` means b.
- `predicted_path` means predicted path.
- `measured_seconds` means measured seconds.
- `predicted_seconds` means predicted seconds.
- `relative_error` means absolute latency prediction error divided by the measured selected-path latency.
- `measured_incremental` means measured incremental.
- `measured_rebuild` means measured rebuild.
- `predicted_incremental` means predicted incremental.
- `predicted_rebuild` means predicted rebuild.
- `context_source` means context source.
- `source_file` means primary input file for the observation.
- `source_rule` means selection, join or aggregation applied to the inputs.
- `run` means source experiment version.
- `mean` means arithmetic mean of seed observations, or the named point estimate.
- `sd` means sample standard deviation across seed observations.
- `ci_low` means lower confidence limit for the estimate.
- `ci_high` means upper confidence limit for the estimate.
- `ci_method` means interval procedure or reason an interval is unavailable.

### F09_reservoir_scaling.csv

- `dataset` means dataset identifier.
- `prep` means frozen PUBLIC-PREP or data-independent DI-PREP.
- `n_train` means number of TRAIN records before deletion.
- `n_anchors` means anchors per view.
- `metric` means quantity described by the estimate fields.
- `mean` means arithmetic mean of seed observations, or the named point estimate.
- `sd` means sample standard deviation across seed observations.
- `n` means number of observations supporting the estimate, or sample count in the dataset inventory.
- `ci_low` means lower confidence limit for the estimate.
- `ci_high` means upper confidence limit for the estimate.
- `ci_method` means interval procedure or reason an interval is unavailable.
- `r` means reservoir records.
- `hit_fraction` means fraction of requests that touched an anchor or reservoir member under the method’s hit rule.
- `n_requests` means n requests.
- `miss_seconds` means miss seconds.
- `hit_seconds` means hit seconds.
- `r_fraction` means initial or current reservoir occupancy divided by the corresponding TRAIN count.
- `predicted_update_ms` means predicted update ms.
- `mean_update_ms` means mean update ms.
- `source_file` means primary input file for the observation.
- `source_rule` means selection, join or aggregation applied to the inputs.
- `run` means source experiment version.

### F10_baselines.csv

- `dataset` means dataset identifier.
- `method` means fit, update or comparison method.
- `prep` means frozen PUBLIC-PREP or data-independent DI-PREP.
- `adapter` means Ginart priority sampler implementation.
- `request_type` means single request or batch-size label.
- `metric` means quantity described by the estimate fields.
- `mean` means arithmetic mean of seed observations, or the named point estimate.
- `sd` means sample standard deviation across seed observations.
- `n` means number of observations supporting the estimate, or sample count in the dataset inventory.
- `ci_low` means lower confidence limit for the estimate.
- `ci_high` means upper confidence limit for the estimate.
- `ci_method` means interval procedure or reason an interval is unavailable.
- `source_file` means primary input file for the observation.
- `source_rule` means selection, join or aggregation applied to the inputs.
- `run` means source experiment version.
- `guarantee` means guarantee.

### F11_memory.csv

- `dataset` means dataset identifier.
- `method` means fit, update or comparison method.
- `implementation` means code version under measurement.
- `metric` means quantity described by the estimate fields.
- `mean` means arithmetic mean of seed observations, or the named point estimate.
- `sd` means sample standard deviation across seed observations.
- `n` means number of observations supporting the estimate, or sample count in the dataset inventory.
- `ci_low` means lower confidence limit for the estimate.
- `ci_high` means upper confidence limit for the estimate.
- `ci_method` means interval procedure or reason an interval is unavailable.
- `source_file` means primary input file for the observation.
- `source_rule` means selection, join or aggregation applied to the inputs.
- `run` means source experiment version.

### F12_batch_size.csv

- `dataset` means dataset identifier.
- `method` means fit, update or comparison method.
- `prep` means frozen PUBLIC-PREP or data-independent DI-PREP.
- `size_kind` means size kind.
- `size_requested` means size requested.
- `n_deleted` means n deleted.
- `n_train` means number of TRAIN records before deletion.
- `metric` means quantity described by the estimate fields.
- `mean` means arithmetic mean of seed observations, or the named point estimate.
- `sd` means sample standard deviation across seed observations.
- `n` means number of observations supporting the estimate, or sample count in the dataset inventory.
- `ci_low` means lower confidence limit for the estimate.
- `ci_high` means upper confidence limit for the estimate.
- `ci_method` means interval procedure or reason an interval is unavailable.
- `source_file` means primary input file for the observation.
- `source_rule` means selection, join or aggregation applied to the inputs.
- `run` means source experiment version.

### F13_utility_decomposition.csv

- `dataset` means dataset identifier.
- `comparison` means comparison.
- `metric` means quantity described by the estimate fields.
- `n` means number of observations supporting the estimate, or sample count in the dataset inventory.
- `candidate_mean` means candidate mean.
- `candidate_sd` means candidate sd.
- `reference_mean` means reference mean.
- `reference_sd` means reference sd.
- `mean_difference` means mean difference.
- `sd_difference` means sd difference.
- `statistic` means statistic.
- `pvalue` means pvalue.
- `n_nonzero` means n nonzero.
- `hl_difference` means Hodges–Lehmann paired shift in candidate-minus-reference order.
- `hl_ci_low` means lower exact signed-rank confidence limit for the paired shift.
- `hl_ci_high` means upper exact signed-rank confidence limit for the paired shift.
- `confidence` means confidence.
- `holm_p` means holm p.
- `holm_significant_loss` means holm significant loss.
- `mean` means arithmetic mean of seed observations, or the named point estimate.
- `sd` means sample standard deviation across seed observations.
- `ci_low` means lower confidence limit for the estimate.
- `ci_high` means upper confidence limit for the estimate.
- `ci_method` means interval procedure or reason an interval is unavailable.
- `source_file` means primary input file for the observation.
- `source_rule` means selection, join or aggregation applied to the inputs.
- `run` means source experiment version.

### F14_amortized.csv

- `dataset` means dataset identifier.
- `method` means fit, update or comparison method.
- `implementation` means code version under measurement.
- `reference` means reference.
- `position` means one-based deletion number in a stream, with checkpoint zero for its initial fit.
- `metric` means quantity described by the estimate fields.
- `mean` means arithmetic mean of seed observations, or the named point estimate.
- `sd` means sample standard deviation across seed observations.
- `n` means number of observations supporting the estimate, or sample count in the dataset inventory.
- `ci_low` means lower confidence limit for the estimate.
- `ci_high` means upper confidence limit for the estimate.
- `ci_method` means interval procedure or reason an interval is unavailable.
- `seeds_reaching_break_even` means seeds reaching break even.
- `median_break_even_request` means median break even request.
- `source_file` means primary input file for the observation.
- `source_rule` means selection, join or aggregation applied to the inputs.
- `run` means source experiment version.

### T01_datasets.csv

- `dataset` means dataset identifier.
- `n` means number of observations supporting the estimate, or sample count in the dataset inventory.
- `V` means number of views.
- `c` means class count.
- `n_public` means n public.
- `n_train` means number of TRAIN records before deletion.
- `n_never` means n never.
- `n_seeds` means n seeds.
- `view_dims` means raw per-view feature dimensions in original view order.
- `public_dims` means public dims.
- `sha256` means SHA-256 digest of the file bytes.
- `m` means anchors per view.
- `r` means reservoir records.
- `source_file` means primary input file for the observation.
- `source_rule` means selection, join or aggregation applied to the inputs.
- `run` means source experiment version.
- `view_dim_1` means view dim 1.
- `view_dim_2` means view dim 2.
- `view_dim_3` means view dim 3.
- `view_dim_4` means view dim 4.
- `view_dim_5` means view dim 5.
- `view_dim_6` means view dim 6.

### T02_utility_master.csv

- `dataset` means dataset identifier.
- `strategy` means anchor construction policy.
- `prep` means frozen PUBLIC-PREP or data-independent DI-PREP.
- `r_multiple` means r multiple.
- `n_anchors` means anchors per view.
- `metric` means quantity described by the estimate fields.
- `mean` means arithmetic mean of seed observations, or the named point estimate.
- `sd` means sample standard deviation across seed observations.
- `n` means number of observations supporting the estimate, or sample count in the dataset inventory.
- `ci_low` means lower confidence limit for the estimate.
- `ci_high` means upper confidence limit for the estimate.
- `ci_method` means interval procedure or reason an interval is unavailable.
- `source_file` means primary input file for the observation.
- `source_rule` means selection, join or aggregation applied to the inputs.
- `run` means source experiment version.
- `holm_p_vs_nonprivate_di` means holm p vs nonprivate di.
- `loss_vs_nonprivate_di` means loss vs nonprivate di.
- `holm_p_vs_nonprivate_public` means holm p vs nonprivate public.
- `loss_vs_nonprivate_public` means loss vs nonprivate public.

### T03_efficiency.csv

- `dataset` means dataset identifier.
- `prep` means frozen PUBLIC-PREP or data-independent DI-PREP.
- `method` means fit, update or comparison method.
- `request_type` means single request or batch-size label.
- `metric` means quantity described by the estimate fields.
- `mean` means arithmetic mean of seed observations, or the named point estimate.
- `sd` means sample standard deviation across seed observations.
- `n` means number of observations supporting the estimate, or sample count in the dataset inventory.
- `ci_low` means lower confidence limit for the estimate.
- `ci_high` means upper confidence limit for the estimate.
- `ci_method` means interval procedure or reason an interval is unavailable.
- `pooled_request_p99` means 99th percentile across recorded request values pooled across seeds.
- `implementation` means code version under measurement.
- `source_file` means primary input file for the observation.
- `source_rule` means selection, join or aggregation applied to the inputs.
- `run` means source experiment version.
- `mode` means mode.

### T04_privacy.csv

- `dataset` means dataset identifier.
- `study` means study.
- `pipeline` means pipeline.
- `strategy` means anchor construction policy.
- `prep` means frozen PUBLIC-PREP or data-independent DI-PREP.
- `multiple` means multiple.
- `setting` means setting.
- `rate` means nominal fraction deleted.
- `method` means fit, update or comparison method.
- `attack` means attack.
- `selected_components` means selected components.
- `n_seeds` means n seeds.
- `auc` means auc.
- `tpr_at_1fpr` means tpr at 1fpr.
- `excess_auc` means excess auc.
- `auc_ci_low` means auc ci low.
- `auc_ci_high` means auc ci high.
- `tpr_at_1fpr_ci_low` means tpr at 1fpr ci low.
- `tpr_at_1fpr_ci_high` means tpr at 1fpr ci high.
- `excess_auc_ci_low` means excess auc ci low.
- `excess_auc_ci_high` means excess auc ci high.
- `excess_tpr_at_1fpr_ci_low` means excess tpr at 1fpr ci low.
- `excess_tpr_at_1fpr_ci_high` means excess tpr at 1fpr ci high.
- `headline` means headline.
- `calibrated` means FRESH AUC is between 0.45 and 0.55 and its interval covers 0.5.
- `excess_tpr_at_1fpr` means excess tpr at 1fpr.
- `source_file` means primary input file for the observation.
- `source_rule` means selection, join or aggregation applied to the inputs.
- `run` means source experiment version.
- `r_multiple` means r multiple.
- `fresh_auc` means fresh auc.
- `fresh_tpr_at_1fpr` means fresh tpr at 1fpr.

### T05_lsc.csv

- `dataset` means dataset identifier.
- `strategy` means anchor construction policy.
- `prep` means frozen PUBLIC-PREP or data-independent DI-PREP.
- `acc_mean` means acc mean.
- `acc_std` means acc std.
- `nmi_mean` means nmi mean.
- `nmi_std` means nmi std.
- `ari_mean` means ari mean.
- `ari_std` means ari std.
- `alpha_values` means alpha values.
- `section` means section.
- `source_file` means primary input file for the observation.
- `source_rule` means selection, join or aggregation applied to the inputs.
- `run` means source experiment version.
- `rate` means nominal fraction deleted.
- `method` means fit, update or comparison method.
- `update_ms_mean` means update ms mean.
- `update_ms_std` means update ms std.
- `label_ms_mean` means label ms mean.
- `label_ms_std` means label ms std.
- `fidelity_mean` means fidelity mean.
- `fidelity_std` means fidelity std.
- `noise_floor_ari_mean` means noise floor ari mean.
- `noise_floor_ari_std` means noise floor ari std.
- `fidelity_vs_noise_mean` means fidelity vs noise mean.
- `fidelity_vs_noise_std` means fidelity vs noise std.
- `n_seeds` means n seeds.
- `fidelity_reference` means fidelity reference.
- `lira_auc` means lira auc.
- `auc_ci_low` means auc ci low.
- `auc_ci_high` means auc ci high.
- `excess_auc_vs_fresh` means excess auc vs fresh.
- `excess_auc_ci_low` means excess auc ci low.
- `excess_auc_ci_high` means excess auc ci high.
- `tpr_at_1fpr` means tpr at 1fpr.
- `tpr_at_1fpr_ci_low` means tpr at 1fpr ci low.
- `tpr_at_1fpr_ci_high` means tpr at 1fpr ci high.
- `seed` means public split seed index.
- `n_anchors` means anchors per view.
- `alpha` means alpha.
- `label_free_alpha` means label free alpha.
- `label_tuned` means label tuned.
- `acc` means acc.
- `nmi` means nmi.
- `ari` means ari.
- `model` means model.
- `pipeline` means pipeline.
- `anchor_type` means anchor type.
- `multiple` means multiple.
- `rho` means rho.
- `g_scale` means g scale.
- `epsilon` means epsilon.
- `T` means T.
- `dim` means dim.
- `public_fraction` means public fraction.
- `shift` means shift.
- `study` means study.
- `status` means status.
- `m_cap_reason` means m cap reason.
- `chosen_m` means chosen m.
- `n_train` means number of TRAIN records before deletion.
- `n_never` means n never.
- `n_shadows` means n shadows.
- `selected_attack` means selected attack.
- `loso_auc_anchor` means loso auc anchor.
- `loso_auc_full` means loso auc full.
- `anchor_seconds` means anchor seconds.
- `alignment_seconds` means alignment seconds.
- `row_seconds` means row seconds.
- `fusion_seconds` means fusion seconds.
- `eigen_seconds` means eigen seconds.
- `spectral_kmeans_seconds` means spectral kmeans seconds.
- `label_seconds` means label seconds.
- `fusion_iterations` means fusion iterations.
- `mia_auc` means mia auc.
- `mia_train_pairs` means mia train pairs.
- `mia_test_pairs` means mia test pairs.
- `tpr_at_5fpr` means tpr at 5fpr.
- `setting` means setting.
- `attack` means attack.
- `drop_view` means drop view.
- `n_deleted` means n deleted.
- `budget` means budget.
- `fidelity_ari` means fidelity ari.
- `fidelity_ari_matched` means fidelity ari matched.
- `fidelity` means fidelity.
- `noise_floor_ari` means noise floor ari.
- `fidelity_vs_noise` means fidelity vs noise.
- `n_iter` means n iter.
- `iterations` means iterations.
- `converged` means converged.
- `final_objective` means final objective.
- `occupied_clusters` means occupied clusters.
- `effective_clusters` means effective clusters.
- `max_membership` means max membership.
- `seconds` means seconds.
- `update_seconds` means fit or deletion update duration excluding label materialization.
- `update_label_seconds` means update label seconds.
- `speedup` means speedup.
- `speedup_vs_own_fresh` means speedup vs own fresh.
- `speedup_matched` means speedup matched.
- `n_rechecked` means n rechecked.
- `n_recheck_evaluations` means n recheck evaluations.
- `n_graph_rows` means n graph rows.
- `n_view_graph_rows` means n view graph rows.
- `trigger_rate` means trigger rate.
- `anchor_hit_fraction` means anchor hit fraction.
- `initial_anchor_hit_fraction` means initial anchor hit fraction.
- `rows_recomputed` means rows recomputed.
- `view_rows_recomputed` means view rows recomputed.
- `retained_row_reads` means retained row reads.
- `retained_feature_reads` means retained feature reads.
- `excess_tpr_at_1fpr` means excess tpr at 1fpr.
- `dispatcher_path` means dispatcher path.
- `headline` means headline.
- `fit_seed` means fit seed.
- `spectral_seed` means spectral seed.
- `membership_error` means membership error.
- `centre_shift` means centre shift.
- `membership_error_matched` means membership error matched.
- `centre_shift_matched` means centre shift matched.
- `speedup_vs_np_matched` means speedup vs np matched.
- `epsilon_deleted` means epsilon deleted.
- `reason` means reason.
- `np_matched_seconds` means np matched seconds.
- `np_reference_seconds` means np reference seconds.
- `np_reference_update_seconds` means np reference update seconds.
- `speedup_update_vs_np_matched` means speedup update vs np matched.
- `reference_matched_seconds` means reference matched seconds.
- `reference_matched_update_seconds` means reference matched update seconds.
- `calibrated` means FRESH AUC is between 0.45 and 0.55 and its interval covers 0.5.
- `calibration_status` means calibration status.

### T06_sota_context.csv

- `dataset` means dataset identifier.
- `seed` means public split seed index.
- `method` means fit, update or comparison method.
- `trial` means trial.
- `acc` means acc.
- `nmi` means nmi.
- `ari` means ari.
- `label_tuned` means label tuned.
- `alpha` means alpha.
- `n_anchors` means anchors per view.
- `lambda_value` means lambda value.
- `seconds` means seconds.
- `complete_grid` means complete grid.
- `source_file` means primary input file for the observation.
- `source_rule` means selection, join or aggregation applied to the inputs.
- `run` means source experiment version.

### T07_calibration.csv

- `dataset` means dataset identifier.
- `study` means study.
- `pipeline` means pipeline.
- `strategy` means anchor construction policy.
- `prep` means frozen PUBLIC-PREP or data-independent DI-PREP.
- `multiple` means multiple.
- `setting` means setting.
- `rate` means nominal fraction deleted.
- `fresh_auc` means fresh auc.
- `auc_ci_low` means auc ci low.
- `auc_ci_high` means auc ci high.
- `n_seeds` means n seeds.
- `headline` means headline.
- `passed` means passed.
- `resamples` means resamples.
- `bootstrap` means bootstrap.
- `source_file` means primary input file for the observation.
- `source_rule` means selection, join or aggregation applied to the inputs.
- `run` means source experiment version.
- `r_multiple` means r multiple.
- `method` means fit, update or comparison method.
- `auc` means auc.
- `tpr_at_1fpr` means tpr at 1fpr.
- `fresh_tpr_at_1fpr` means fresh tpr at 1fpr.
- `excess_auc` means excess auc.
- `selected_components` means selected components.
- `tpr_at_1fpr_ci_low` means tpr at 1fpr ci low.
- `tpr_at_1fpr_ci_high` means tpr at 1fpr ci high.
- `excess_auc_ci_low` means excess auc ci low.
- `excess_auc_ci_high` means excess auc ci high.
- `excess_tpr_at_1fpr_ci_low` means excess tpr at 1fpr ci low.
- `excess_tpr_at_1fpr_ci_high` means excess tpr at 1fpr ci high.
- `calibrated` means FRESH AUC is between 0.45 and 0.55 and its interval covers 0.5.

### T08_baselines.csv

- `dataset` means dataset identifier.
- `method` means fit, update or comparison method.
- `prep` means frozen PUBLIC-PREP or data-independent DI-PREP.
- `adapter` means Ginart priority sampler implementation.
- `request_type` means single request or batch-size label.
- `metric` means quantity described by the estimate fields.
- `mean` means arithmetic mean of seed observations, or the named point estimate.
- `sd` means sample standard deviation across seed observations.
- `n` means number of observations supporting the estimate, or sample count in the dataset inventory.
- `ci_low` means lower confidence limit for the estimate.
- `ci_high` means upper confidence limit for the estimate.
- `ci_method` means interval procedure or reason an interval is unavailable.
- `source_file` means primary input file for the observation.
- `source_rule` means selection, join or aggregation applied to the inputs.
- `run` means source experiment version.
- `guarantee` means guarantee.

### T09_cost_model.csv

- `dataset` means dataset identifier.
- `strategy` means anchor construction policy.
- `multiple` means multiple.
- `rate` means nominal fraction deleted.
- `m` means anchors per view.
- `n` means number of observations supporting the estimate, or sample count in the dataset inventory.
- `b` means b.
- `predicted_path` means predicted path.
- `measured_seconds` means measured seconds.
- `predicted_seconds` means predicted seconds.
- `relative_error` means absolute latency prediction error divided by the measured selected-path latency.
- `measured_incremental` means measured incremental.
- `measured_rebuild` means measured rebuild.
- `predicted_incremental` means predicted incremental.
- `predicted_rebuild` means predicted rebuild.
- `context_source` means context source.
- `source_file` means primary input file for the observation.
- `source_rule` means selection, join or aggregation applied to the inputs.
- `run` means source experiment version.

### T10_released_state_audit.csv

- `method` means fit, update or comparison method.
- `component` means component.
- `passed` means passed.
- `total` means total.
- `source_file` means primary input file for the observation.
- `source_rule` means selection, join or aggregation applied to the inputs.
- `run` means source experiment version.

### T11_large_scale.csv

- `dataset` means dataset identifier.
- `method` means fit, update or comparison method.
- `prep` means frozen PUBLIC-PREP or data-independent DI-PREP.
- `metric` means quantity described by the estimate fields.
- `mean` means arithmetic mean of seed observations, or the named point estimate.
- `sd` means sample standard deviation across seed observations.
- `n` means number of observations supporting the estimate, or sample count in the dataset inventory.
- `ci_low` means lower confidence limit for the estimate.
- `ci_high` means upper confidence limit for the estimate.
- `ci_method` means interval procedure or reason an interval is unavailable.
- `hl_difference` means Hodges–Lehmann paired shift in candidate-minus-reference order.
- `hl_ci_low` means lower exact signed-rank confidence limit for the paired shift.
- `hl_ci_high` means upper exact signed-rank confidence limit for the paired shift.
- `inference` means inference.
- `reference_method` means reference method.
- `reference_prep` means reference prep.
- `study` means study.
- `source_file` means primary input file for the observation.
- `source_rule` means selection, join or aggregation applied to the inputs.
- `run` means source experiment version.
- `request_type` means single request or batch-size label.
- `n_train` means number of TRAIN records before deletion.
- `n_anchors` means anchors per view.
- `component` means component.
- `passed` means passed.
- `total` means total.

### T12_history.csv

- `dataset` means dataset identifier.
- `method` means fit, update or comparison method.
- `implementation` means code version under measurement.
- `hit` means hit.
- `slope_ms_per_request` means slope ms per request.
- `ci_low` means lower confidence limit for the estimate.
- `ci_high` means upper confidence limit for the estimate.
- `ci_method` means interval procedure or reason an interval is unavailable.
- `n_seeds` means n seeds.
- `n` means number of observations supporting the estimate, or sample count in the dataset inventory.
- `source_file` means primary input file for the observation.
- `source_rule` means selection, join or aggregation applied to the inputs.
- `run` means source experiment version.

### package_coverage.csv

- `package` means package.
- `artifact` means artifact.
- `observed` means observed.
- `expected` means expected.
- `unit` means measurement unit.
- `complete` means complete.

### paper_numbers.csv

- `key` means deliverable, zero-based row and numeric column identifier.
- `value` means numeric value carried into the deliverable.
- `unit` means measurement unit.
- `source_file` means primary input file for the observation.
- `source_table_or_column` means source table or column.
- `row_selector` means zero-based output row and available grouping keys.
- `run` means source experiment version.

### known_value_checks.csv

- `metric` means quantity described by the estimate fields.
- `observed` means observed.
- `expected` means expected.
- `decimals` means decimals.
- `passed` means passed.

### recomputed_values.csv

- `file` means file.
- `row` means row.
- `column` means column.
- `observed` means observed.
- `recomputed` means recomputed.
- `passed` means passed.

### MANIFEST.csv

- `kind` means kind.
- `path` means path.
- `sha256` means SHA-256 digest of the file bytes.

## Closing verification

20,351 of 20,351 protected files matched the opening snapshot.
The closing check found 0 modified, 0 missing and 0 added files.
The complete before and after inventories and check details are in `../v8/`.
F took 24.485 seconds. Outcome error: AssertionError.
Total accounted experiment and packaging time was 86307.0 seconds.
