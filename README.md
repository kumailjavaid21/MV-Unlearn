# MV-Unlearn: Exact Machine Unlearning for Anchor-Graph Multi-View Clustering

**Paper:** Exact Machine Unlearning for Anchor-Graph Multi-View Clustering via Decoupled Anchors and Integer Graph Statistics

## Repository layout

- `data/` contains dataset loaders, pinned checksums, and acquisition information.
- `eval/` contains evaluation metrics and privacy-audit helpers.
- `experiments/` contains the versioned experiment launchers.
- `matlab/` contains the project's MATLAB integration code.
- `models/` contains the original clustering models.
- `paper_figures/` contains the figure generator and six generated PDFs.
- `results/` contains the published tables, audit records, and measurement logs.
- `tests/` contains the project tests.
- `tools/` contains the split export and verification utility.
- `unlearn/` contains the original model update implementations.
- `v2/` contains pilot v2 and shared preprocessing routines.
- `v3/` contains anchor methods, canonical graph statistics, and public seed derivations.
- `v4/` contains the public preprocessing and split functions.
- `v5/` contains data-independent preprocessing, row caching, and graph routines.
- `v6/` contains the reference models, dispatcher, and experiment protocol.
- `v6_1/` contains the utility and capacity extension.
- `v7/` contains the reservoir method, reference methods, and baseline adapters.
- `v8/` contains the E1–E4 experiments and v8.1 package generation.
- `v8_2/` contains the stream replays, equivalence checks, and cache compaction policy.
- `v9/` contains keyed record anchors (KEYED-RANDOM), keyed reservoirs with private preprocessing (SELF-PREP) and insertion, independent cold references, the SISA baseline, and the adaptive, mixed, history and numerical audits (packages A–F).
- `v9_1/` contains the one-thread k-means pin and its repeatability, audit and cost checks.

## Environment

Python 3.11, NumPy 1.26.4, SciPy 1.16.3, and scikit-learn 1.7.2. See [requirements.txt](requirements.txt) and the [recorded v8 environment](results/v8/environment.json).

## How to reproduce

Use `mvunlearn` as the checkout directory name so the launchers can import the package from its parent. The commands below record the code entry points and their inputs. A research run writes results, so use a separate working checkout when running the entry points. The historical private randomness, binary model caches, and third-party source are outside the public release. A fresh run uses locally generated randomness and produces its own artifacts. The published replay hashes describe the frozen runs.

| Stage | Entry points | Source and prerequisites |
|---|---|---|
| v6 training contexts | `python experiments/run_pilot_v6.py --phase main` | [`v6/run.py`](v6/run.py) dispatches `main`; [`v6/protocol.py`](v6/protocol.py) defines `prepare` and the context format. Supply the pinned raw datasets. |
| v7 references and reservoir | `python experiments/run_pilot_v7.py --phase all` | [v7 run record](results/v7/README.md) documents the command and reference contexts. Baseline stages use the pinned external Ginart checkout. |
| v8 E1 | `python -B -u v8/run.py E1 --all-available-deleted-probes` | [`v8/run.py`](v8/run.py) and [the E1 protocol](results/v8/README.md). This requires the v6/v6.1 and v7 frozen contexts. |
| v8 E2 and E3 | `python -B -u v8/run.py E2` and `python -B -u v8/run.py E3` | [`v8/run.py`](v8/run.py) and [`v8/continue_final.py`](v8/continue_final.py). These stages use results from the preceding audit stages. |
| v8 E4 | `python -B -u v8/run.py E4 data/raw/large/YouTubeFace_sel_fea.mat` | [`v8/run.py`](v8/run.py) takes the verified MAT path as its E4 argument. See [acquisition provenance](results/v8/E4/acquisition.json). |
| v8.1 packaging | `python -B -u v8/closeout_compute.py` and `python -B -u v8/closeout.py --wait` | [`closeout_compute.py`](v8/closeout_compute.py) resumes missing E4 cells and [`closeout.py`](v8/closeout.py) consumes its status. The original v8 final bundle is archived under `results/v8_1/final_v8_original/`. |
| v8.2 stream diagnosis | `python -B -u v8_2/measure.py reference <deadline_epoch>` and `python -B -u v8_2/continue_run.py <deadline_epoch>` | [`measure.py`](v8_2/measure.py) establishes reference hashes. [`continue_run.py`](v8_2/continue_run.py) invokes profiling, E3a equivalence, fixed stream timings, and summary generation. The deadline argument is a Unix timestamp. [`finalize.py`](v8_2/finalize.py) takes a start epoch and the optional `--wait` flag. |
| v9 (packages A–F) | `python -B -m mvunlearn.v9.sanity`, `python -B -m mvunlearn.v9.tests`, `python -B -m mvunlearn.v9.run_a --workers 4`, `python -B -m mvunlearn.v9.run_a --a56`, then `python -B -m mvunlearn.v9.run <stage> --workers 4` for `B`, `C`, `D`, `E`, `F1`, and `python -B -m mvunlearn.v9.f2_run` | Run from the parent of the `mvunlearn` checkout with that parent on `PYTHONPATH`. [`v9/run_a.py`](v9/run_a.py) runs A1–A4 and A5/A6; [`v9/run.py`](v9/run.py) runs B–F1; [`v9/f2_run.py`](v9/f2_run.py) runs F2. Summaries, regime guide, manifest and package: functions in [`v9/report.py`](v9/report.py). Stages C, D timing and F1 are timed and must run alone. Requires the frozen v6/v6.1 contexts and v7 references. See [results/v9/REPORT.md](results/v9/REPORT.md). |
| v9.1 (one-thread k-means) | `python -B -m mvunlearn.v9_1.repeat prepare`; per thread count `t`: `OMP_NUM_THREADS=t python -B -m mvunlearn.v9_1.repeat run t` and `OMP_NUM_THREADS=t python -B -m mvunlearn.v9_1.audit_threads t free` / `... t pinned`; `OMP_NUM_THREADS=8 python -B -m mvunlearn.v9_1.cost free` / `... pinned` | [`v9_1/pin.py`](v9_1/pin.py) runs every scikit-learn `KMeans.fit` inside `threadpool_limits(1, user_api='openmp')`. See [results/v9_1/REPORT.md](results/v9_1/REPORT.md). |
| Paper figures | `python paper_figures/make_paper_figures.py` | [`make_paper_figures.py`](paper_figures/make_paper_figures.py) reads the published tabulations and writes to [`paper_figures/output/`](paper_figures/output/). |

**Every k-means call must run on one OpenMP thread.** scikit-learn's multithreaded k-means is not repeatable run to run once its input exceeds one 256-row block (reservoir anchors, and spectral k-means with m = 620 or 1000), which breaks bitwise equality with retraining. Set `OMP_NUM_THREADS=1` (the v9 entry points default to this) or wrap the run in `v9_1.pin.pinned()`; see [results/v9_1/REPORT.md](results/v9_1/REPORT.md).

**Private keys are not published.** The private master seed, HMAC secrets, reservoir key banks and derived seeds are excluded from this repository. A fresh run draws its own keys, so it reproduces the guarantees and the statistics, not the exact published anchors or reservoirs.

## Paper-to-file map

| Paper item | Files |
|---|---|
| Table III | [T01_datasets.csv](results/final/T01_datasets.csv) |
| Table IV, exactness | [A1_coverage.csv](results/v9/A1_coverage.csv), [A2_adaptive.csv](results/v9/A2_adaptive.csv), [A3_mixed.csv](results/v9/A3_mixed.csv), [audit_summary.csv](results/v8/E1/audit_summary.csv), [exactness.csv](results/v8/E4/exactness.csv) |
| History, same-key test, uniformity (Section VI-B) | [A4_history.csv](results/v9/A4_history.csv), [A5_reference.csv](results/v9/A5_reference.csv), [A6_uniformity.json](results/v9/A6_uniformity.json) |
| Table V, Fig. 3 | [T04_privacy.csv](results/final/T04_privacy.csv), [F01_audit_teaser.csv](results/final/F01_audit_teaser.csv), [F02_capacity_law.csv](results/final/F02_capacity_law.csv), [E_privacy.csv](results/v9/E_privacy.csv) |
| Table VI, Tables S2, S3, S8 | [T02_utility_master.csv](results/final/T02_utility_master.csv), [utility_base_fits.csv](results/v6_1/utility_base_fits.csv), [reservoir_utility_seeds.csv](results/v7/reservoir_utility_seeds.csv), [B_utility_seeds.csv](results/v9/B_utility_seeds.csv), [B_utility_summary.csv](results/v9/B_utility_summary.csv), [B_contrasts.csv](results/v9/B_contrasts.csv) |
| Accuracy targets (Section VI-D) | [B_targets.json](results/v9/B_targets.json) |
| Table VII, Table S10 | [C_timing_summary.csv](results/v9/C_timing_summary.csv), [C_timing_requests.csv](results/v9/C_timing_requests.csv), [C_breakdown.csv](results/v9/C_breakdown.csv), [C_insertions.csv](results/v9/C_insertions.csv) |
| Table VIII, Table S9 | [D_sisa_timing.csv](results/v9/D_sisa_timing.csv), [D_sisa_utility.csv](results/v9/D_sisa_utility.csv), [D_sisa_audit.csv](results/v9/D_sisa_audit.csv) |
| Table IX, Fig. 4b | [T08_baselines.csv](results/final/T08_baselines.csv) |
| Fig. 4a | [F03_scaling.csv](results/final/F03_scaling.csv), [T11_large_scale.csv](results/final/T11_large_scale.csv), [C_scaling_requests.csv](results/v9/C_scaling_requests.csv) |
| Fig. 5 | [F07_reservoir_frontier.csv](results/final/F07_reservoir_frontier.csv), [F08_cost_model.csv](results/final/F08_cost_model.csv), [C_cost_model.csv](results/v9/C_cost_model.csv) |
| Numerical requirements (Section VI-I) | [F1_float_ablation.csv](results/v9/F1_float_ablation.csv), [F2_stacks.csv](results/v9/F2_stacks.csv), [F2_kmeans_determinism.json](results/v9/F2_kmeans_determinism.json), [results/v9_1/](results/v9_1/) |
| Fig. S1 | [F13_utility_decomposition.csv](results/final/F13_utility_decomposition.csv) |
| Fig. S2 | [F06_locality.csv](results/final/F06_locality.csv) |
| Fig. S3, streams | [E3c_slopes.csv](results/v8/E3/E3c_slopes.csv), [history_v8_2.csv](results/v8_2/history_v8_2.csv) |
| Table S4 | [F05_sensitivity.csv](results/final/F05_sensitivity.csv) |
| Table S5 | [T06_sota_context.csv](results/final/T06_sota_context.csv) |
| Table S6 | [T05_lsc.csv](results/final/T05_lsc.csv) |
| Table S7 | [T03_efficiency.csv](results/final/T03_efficiency.csv), [T11_large_scale.csv](results/final/T11_large_scale.csv) |

The historical manifests describe the frozen workspace. Some source paths they record refer to excluded local artifacts. Release copies of incidental workspace references were redacted while preserving the reported scientific values.

## Data

See [data/README.md](data/README.md) for the nine datasets, expected paths, and hashes. A complete split export requires saved TRAIN indices for all nine datasets. The E4 YouTubeFace artifacts give counts and verification hashes, so the split CSVs are omitted from this release.

## License

Code is provided under the [MIT License](LICENSE). Result files are provided under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
