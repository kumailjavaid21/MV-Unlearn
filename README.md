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
| Paper figures | `python paper_figures/make_paper_figures.py` | [`make_paper_figures.py`](paper_figures/make_paper_figures.py) reads the published tabulations and writes to [`paper_figures/output/`](paper_figures/output/). |

## Paper-to-file map

| Paper item | Data |
|---|---|
| Table III, datasets | [T01_datasets.csv](results/final/T01_datasets.csv) |
| Table IV, privacy audit | [T04_privacy.csv](results/final/T04_privacy.csv) |
| Table V and Tables S2–S3, utility | [T02_utility_master.csv](results/final/T02_utility_master.csv) |
| Table VI, efficiency | [T03_efficiency.csv](results/final/T03_efficiency.csv), [T11_large_scale.csv](results/final/T11_large_scale.csv) |
| Table VII, baselines | [T08_baselines.csv](results/final/T08_baselines.csv) |
| Fig. 3 | [F01_audit_teaser.csv](results/final/F01_audit_teaser.csv), [F02_capacity_law.csv](results/final/F02_capacity_law.csv) |
| Fig. 4 | [F03_scaling.csv](results/final/F03_scaling.csv), [T11_large_scale.csv](results/final/T11_large_scale.csv), [T08_baselines.csv](results/final/T08_baselines.csv) |
| Fig. 5 | [F07_reservoir_frontier.csv](results/final/F07_reservoir_frontier.csv), [F08_cost_model.csv](results/final/F08_cost_model.csv) |
| Fig. S1 | [F13_utility_decomposition.csv](results/final/F13_utility_decomposition.csv) |
| Fig. S2 | [F06_locality.csv](results/final/F06_locality.csv) |
| Fig. S3 | [v8 stream slopes](results/v8/E3/E3c_slopes.csv), [v8.2 stream history](results/v8_2/history_v8_2.csv) |
| Table S4, sensitivity | [F05_sensitivity.csv](results/final/F05_sensitivity.csv) |
| Table S5, learned-anchor context | [T06_sota_context.csv](results/final/T06_sota_context.csv) |
| Table S6, batches | [T03_efficiency.csv](results/final/T03_efficiency.csv), [T11_large_scale.csv](results/final/T11_large_scale.csv) |
| Table S7, LMVSC rows | [T05_lsc.csv](results/final/T05_lsc.csv) |
| Dispatcher | [T09b_dispatcher.csv](results/final/T09b_dispatcher.csv), [dispatcher_summary.csv](results/final/dispatcher_summary.csv) |
| Memory | [F11_memory.csv](results/final/F11_memory.csv), [E4_memory_profiles.csv](results/final/E4_memory_profiles.csv) |
| Exactness | [v8 E1 case summary](results/v8/E1/audit_summary.csv), [v8 E1 component summary](results/v8/E1/audit_component_summary.csv), [v8 E4 exactness cases](results/v8/E4/exactness.csv), [original aggregate E1/E4 audit archived during v8.1](results/v8_1/final_v8_original/T10_released_state_audit.csv), [v8.1 verification summary](results/final/verification_summary.csv), [v8.2 replay hashes](results/v8_2/replay_reference_hashes.csv) |
| Method implementation | [v8.2 method extraction](results/v8_2/method_extraction.md), [v8.2 verification and diagnosis](results/v8_2/diagnosis.md) |

The historical manifests describe the frozen workspace. Some source paths they record refer to excluded local artifacts. Release copies of incidental workspace references were redacted while preserving the reported scientific values.

## Data

See [data/README.md](data/README.md) for the nine datasets, expected paths, and hashes. A complete split export requires saved TRAIN indices for all nine datasets. The E4 YouTubeFace artifacts give counts and verification hashes, so the split CSVs are omitted from this release.

## License

Code is provided under the [MIT License](LICENSE). Result files are provided under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
