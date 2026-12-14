# Pilot v4

Run from the project directory using the active environment:

```
python experiments/run_pilot_v4.py
```

No installation is required. The runner checks installed dependencies, the
existing private v3 master seed and the preservation hashes before proceeding.
It uses four CPU workers with one BLAS/OpenMP thread each. It never deletes files.
Results, plots, local fitted-model caches and an execution manifest go to
`results/v4/`. Model caches contain private training information and are not
public artifacts. The private master seed stays in its existing ignored cache;
only its SHA-256 appears in the report.

Optional phases are `--phase scaling`, `--phase main`, `--phase remaining` and
`--phase report`. Completed cells resume from local caches. `remaining` runs
the DP variants, public-fraction/shift studies, LSC and streams, then reports.
`report` rebuilds tables, figures, decisions and exactness audits from completed
cells without rerunning the studies. Full pytest runs follow every study stage.

Place optional user-supplied Reuters and NUS-WIDE-OBJ `.mat` files in
`data/raw/yeqinglee/`. They are validated against the requested dimensions and
hashed, never downloaded. NUS-WIDE-OBJ is reported as NUS-WIDE-26K. Missing or
invalid data are explicitly skipped and cannot be substituted into the named
decision criteria. Re-executing the full runner discovers newly supplied files.

`results/v4/README.md` records the actual run, data hashes, health and calibration
failures, timing conventions, LOSO selection, DP scope and decisions. V1-v3 remain
available through their original entry points and results.
