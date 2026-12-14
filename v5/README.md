# Pilot v5

Run from the project directory:

```
python experiments/run_pilot_v5.py
```

The active environment is used without installation or network access. Four CPU
workers run with one BLAS/OpenMP thread each. Optional phases are `core`,
`scaling`, `main`, `remaining`, and `report`, supplied with `--phase`.
`remaining` completes NUS LSC, the read-only capacity analysis, streams, and the
report after the main experiments. Completed per-cell files resume from cache.

All v5 outputs live in `results/v5/`. The preservation snapshot covers v1-v4
sources, datasets, results and caches. It is checked after each stage. Existing
files are never deleted. The existing ignored v3 private master seed supplies
all RANDOM sample selections and replacements; no new master seed is generated.
Only its hash is public. Fitted-model caches contain private data and are ignored
by the v5 output `.gitignore`; they must not be released.

NUS-WIDE-OBJ explicitly accepts the supplied 30,000-row file, correcting the v4
sample-count specification. Data hashes and all actual settings are recorded in
the generated results README. PUBLIC alignment is frozen from PUBLIC data;
RANDOM anchors share sample identities across views. UPDATE and LABEL have
separate interfaces and timers. A released prediction model excludes private
row caches and anchor indices, while its sample anchor vectors still disclose
retained-record features as described in the brief.
