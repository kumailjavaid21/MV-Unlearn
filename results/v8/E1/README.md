# E1 released-state audit

E1 status is **pass**. The audit contains 420 cases and 29,680 component comparisons. Of these, 29,680 component comparisons matched bitwise. Both `audit_cases.csv` and the per-case `audit_summary.csv` record each case's actual deleted-probe count. `audit_component_summary.csv` groups results by method, component and deleted-probe count for the final tables.

The 315 short cases include each actual deleted record exactly once, sorted by ascending global record ID. There is no duplication, padding, resampling or substitution. The 200 retained and 200 NEVER probes use the same fixed priority orders as before. E1 is an exact bitwise equality check. Probe count changes the coverage of that check. It has no effect on statistical validity because E1 makes no statistical inference.

The private priority keys are `float64` with 64 storage bits and 53 bits of uniform resolution. Ordering uses decreasing key and then increasing global record ID. Selected reservoir members are sorted by ascending record ID before cold fitting. The scan of 10,732,674 archived and reconstructed v7 priority draws found **0 exact tie pairs**. E1 reused those keys and made no new key draws.

The v7 solver uses `scipy.linalg.eigh` with the LAPACK `DSYEVR` subset driver. The call does not supply a deterministic start vector. The actual eigensolver outputs were captured without changing the computation. Raw eigenvectors matched bitwise in 420 of 420 cases. No canonical form was applied.
