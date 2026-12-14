# MV-Unlearn final data package v8.1

The Theorem-5 reservoir model uses 32 cells from the v7 timing summary. The 5% deletion latency supplies the refit term. PUBLIC single-deletion latency supplies the row term.
The original v6 dispatcher prediction errors are preserved in F08b and T09b. Dispatcher regret uses the two observed path latencies. Equal path times select incremental for the comparison.
E3b reports a mean paired difference and the difference between p99s on identical request pairs. It also reports p99 of the individual paired differences. Mandatory reservoir rebuilds are counted separately.
E3c compares recorded path estimates with the executed path on requests that logged both estimates. It reports the executed time for those requests.
The original failure was classified as a packaging/known-value failure. Its inputs and unchanged traceback are included.

## Deviations

- Omitted 60 optional large-scale Ginart comparisons as directed in v8.1.

## Evidence

Verification counts, actual coverage, numeric recomputations and source hashes are in the accompanying CSVs.
E4_scaling_requests.csv and E4_memory_profiles.csv contain the individual measurement rows.
Timings are in seconds or milliseconds as identified by their field names. Memory measures are in bytes.
The original v8 source and column documentation is preserved in the archived final README.
