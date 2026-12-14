# Pilot v3

Run from the project root in the existing Python environment:

```powershell
python experiments/run_pilot_v3.py
```

The runner uses four independent CPU workers and the prescribed stage order.
After the original four datasets it prints a forecast and drops stages from
the end only if the forecast would exceed eight hours. All outputs and caches
are under `results/v3/`; v1/v2 source and result hashes are preserved.

The run uses public-only preprocessing and clipping, a fixed spectral seed per
comparison, new data-touching randomness for fresh fits, both requested online
LiRA attacks, and five-fit all-active-seed noise floors. Calibration failures
remain visible and are excluded from headline means. DP accounting is for the
specified mechanism and final residual deleted-data trace; see the result
README for its scope and numerical-sampler limitation.

One secret master seed is generated using `os.urandom` and stored only in the
ignored `results/v3/private/` cache. The README reports its SHA-256 hash only.
Model training derives domain-separated private streams. Attack/scoring code
uses released parameters and never reads the private cache. Every other seed
is public and reproducible.

Per-dataset/seed caches resume completed work. The initial floating-point graph
attempt was retained under `results/v3/attempts/floating_cross_v1/`; corrected
integer row-product statistics and a deterministic fusion polish are used in
the final results. `--phase four` runs only the first four datasets and prints
the forecast; `--phase report` regenerates tables/plots from completed data.

No packages are installed and no files are deleted. Only the pinned dataset
repository is used for network access; the MATLAB reference is not used in v3.
