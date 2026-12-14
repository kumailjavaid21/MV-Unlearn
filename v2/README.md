# Pilot v2

From the project root, run the complete experiment with the existing environment:

```powershell
python experiments/run_pilot_v2.py --workers 4
```

This runs training-only preprocessing and base health first, then five-seed
deletion comparisons, five-fit fresh-retraining noise floors, online LiRA,
the scaling check, and the conditional MATLAB check. Target models use only
the 80% training partition. The attacker may train 16 shadows on random halves
of all samples, as clarified in the request.

All output is in `results/v2/`. Work is cached per dataset/seed, and repeating
the same command resumes complete settings. V1 entry points and files stay
unchanged. `v1_preservation.json` records the original file hashes.

Independent phases are available with `--phase pilot`, `--phase scaling`,
`--phase stage-b`, or `--phase report`. A completed pilot is required before
running the later phases. Do not change shadow count within a saved run.

`pilot_results.csv` preserves v1 column names and adds matched-reference,
convergence, online-LiRA, and bounded-recheck diagnostics. `speedup` compares
with fresh retraining; `speedup_matched` compares with matched retraining.
The headline table uses only 5% and 10% random deletion. Adversarial controls
are selected with the same ambiguity rule as deleted records.

The result README documents graph loss, anchor alignment, local-optimum limits,
fuzzifier health failures, timing scope, and all skipped optional work.
