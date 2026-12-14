# Final paper run v6

See [experimental methods](paper/methods.md), [decision CSV](decision.csv), paper CSV/booktabs tables, and standalone PDF/PNG figures in [paper/](paper/).

Final completeness checks and hashes are recorded in [output verification](output_verification.json), [source hashes](source_sha256.json), and [artifact hashes](artifact_sha256.json).

Pre-registered calibration change: random deletions use **all NEVER controls**; adversarial deletions retain the v5 matched controls. A cell passes only when its own-FRESH selected-attack AUC mean is in [0.45, 0.55] and its 95% record-bootstrap CI contains 0.5 (2,000 resamples, stratified by seed). Random 1% cells are diagnostic; headline results use random 5% and 10%.

- **F1: PASS** — 122/128 (95.312%)
- **F2: PASS** — 990/990 audits; minimum distribution p=0.0456042
- **F3: FAIL** — NUS-WIDE-OBJ PUBLIC single 85.48x; NUS-WIDE-OBJ RANDOM single 81.93x; Reuters PUBLIC single 214.39x; Reuters RANDOM single 185.84x; NUS-WIDE-OBJ PUBLIC batch /own=0.048, matched=74.99x; NUS-WIDE-OBJ RANDOM batch /own=0.688, matched=5.42x; Reuters PUBLIC batch /own=0.037, matched=149.45x; Reuters RANDOM batch /own=0.864, matched=6.43x; MNIST-10k PUBLIC batch /own=0.070, matched=40.63x; MNIST-10k RANDOM batch /own=0.775, matched=3.60x; ALOI PUBLIC batch /own=0.170, matched=15.01x; ALOI RANDOM batch /own=0.673, matched=3.56x
- **F4: PASS** — Macro ACC loss 0.020494; significant losses >.05 on 1/8
- **F5: PASS** — 4/5 datasets match every alpha mean within .02; 210 LSC audits; outside tolerance: Handwritten alpha=0.001 gap=-0.021417
- **F6: PASS** — NONPRIVATE NO excess: 5c=0.194276, 20c=0.337408; PUBLIC 5c excess=0.000000, TPR ratio=1.0000; RANDOM 5c excess=0.001022, TPR ratio=1.1086; PUBLIC 20c excess=0.000000, TPR ratio=1.0000; RANDOM 20c excess=0.000714, TPR ratio=1.1323

Budget reductions: ['Stream length 500 to 200', 'Sensitivity restricted to Handwritten and MNIST-10k', 'RCAGL skipped on large datasets']. Earlier-version files remain preserved. The v4/v5 LSC results are superseded by the corrected v6 implementation; agreement with official LMVSC is reported under F5. Figure F6 uses the user-approved v3 per-view locality measurements and their corresponding per-view prediction.

The approximately 16-hour runtime target was exceeded; all three prescribed budget reductions were applied. Context status and any timeouts or budget skips are recorded in context_status.csv; skipped RCAGL baselines are not assigned utility scores.

The private master is never reported; its SHA-256 is `b5907c947b4cab65fdea0f4b7c8946dc61d13e0aef6e7395ec2d09bea97b8fcb`.

Recorded execution: 22.85 hours; 104 tests passed; 6652 protected files match their original hashes. The overnight interruption duration was recovered from log creation/last-write timestamps; its exact process termination time is unavailable. Recorded total is a lower bound if execution continued beyond the last checkpoint. Per-method perf_counter timings are unaffected.
