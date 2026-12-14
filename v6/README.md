# Final paper run v6

Run `python experiments/run_pilot_v6.py` from the project directory. Stage phases
can be resumed with `--phase engineering|validation|main|remaining|scaling|privacy|streams|context|sensitivity|paper`.
No packages are installed by the runner. Only the official LMVSC clone uses the
network. All earlier sources, raw data, caches and outputs are protected by the
hash snapshot in `results/v6/preservation.json`.

MATLAB needs Optimization Toolbox for official LMVSC, Statistics and Machine
Learning Toolbox for RCAGL, and Parallel Computing Toolbox for four-worker
execution. The official clone is never edited; its commit and lack of an
upstream license grant are recorded in `lmvsc_provenance.json`.

Main comparisons use matched anchor capacities 5c and 20c, the v5 splits and
preprocessing, all NEVER controls in random settings, and a record bootstrap
stratified by seed. Scalar bootstrap draws are stored separately from private
fitting caches; neither attack scoring nor selection imports a private seed
cache. RANDOM anchors themselves disclose retained feature vectors if released.

Stage 0 includes production-sampler distribution tests, real-data compiled
subtraction comparisons and forced dispatcher equivalence on every dataset.
The cost model is calibrated only on Handwritten and MNIST-10k and then frozen.
The corrected LSC implementation uses simplex-constrained coding, stacked
view codes scaled by 1/sqrt(V), and left singular vectors before clustering.
It supersedes the v4/v5 ridge-coding variant without changing those files.

`remaining` completes scaling, privacy/capacity statistics, streams, context baselines, sensitivity, and the paper artifacts after main runs. The final LSC solver uses certified block solves with the vertex solver as a fallback; earlier LSC attempts remain archived.
