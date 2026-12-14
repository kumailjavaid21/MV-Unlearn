## Stage B: RCAGL

Reference: https://github.com/Tracesource/RCAGL; commit `1a1fa1c866e901ee13f8906cb74fb7c8567fd3c5`. Reference code was not edited.

Command: `matlab -batch "run('matlab/run_rcagl.m')"`.

MATLAB process exit code: 1; Stage B wall clock: 9.089 seconds.

Stage B could not run: Statistics and Machine Learning Toolbox is unavailable: the reference kmeans call requires it. Nothing was installed. No RCAGL scores are claimed.

The earlier wrapper attempt also found Parallel Computing Toolbox unavailable; wrapper detection was corrected and that log is retained in rcagl_attempt1_parallel_toolbox.log. RCAGL itself was never edited.

The wrapper follows the demo grid anchors=[c,2c,3c], lambda=[1,100,1000,1e6], selects the best ACC as in the demo, and saves every trial. It uses the five saved Stage A splits. The reference internally resets the RNG to 12, so the five requested wrapper seeds are not five independent internal KMeans seeds.

| Dataset | Method | ACC | NMI | ARI |
| --- | --- | --- | --- | --- |
| Handwritten | RCAGL | Unavailable | Unavailable | Unavailable |
| Handwritten | Python MVAG | 0.6310 ± 0.0823 | 0.5334 ± 0.0362 | 0.4490 ± 0.0540 |
| BBCSport | RCAGL | Unavailable | Unavailable | Unavailable |
| BBCSport | Python MVAG | 0.4814 ± 0.0598 | 0.2312 ± 0.0446 | 0.1965 ± 0.0769 |
| Caltech101-7 | RCAGL | Unavailable | Unavailable | Unavailable |
| Caltech101-7 | Python MVAG | 0.4198 ± 0.0471 | 0.2638 ± 0.0523 | 0.1998 ± 0.0642 |
| OutdoorScene | RCAGL | Unavailable | Unavailable | Unavailable |
| OutdoorScene | Python MVAG | 0.5513 ± 0.0416 | 0.3776 ± 0.0324 | 0.3005 ± 0.0380 |

rcagl_baseline.csv contains the header only; there are no completed RCAGL measurements. Rerun the exact MATLAB command after the required toolbox becomes available. Stage A results remain complete.

Stage B final invocation wall clock (clone already present): 9.099 seconds.
