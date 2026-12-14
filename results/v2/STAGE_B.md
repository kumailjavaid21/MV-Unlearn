## Stage B: MATLAB check

Rerun command from the project root: `matlab -batch "run('matlab/run_rcagl_v2.m')"`.

Existing reference commit: `1a1fa1c866e901ee13f8906cb74fb7c8567fd3c5`. Reference files are not edited.

RCAGL used the identical saved preprocessed training matrices and split indices from jobs/*/preprocessed.mat. Its internal mapstd remains part of the unchanged reference algorithm. The demo grid (anchors c,2c,3c; lambda 1,100,1000,1e6) is preserved; best ACC is selected as in the demo. This is label-based tuning and is disclosed. Every trial is retained in rcagl_grid.csv.

The reference resets its RNG to 12 internally, limiting independent seed variation. R2024b graph compatibility is supplied by our wrapper, outside third_party.

| dataset | model | acc | nmi | ari | chosen_m | effective_clusters | max_membership | converged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BBCSport | MVAG | 0.5890 | 0.4762 | 0.3116 |  | 4.2000 | 0.8508 | True |
| BBCSport | MVFCM | 0.6915 | 0.6075 | 0.5022 | 1.05,1.1 | 4.6000 | 0.6922 | True |
| BBCSport | RCAGL | 0.7871 | 0.6809 | 0.5872 |  | 5.0000 | nan | True |
| Caltech101-7 | MVAG | 0.5942 | 0.5778 | 0.4737 |  | 7.0000 | 0.7647 | True |
| Caltech101-7 | MVFCM | 0.3462 | 0.3226 | 0.2161 | 1.5 | 7.0000 | 0.5540 | True |
| Caltech101-7 | RCAGL | 0.9120 | 0.7753 | 0.8772 |  | 7.0000 | nan | True |
| Handwritten | MVAG | 0.8396 | 0.8696 | 0.8060 |  | 10.0000 | 0.8048 | True |
| Handwritten | MVFCM | 0.6474 | 0.6629 | 0.5231 | 2 | 10.0000 | 0.7351 | True |
| Handwritten | RCAGL | 0.9019 | 0.8274 | 0.7964 |  | 10.0000 | nan | True |
| OutdoorScene | MVAG | 0.6251 | 0.5586 | 0.4514 |  | 8.0000 | 0.6325 | True |
| OutdoorScene | MVFCM | 0.4327 | 0.3714 | 0.2533 | 1.2 | 8.0000 | 0.5259 | True |
| OutdoorScene | RCAGL | 0.5580 | 0.4172 | 0.3365 |  | 8.0000 | nan | True |

Stage B check wall clock: 222.384 seconds.
