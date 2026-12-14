# v8.2 stream-drift diagnosis

## Verification

| Check | Passed | Total |
|---|---|---|
| Frozen short component hashes at 50/100/200 | 1764 | 1764 |
| Independent replay component hashes | 35360 | 35360 |
| Frozen metadata matches across the replay, profile and fixed runs | 76000 | 76000 |
| Profiled checkpoint component hashes | 23520 | 23520 |
| Fixed checkpoint component hashes | 17760 | 17760 |
| E3a cells | 24 | 24 |
| E3a bitwise components | 11872 | 11872 |
| Protected files | 28456 | 28456 |

## A — PUBLIC

| Field | Result |
|---|---|
| Classification | Environment supported, specific factor unresolved |
| Evidence | Shared numerical slowdown on Reuters. Matched fixed-array timing direction on NUS-WIDE-OBJ. |
| PUBLIC implementation changes | 0 |
| Separate spectral polish pass | 0 |
| Native eigensolver iteration count | unavailable in the SciPy LAPACK wrapper |
| Eigensolver start vector | no explicit start vector |
| Eigensolver driver | evr |

| Frozen PUBLIC v8 comparison | Value |
|---|---|
| NUS-WIDE-OBJ / Reuters absolute quartile drift ratio | 21.86 |
| Squared anchor-count ratio | 26.69 |

| Dataset | Version | Window | n | UPDATE ms | CPU ms | Fork ms | Fusion ms | Eigen ms | Lloyd iterations | GC collections | GC ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| NUS-WIDE-OBJ | v7 | miss_positions_1801_to_2000 | 200 | 119.169 | 118.750 | 5.263 | 59.231 | 13.775 | 34.705 | 1 | 0.00047 |
| NUS-WIDE-OBJ | v7 | miss_positions_1_to_200 | 200 | 113.088 | 112.422 | 5.063 | 56.483 | 13.170 | 32.160 | 4 | 0.00068 |
| NUS-WIDE-OBJ | v8 | miss_positions_1801_to_2000 | 200 | 109.195 | 108.828 | 4.858 | 54.054 | 12.975 | 34.705 | 1 | 0.00013 |
| NUS-WIDE-OBJ | v8 | miss_positions_1_to_200 | 200 | 110.668 | 110.625 | 4.909 | 54.984 | 13.044 | 32.160 | 5 | 0.00096 |
| Reuters | v7 | miss_positions_1801_to_2000 | 200 | 5.198 | 5.078 | 0.085 | 1.432 | 0.394 | 8.120 | 1 | 0.00029 |
| Reuters | v7 | miss_positions_1_to_200 | 200 | 5.657 | 5.781 | 0.086 | 1.506 | 0.412 | 10.380 | 4 | 0.00049 |
| Reuters | v8 | miss_positions_1801_to_2000 | 200 | 8.019 | 7.812 | 0.113 | 2.078 | 0.519 | 8.120 | 1 | 0.00011 |
| Reuters | v8 | miss_positions_1_to_200 | 200 | 5.693 | 5.859 | 0.086 | 1.505 | 0.413 | 10.380 | 5 | 0.00049 |

| Dataset | Paired PUBLIC requests | Fusion iterations equal | Eigen calls equal | Lloyd starts equal |
|---|---|---|---|---|
| NUS-WIDE-OBJ | 2000 | 2000 | 2000 | 2000 |
| Reuters | 2000 | 2000 | 2000 | 2000 |

| Dataset | Version | Window | n | Fixed array probe median ms | Fixed integer probe median ms |
|---|---|---|---|---|---|
| NUS-WIDE-OBJ | v7 | miss_positions_1_to_200 | 10 | 0.5960 | 0.3618 |
| NUS-WIDE-OBJ | v7 | miss_positions_1801_to_2000 | 10 | 0.6418 | 0.3526 |
| NUS-WIDE-OBJ | v8 | miss_positions_1_to_200 | 10 | 0.5297 | 0.3560 |
| NUS-WIDE-OBJ | v8 | miss_positions_1801_to_2000 | 10 | 0.5114 | 0.3567 |

## B — RANDOM

| Field | Result |
|---|---|
| Classification | implementation bookkeeping |
| Fix | ski-rental compaction |
| Prior cache versions | preserved |
| Updates to anchors, statistics and dispatcher decisions | unchanged |
| Compaction cost model | row×view count × (intercept + coefficient × patch depth) |

| Dataset | Version | Hits | Intercept ms | ms per level | R² depth | R² position |
|---|---|---|---|---|---|---|
| NUS-WIDE-OBJ | v7 | 224 | 284.797 | 4.697 | 0.750 | 0.674 |
| NUS-WIDE-OBJ | v8 | 224 | 261.514 | 5.028 | 0.911 | 0.129 |
| Reuters | v7 | 86 | 94.575 | 3.186 | 0.781 | 0.703 |
| Reuters | v8 | 86 | 92.520 | 3.230 | 0.784 | 0.706 |

| Dataset | Version | Window | n | Patch depth | Gather ms | Affected rows | Sampler draws |
|---|---|---|---|---|---|---|---|
| NUS-WIDE-OBJ | v7 | first_10_hits | 10 | 4.500 | 222.070 | 1397.600 | 1.300 |
| NUS-WIDE-OBJ | v7 | last_10_hits | 10 | 78.500 | 1301.841 | 1424.200 | 1.400 |
| NUS-WIDE-OBJ | v8 | first_10_hits | 10 | 4.500 | 179.480 | 1397.600 | 1.300 |
| NUS-WIDE-OBJ | v8 | last_10_hits | 10 | 14.500 | 437.549 | 1424.200 | 1.400 |
| Reuters | v7 | first_10_hits | 10 | 4.500 | 260.736 | 4057.800 | 1.100 |
| Reuters | v7 | last_10_hits | 10 | 24.500 | 539.380 | 3533.000 | 1.100 |
| Reuters | v8 | first_10_hits | 10 | 4.500 | 174.337 | 4057.800 | 1.100 |
| Reuters | v8 | last_10_hits | 10 | 24.500 | 336.510 | 3533.000 | 1.100 |

| Dataset | Version | Hits | Affected rows vs position ρ | p | Gather ms per depth | R² |
|---|---|---|---|---|---|---|
| NUS-WIDE-OBJ | v7 | 84 | -0.168 | 0.126 | 3.278 | 0.919 |
| NUS-WIDE-OBJ | v8 | 84 | -0.168 | 0.126 | 4.351 | 0.871 |
| Reuters | v7 | 30 | -0.420 | 0.021 | 2.871 | 0.391 |
| Reuters | v8 | 30 | -0.420 | 0.021 | 1.962 | 0.437 |

| Dataset | Compaction baseline ms | Compaction ms per depth | R² | Benchmarks |
|---|---|---|---|---|
| NUS-WIDE-OBJ | 41.856 | 4.441 | 0.930 | 18 |
| Reuters | 25.942 | 2.401 | 0.939 | 18 |

## T12-style slopes and drift

| Dataset | Method | Version | Hit | Slope ms/request | CI low | CI high | First ms | Last ms | Drift % | Median pre-update depth | P95 pre-update depth | Compactions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NUS-WIDE-OBJ | PUBLIC | v7 | False | -0.00069 | -0.00309 | 0.00173 | 110.644 | 110.185 | -0.41 | — | — | 0 |
| NUS-WIDE-OBJ | PUBLIC | v8 | False | 0.00762 | 0.00055 | 0.01623 | 108.449 | 120.346 | 10.97 | — | — | 0 |
| NUS-WIDE-OBJ | RANDOM | v7 | False | 0.00129 | -0.00137 | 0.00403 | 107.030 | 111.007 | 3.72 | — | — | 0 |
| NUS-WIDE-OBJ | RANDOM | v7 | True | 0.17759 | 0.14663 | 0.20641 | 310.062 | 581.954 | 87.69 | — | — | 0 |
| NUS-WIDE-OBJ | RANDOM | v8 | False | 0.00022 | -0.00048 | 0.00086 | 106.853 | 106.955 | 0.10 | — | — | 2 |
| NUS-WIDE-OBJ | RANDOM | v8 | True | 0.06182 | 0.02240 | 0.11519 | 308.532 | 380.856 | 23.44 | — | — | 0 |
| NUS-WIDE-OBJ | RANDOM | v8_2 | False | -0.00087 | -0.00158 | -0.00012 | 104.648 | 103.336 | -1.25 | 2.0 | 5.0 | 0 |
| NUS-WIDE-OBJ | RANDOM | v8_2 | True | -0.00305 | -0.00417 | -0.00182 | 255.598 | 249.317 | -2.46 | 3.0 | 5.0 | 35 |
| Reuters | PUBLIC | v7 | False | -0.00002 | -0.00003 | -0.00001 | 3.756 | 3.726 | -0.78 | — | — | 0 |
| Reuters | PUBLIC | v8 | False | 0.00034 | 0.00000 | 0.00079 | 3.741 | 4.285 | 14.55 | — | — | 0 |
| Reuters | RANDOM | v7 | False | -0.00000 | -0.00013 | 0.00011 | 4.129 | 4.112 | -0.42 | — | — | 0 |
| Reuters | RANDOM | v7 | True | 0.04465 | 0.04361 | 0.04579 | 91.328 | 165.894 | 81.65 | — | — | 0 |
| Reuters | RANDOM | v8 | False | 0.00010 | 0.00007 | 0.00013 | 3.910 | 4.053 | 3.65 | — | — | 0 |
| Reuters | RANDOM | v8 | True | 0.04527 | 0.04421 | 0.04772 | 88.661 | 164.380 | 85.40 | — | — | 0 |
| Reuters | RANDOM | v8_2 | False | 0.00005 | 0.00001 | 0.00010 | 3.735 | 3.805 | 1.86 | 2.0 | 5.0 | 0 |
| Reuters | RANDOM | v8_2 | True | -0.00163 | -0.00528 | 0.00043 | 82.966 | 79.083 | -4.68 | 2.0 | 5.0 | 12 |

| Budget | Seconds |
|---|---|
| Elapsed | 7712.0 |
| Limit | 10800 |
