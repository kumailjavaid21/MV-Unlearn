# mvunlearn v7 executed research extension



This run preserves v1-v6.1 and their result files. All new artifacts are under results/v7; ignored working caches use the results/v7/cache junction to the local C: cache. No files were deleted and no packages were installed.



Environment: C:\Users\Kumail\AppData\Local\Programs\Python\Python311\python.exe. CPU only; four scientific workers, one BLAS/OMP/Numba thread each. Accounted execution wall time (checkpoint-based lower bound): 10.364 hours, including the 600-second preflight allowance. Calendar span: 99.617 hours. Unobserved checkpoint-to-resume window: 89.253 hours. The runner stopped during memory profiling and resumed on 10 December; its exact termination time and uncheckpointed work are unknown. Calendar time is not reported as fitting time. See interruption_accounting.json and the archived pre-resume manifest. Stage clocks include tests and preservation hashing; the interrupted memory segment is not fully measurable.

Run/resume in the active environment with `python experiments/run_pilot_v7.py --phase all`. Individual phases are utility, exactness, timing, privacy, baselines, memory and paper. `python experiments/run_pilot_v7.py --phase paper` regenerates reports without new scientific fits (the required unit tests still run). `python -B v7/progress.py` gives read-only progress. Reproduction uses the supplied frozen v6/v6.1 contexts/reference caches, the existing private master and the pinned unedited checkout; the runner installs nothing and performs no network requests.



## Executed scope



Stage A: Handwritten, OutdoorScene, MNIST-10k, Reuters; public seeds 0-9; both DI/PUBLIC preprocessing; m=20c with unchanged v6 caps; r=m,2m,5m,10m capped at TRAIN size. All 320 base fits, 50 independent singles and one 5% batch per cell. Reused v6.1 reference utility is copied without refitting. Frozen context files include the original split, preprocessing and caps.

Reuters/NUS-WIDE-OBJ scaling uses all feasible sizes from 2000,4000,8000,16000,full, ten seeds and both preps, with m=min(20c,400) fixed across n and r=min(5m,n). Main full-n NUS baseline capacity remains its v6 m=620; it is not substituted for the m=400 scaling study.

Privacy: random 5%/10%, r multiples [5], both preps, ten seeds, own FRESH/R-DELETE/NO-UNLEARN. Complementary half shadows, 16 on small datasets / 8 on large datasets, reuse the public v6 masks on TRAIN+NEVER. PUBLIC records remain excluded. Frozen preprocessing, fixed target m, v6 LOSO component selection, pooled IN/OUT variance, and paired record bootstrap (2000 per seed). CIs combine record resampling with fixed observed seeds, rather than a seed-level bootstrap.

Stage B: Handwritten, MNIST-10k, Reuters, NUS-WIDE-OBJ; seeds 0-4; corrected adapters ['Q-default', 'DC-default']. Fifty independent singles, one 5% batch, and every one of 200 stream requests for each method and seed. Checkpoints 100 and 200 compare corrected Ginart and reservoir pipelines to cold same-key fits. Initial/final per-view leaf sizes and widths are recorded in the parameter table and final_parameters fields. ginart_structure.csv records actual hyperparameters, widths, all leaf sizes and caps at every measured request/population size; T7e summarizes reductions and caps.

Memory: seed 0 for every Stage A/B method/dataset, independent cold train, single hit/miss where applicable, and 5% batch. Stage B also profiles request 200 after replaying PUBLIC/RANDOM history or reconstructing the independent NONPRIVATE retained-set input; reservoir/Ginart use their saved 200-request state and profile one further diagnostic request (201). These separate memory calls never replace scientific stream timings. PUBLIC/RANDOM train profiling starts with the exact frozen/sampled anchors and profiles graph construction; NONPRIVATE, reservoir and Ginart include anchor learning. All call peaks exclude preloaded inputs. Full per-call values are in memory.csv.

Skipped: no user-supplied >=100000-record dataset was present in the initial raw-data inventory; YouTubeFace_sel_fea.mat remains absent. The MAT label-shape inventory is in raw_inventory.json; the largest supplied dataset has 30000 records.



## Budgets and deviations



Approved reduction order: privacy r=5m only, Ginart defaults only, optional large study to two sizes. The measured-cost forecast and retained grid were fixed before privacy fits; see budget_plan.json. Actual reductions: Privacy restricted to r=5m; DC widths 8/32 sensitivity dropped; paper default retained; Q half-granularity alternative dropped; Ginart paper defaults only.

After the higher measured NUS costs were reported, the user explicitly clarified: finish the mandatory grid and treat 10 hours as a soft budget. The existing reductions remain in place; no mandatory seed or request count is dropped. See budget_preference.json.

The size-dependent paper DC default is primary in all comparisons and G5. Nominal widths 8/32 are sensitivities only, dropped first within the Ginart alternative budget reduction; the Q half-granularity alternative is dropped next if necessary. Nominal/default widths, effective reductions and all resulting leaf sizes are tabulated.

New FRESH NONPRIVATE fits use the private v7 anchor stream. Preliminary v7 FRESH timing files using a public comparison-derived anchor seed were preserved intact in the ignored protocol_archive, excluded from all reported measurements, and remeasured with the private stream. Frozen legacy reference fits and matched initializations remain the explicitly requested v6/v6.1 references.



## Randomness and guarantees



Private master SHA-256 only: `b5907c947b4cab65fdea0f4b7c8946dc61d13e0aef6e7395ec2d09bea97b8fcb`. The existing ignored master is reused; its bytes and derived private seeds never appear in reports or CSVs. Splits, deletion requests, shadow masks and spectral comparisons are public and reproducible. All newly sampled reservoir/anchor choices, Q phases, DC partitions and fresh anchor starts derive domain-separated streams from that master.

Reservoir priorities are independent per global record and shared across r and preprocessing within a fit; FRESH and shadows get separate banks. F uses a private, fixed per-view seed, cold k-means with n_init=10 small / 3 large, sorted reservoir IDs and R-only cross-view alignment. There is no warm start. Spectral k-means keeps the fixed v6 seed and n_init=3; k=5 graph neighbors.

At r=m with distinct points, F returns the reservoir point set. The legacy v6.1 RANDOM sampler uses a different domain/selection algorithm (direct sampling, rather than global private priority ranks), so identical old anchor IDs/ordering are not asserted. Duplicated coordinates may give redundant-centre differences under cold sklearn k-means; occupied clusters and warnings are retained rather than excluded. At r=n the reservoir learner uses full TRAIN sorted by global record ID, but its private F seed and sorted order need not match the legacy NONPRIVATE start/context order. The sampling-law comparison does not assert identical legacy floating-point centres.

Reservoir R-DELETE equals the deterministic cold same-key learner for fixed requests. After a reservoir hit it rebuilds; a miss uses the v6 dispatcher. IID private ranks make the retained reservoir have the fresh-fit distribution. For fixed r,m,d,V, a hit probability O(r/n) times an O(n) scan/rebuild gives n-independent expected UPDATE work, plus the fixed downstream cost. This statement does not make the O(n) feature/row/key caches constant-memory. Batch-hit probability and LABEL work must be accounted for separately.

For a fixed request of b records, P(hit)=1-C(n-r,b)/C(n,b) <= br/n. With fixed b,r,m,d,V and a miss cost C0, E[UPDATE] <= C0+(br/n)*(C_F(r,m)+c*n). The fixed v6 dispatcher may rebuild at small n; its positive linear rebuild model eventually chooses incremental misses as n grows. Exchangeability of retained IID ranks gives the fresh-reservoir law, and deterministic F/alignment/downstream preserve it. This argument concerns fixed requests independent of the private ranks; LABEL still costs at least linear time to emit n labels.

Corrected Q/DC use private exponential-race k-means++ coupling with Algorithm 7 categorical probabilities, fixed iteration/node streams, and conservative Q certification. Conditional cold-key audits establish equality on the measured sequences; the guarantee is a distributional released-state claim for fixed deletion requests under this coupling. It excludes private feature/key/metadata state and does not claim retained-record differential privacy or an adaptive-private-state adversary guarantee. Floating-point arithmetic and deterministic library behavior limit machine-level claims to the tested environment.



## Ginart provenance and correction ledger



Repository: https://github.com/tginart/deletion-efficient-kmeans; commit `014d4c49f6037fe0c8a0d590b7021da07221b8f8`; Python, BSD-2-Clause; [unaltered upstream notice](provenance/Ginart_LICENSE.md), copyright 2019 tginart. The clone remains unedited. Main results use v7/ginart_adapters.py. Nine strict expected-failing tests execute the original defects; corrected counterparts pass. [ginart_corrections.md](ginart_corrections.md) links each minimal counterexample, paper algorithm/section, fix and passing test.

Approved paper: arXiv **1907.05012v2**, revised 4 November 2019. [Local PDF](provenance/1907.05012v2.pdf) SHA-256 `0bf30f21084a4a2606867c3fa80aba4ff47db02234506a3559cb0cce448ab11e`. The abstract HTML and PDF fetched-version/URL/hash inventory is in provenance/arxiv_provenance.json. Network was limited to the original clone and the explicitly approved arxiv.org abstract/PDF pages.

Defaults: gamma=0.2, T=10, epsilon=2**round(-log10(n/(m*d**1.5))-3) per view, DC nominal width nearest power of two to n**0.3. The paper does not define undersized leaves: as approved, widths halve until each leaf has at least m records; if impossible use all leaf points, retaining m root centres (repeated point centres only for globally infeasible n<m). Full leaf-size arrays, widths, caps and final parameters are recorded; caps on base fits total 0. The frozen PUBLIC-PREP features are retained without a new minmax fit.

Conditional forward comparisons on the repository Gaussian toy use recorded initializations/phases and must agree below 1e-12. The appendix labelled **unmodified prototype** reports original toy and Handwritten fit/deletion outcomes, including exceptions. These observations never enter a comparison or G5. Q/DC use ten fixed Lloyd iterations and one initialization; legacy NONPRIVATE uses the frozen v6 converged multi-start procedure. These are measured complete anchor/MVAG pipelines, not replications of the paper timing constants.

The private exponential-race initializer currently generates a vector over the pinned global population and gathers active node IDs at each step. DC leaves incur this global-population randomness-generation overhead as well as their local Lloyd work. G5 compares the corrected Python adapter pipelines as implemented; it does not establish the original DC algorithm's asymptotic deletion bound or optimized runtime constants. The correction ledger records this sampler difference, and the transient priorities are excluded from the released state.



## Measurement and inference



UPDATE wall time includes the own anchor deletion/learning operation, graph rows/statistics, alignment, fusion, eigensolver and spectral k-means. It excludes LABEL, audit cold fits, serialization and checkpoint I/O. LABEL only supplies utility/audits. Singles are independent requests from the same original fit; stream requests are cumulative. Stage B reuses the identical Stage A reference/reservoir single/batch measurements on Handwritten, MNIST and Reuters (same seeds, frozen model, requests and method call); update_timing_sources labels the reuse, and these are never treated as additional independent samples. All 200-request streams and all Ginart/NUS timings are measured in B. NONPRIVATE refits are scheduled in 50-call blocks: each call receives precisely the cumulative deleted-ID set, request count, original matched starts or identical domain-separated fresh seed. They do not depend on the preceding fitted model, allowing all five seeds to share four workers without a long whole-seed tail. Training plus stream amortization uses 200 updates; legacy reference training times are the historical v6 target fit values, explicitly marked train_timing_source. New Ginart/reservoir training times are measured in v7.

Utility is mean ± sample SD across ten paired seeds. Exact two-sided Wilcoxon and Hodges-Lehmann 95% intervals reuse the tested v6.1 functions. Holm correction is across four datasets separately per preprocessing/r/metric; dagger means Holm p<0.05 and can denote a decrease. Pareto figures use seeds 0-4 for all plotted methods; OutdoorScene has no Ginart run, and NUS has r=5m only because it is a Stage B/scaling dataset. Dominance lines use measured plotted points only.

Stage A timing medians and p99 are pooled across the equal-size per-seed samples; SD is over seed means. Stage B reports means of per-seed median/p99 values, explicitly labelled in T7, with all individual-seed values retained in ginart_baselines.csv. Scientific latency samples are untraced; the separate memory-call diagnostic timings are not substituted for them.

G3 uses DI primary: full-n ten-seed MNIST/Reuters comparisons and five-seed NUS comparisons at their matched headline m, plus ten-seed fixed-m DI scaling slopes. G4 pools every executed dataset/prep/r/rate cell equally; TPR ratio is the ratio of pooled mean R-DELETE and own-FRESH TPRs. Calibration flags never select or exclude cells. G5 compares PUBLIC with the two corrected paper defaults on both single and batch means.

Tracemalloc diagnostic: primary RESERVOIR r=5m, DI-PREP, Handwritten seed 0, 20 interleaved paired requests after warmup. Traced/untraced wall ratio: 3.215; material threshold 10%; material=True. Instrumentation can materially slow Python bookkeeping. Reported scientific latency uses a separate untraced pass for every method, so the memory probe does not contaminate those latency samples. The paired check verifies identical labels and S0. A failure of the desired low-overhead property is reported explicitly rather than treated as a successful timing test.

Peak live tracemalloc allocation above preloaded input/cache; not process RSS and may omit untracked native allocations. Unique NumPy backing allocations plus full logical memmapped key vectors. Logical row-view nbytes and unused backing allocations are also reported: nearest-neighbor slices can retain full argsort buffers, while serialized caches compact them. These are implementation footprints, not space lower bounds. TRAIN feature stores including duplicate retained-fit arrays are separate; Python container overhead and shared experiment/public/never-source context excluded. Unique released NumPy backing allocations and protocol-5 pickle bytes; no rows, keys, or learner metadata.

Memory bars and T8 use maxima across the profiled train, single, batch and evolved-state calls at seed 0. The per-call CSV distinguishes those states. Resident bytes count backing allocations: a nearest-neighbor index slice can retain the full argsort allocation in a newly fitted graph, whereas pickle reload compacts the slice. Logical row-view bytes and unused backing bytes are reported separately; this implementation effect is not a fundamental algorithmic memory difference. No v6 core code was changed to optimize it.



## Health, decisions and artifacts



Reservoir utility health rows: 0; Ginart utility health rows: 0 (nonconvergence or fewer occupied clusters than c). They are preserved in health_failures.csv and ginart_health_failures.csv with no exclusions. FRESH calibration flags: 0/16 uncalibrated cells, all retained in G4. The full test suite runs after every stage; latest count at report generation: 141 passed plus 9 strict expected upstream failures. Preservation verifies 21372 old file SHA-256 hashes after every stage.

```text
criterion status                                                                                                                                                              observed                                                                                threshold
       G1   PASS                                                                                                952 deterministic audits; max S0 diff 0; chi-square p=0.31256,0.584463                      all labels identical and S0 diff <1e-8; both distributional p >0.01
       G2   FAIL                                                                                                      MNIST gap 3.25 ACC points; macro four-dataset gap 3.72179 points                                       MNIST <=5 points AND macro gap <=2 points, DI r=5m
       G3   FAIL MNIST-10k: single 5.267x, batch 1.143x; Reuters: single 63.35x, batch 2.895x; NUS-WIDE-OBJ: single 6.461x, batch 1.386x; slopes NUS-WIDE-OBJ=-0.6847, Reuters=-0.7648 all three full-n singles >=5x; all three 5% batches >=1.5x; both fixed-m DI slopes <=0.3
       G4   PASS                                                           pooled excess AUC -0.00128163; TPR@1% 0.0101107, own FRESH 0.0114598, ratio 0.882279; all 16 cells included          mean selected excess AUC <=0.02; ratio of pooled mean TPR@1% to own FRESH <=1.5
       G5   PASS                                                                              PUBLIC lower than both corrected default pipelines for singles and batch on 4/4 datasets                                 at least 3/4 datasets; five paired seeds; paper defaults
       G6    N/A                                                                                                        No supplied >=100000-record file present; optional run skipped                                           PUBLIC slope <=0.2 only if large file supplied
```



Every report table is printed by the paper phase, saved as a CSV and booktabs LaTeX under paper/. Raw per-request/per-seed CSVs remain under results/v7 or its ignored working cache. F1_pareto, F2_reservoir_scaling and F3_memory have standalone PDF+PNG, v6 colors, panel letters and no suptitle. Verification/hashes and visual-review records are written after final checks.



Stage seconds: {"A_exactness": 572.7268554000184, "A_privacy": 538.9777552001178, "A_timing": 5665.873099899851, "A_utility": 249.63509560003877, "B_baselines": 26902.553681500023, "C_memory": 448.08017609998933, "paper": 349.33005749998847}.

