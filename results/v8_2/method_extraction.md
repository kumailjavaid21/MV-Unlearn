# Frozen v8.2 MVAG method extraction

`models/mvanchor.py` is the pilot entry point for the adaptive-neighbour model. `experiments/run_pilot.py:118` calls `MVAnchor(c, seed).fit(train)` on the anchor branch, and `experiments/run_pilot.py:140` calls `unlearn_anchor` on that branch. Its weights and downstream settings are recorded below where they differ from the final path.

The final path loads a frozen v6 or v6.1 context and a v7 reference model (`v8/audit.py:49`, `v8/audit.py:55`, `v8/audit.py:61`). `v7/references.py:16` specifies `Spec(strategy,prep,20)`. `v8/history.py:135` selects `type(original.graph_) if implementation == 'v7' else CompactGraph`. `v8/compact_graph.py:56` defines `class CompactGraph(GraphModel):` and imports `GraphModel` from `v6.graph` at line 11. `v6/graph.py:6` imports `GraphModel as Previous` from `v5.graph`, and `v6/graph.py:22` defines `class GraphModel(Previous):`. Thus the final graph inherits fusion, the eigensolve, and voting from `v5/graph.py`.

The v8.2 fit calls `fit_stream_start(context, name, original, 'v8')` (`v8_2/fix.py:84`). The fix attaches `RentalGraph` only when `name == 'RANDOM'` (`v8_2/fix.py:70`). It first calls `super().row_delete_owned(requests, rng=rng, mode=mode)` and may replace the resulting row-cache chain with `[RowCache(*cache.gather(ids)) for cache in result.caches_]` (`v8_2/fix.py:44`, `v8_2/fix.py:59`). The v8.2 fixed timing grid invokes `run_child(dataset, 'RANDOM', 'v8_2', seed, 'fixed', 1, deadline)` (`v8_2/measure.py:195`). The v8.2 equivalence grid exercises the inherited PUBLIC and RESERVOIR operations as well (`v8_2/equivalence.py:35`).

On a RANDOM hit with no preceding rebuild or base compaction on that request, the cache policy adds `s × n_retained × Σ_v depth_before_v` to its rent and compares it to `n_original × (c0 × V + c1 × Σ_v depth_after_v)`. Depth counts nonempty override layers (`v8_2/fix.py:28`). The constants `s`, `c0`, and `c1` are read from `rental_calibration.csv` (`v8_2/fix.py:22`). At `result.rent_ms_ >= price` the cache is materialized and rent resets to zero (`v8_2/fix.py:53`, `v8_2/fix.py:56`, `v8_2/fix.py:62`). This happens after the inherited numerical update.

Notation used below. `V` is the number of views, `m` the number of anchors per view, and `c` the number of clusters. `b_v(x)[a]` is a raw bipartite row in view `v`, and `p_v(a)` maps an aligned anchor index `a` to a raw slot in view `v`. `C_vu` is an integer cross-view block. `Q = 10^13` is the scaling factor in those blocks. Indices are zero-based in code. `site-packages/` references are local dependency source under the specified Python 3.11 installation. The frozen run records NumPy 1.26.4 and SciPy 1.16.3 (`results/v8/environment.json:5`), and the workspace pins scikit-learn 1.7.2 (`requirements.txt:4`).

## 1. View weights and fusion

**a–b. Gram matrix, loss, objective, and update.** The Gram matrix is the trace of each aligned block divided by `Q`. The two index arrays inside `C_vu[p_v, p_u]` select corresponding pairs, one entry per aligned anchor. The full aligned matrix is gathered separately for the spectral step using `np.ix_`.

```text
G_vu = (1 / Q) × Σ_a C_vu[p_v(a), p_u(a)].
s = 10^(-10) × max(Σ_v G_vv, 1).
t = G w.
L_v(w) = max(G_vv − 2 t_v + wᵀt, 0) + s.
w_v(next) = (1 / sqrt(L_v(w))) / Σ_u (1 / sqrt(L_u(w))).
Reported objective at the returned w = Σ_v sqrt(L_v(w)).
```

`G_vv` is a view's aligned self-block trace divided by `Q`. `G_vu` is the corresponding cross-view quantity. Before rounding the row products, `G_vu` would be the inner product of the aligned bipartite matrices summed over retained records and anchor columns. On that ideal Gram, the expression inside `max` is the squared Frobenius distance from view `v` to the weighted consensus. The code evaluates the expression on the rounded Gram, clamps it at zero, then adds `s`. It uses no anchor degrees or eigen-embedding to compute `w`.

`v5/graph.py:76`
```python
        gram=np.array([[self.cross_[i][j][self.permutations_[i],self.permutations_[j]].sum()/PRODUCT_SCALE for j in range(v)] for i in range(v)])
        self.weights_,iterations,conv,self.objective_=fusion(gram)
```

`v3/graph.py:44` (the `fusion` imported at `v5/graph.py:10`)
```python
def fusion(gram,initial=None,tol=1e-11):
    v=len(gram); w=np.full(v,1/v) if initial is None else np.array(initial,float,copy=True)
    w/=w.sum(); diagonal=np.diag(gram)
    smoothing=max(float(np.trace(gram)),1)*1e-10
    converged=False
    for iteration in range(10000):
        product=gram@w
        loss=np.maximum(diagonal-2*product+w@product,0)+smoothing
        new=1/np.sqrt(loss); new/=new.sum()
        if np.max(abs(new-w))<tol:
            w=new; converged=True; break
        w=new
    product=gram@w
    objective=float(np.sqrt(np.maximum(diagonal-2*product+w@product,0)+smoothing).sum())
    return w,iteration+1,converged,objective
```

**c. Initialization and stopping.** The final call omits `initial`, so `w_v(0) = 1/V`, followed by division by `sum(w)`. Each iteration computes and accepts the new vector. It stops when `max_v |w_v(next) − w_v| < 10^(-11)` or after 10,000 updates. The number returned is `iteration + 1` and depends on the cell. The last vector is returned even if the cap is reached without convergence (`v3/graph.py:44`, `v5/graph.py:77`).

**d–e. Polish and deletion warm start.** In the frozen MVAG path both a separate polish and a fusion warm start are **not found**. Fit and incremental deletion call `downstream()` without an initial vector (`v6/graph.py:36`, `v6/graph.py:99`, `v8/compact_graph.py:79`, `v8/compact_graph.py:148`). A coupled rebuild calls `fit` on the retained views with the current anchors and permutations (`v6/graph.py:105`, `v8/compact_graph.py:106`). All of those solves start from uniform weights through `fusion(gram)`. The previous weights therefore have no role in the stopping trajectory.

The older v3/v4 path did use `w_initial = w_before_delete`, normalized to sum to one. What it called a polish was a **second full fusion solve from uniform weights on the same Gram**, with the same 10,000-step cap and `10^(-11)` stopping rule. It overwrote the first solve's weights, objective, and convergence flag, and added both iteration counts. The second solve's input depends only on the current Gram, which removes dependence on the first solve's warm start.

`v3/graph.py:171` and the inherited v4 downstream override at `v4/mvag.py:24`
```python
        return result.downstream(self.weights_)
```
```python
        self.weights_,iterations,converged,self.objective_=fusion(gram,initial_weights)
        if initial_weights is not None:
            self.weights_,polish,converged,self.objective_=fusion(gram);iterations+=polish
```

`v3/graph.py:94` also contains the same two calls. The pilot `MVAnchor` instead sets `self.weights_ = np.full(len(views), 1 / len(views))` (`models/mvanchor.py:51`). Its `WARM-START` reuses `init_anchors=[model.anchors_[i] for i in indices]`, and its graph-downdate path uses `np.full(len(indices), 1 / len(indices))` (`unlearn/anchor.py:25`, `unlearn/anchor.py:32`). Its warm start concerns anchor k-means.

## 2. Spectral step

**a. Matrix.** The graph first forms the full weighted sum, including both orientations of the off-diagonal cross-view blocks.

```text
S_raw[a,b] = Σ_v Σ_u w_v w_u C_vu[p_v(a), p_u(b)] / Q.
S0 = (S_raw + S_rawᵀ) / 2.
d_a = Σ_b S0[a,b].
D = diag(d), with the inverse factors computed from max(d_a, 10^(-15)).
N[a,b] = S0[a,b] / (sqrt(max(d_a, 10^(-15))) sqrt(max(d_b, 10^(-15)))).
Eigensolver input = (N + Nᵀ) / 2.
```

`v5/graph.py:78`
```python
        self.s0_=np.zeros((m,m))
        for i in range(v):
            for j in range(v):self.s0_+=self.weights_[i]*self.weights_[j]*(self.cross_[i][j][np.ix_(self.permutations_[i],self.permutations_[j])]/PRODUCT_SCALE)
        self.s0_=(self.s0_+self.s0_.T)/2;self.degree_=self.s0_.sum(1);self.profile_['fusion_iterations']=iterations
```

**b–c. Solve and cluster.** The call uses `scipy.linalg.eigh` with the inclusive zero-based subset `[m − c, m − 1]`, the `c` largest eigenvalues of the normalized adjacency. The project omits the `driver` keyword. The installed SciPy default for this standard real symmetric problem is `evr` (`syevr` in double precision). An explicit start vector and a native eigensolver iteration count are **not found**. The audit wrapper only copies the returned eigenvalues and raw vectors (`v8/audit.py:103`). For each anchor `a`, the embedding is `F[a,:] = U[a,:] / max(||U[a,:]||₂, 10^(-15))` before clustering.

`v5/graph.py:6`, `v5/graph.py:83`, and `v5/graph.py:86`
```python
from scipy.linalg import eigh
```
```python
        inv=1/np.sqrt(np.maximum(self.degree_,1e-15));normal=self.s0_*inv[:,None]*inv[None,:]
        _,vectors=eigh((normal+normal.T)/2,subset_by_index=(m-self.n_clusters,m-1));vectors/=np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-15)
```
```python
        km=KMeans(self.n_clusters,n_init=3,random_state=self.seed,max_iter=1000).fit(vectors)
        self.anchor_labels_=km.labels_;self.spectral_centres_=km.cluster_centers_;self.profile_['spectral_kmeans_seconds']+=time.perf_counter()-t
```

The solve is standard real symmetric as evidenced by `pfx = 'he' if cplx else 'sy'`, `driver = "evr" if b is None else ("gvx" if subset else "gvd")`, and `get_lapack_funcs((pfx + driver, pfx+driver+'_lwork'), ...)` (`site-packages/scipy/linalg/_decomp.py:521`, `:537`, `:547`). Its signature exposes `driver=None` and no start-vector parameter (`site-packages/scipy/linalg/_decomp.py:285`).

The final spectral clustering is `c`-means on the `m` rows of `F`, minimizing within-cluster squared Euclidean distances. It uses three starts and `max_iter=1000`. The installed defaults are `init="k-means++"`, `tol=1e-4`, and `algorithm="lloyd"` (`site-packages/sklearn/cluster/_kmeans.py:1381`, `:1384`, `:1388`). The seed for the benchmark is `public_seed(split_seed, 'spectral')` (`v6/factory.py:52`, `v7/reservoir.py:47`, `v7/references.py:24`). The helper computes the little-endian integer from the first four bytes of `SHA256(UTF8(str(split_seed) + '|spectral'))` (`v3/anchors.py:13`). It is carried through stream fits via `graph.seed` (`v8/history.py:143`).

`v3/anchors.py:13`
```python
def public_seed(seed,*parts):
    text='|'.join(map(str,(seed,*parts))).encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:4],'little')
```

The pilot computes `S0 = Bᵀ diag(1 / max(B 1, 10^(-300))) B` from its dense consensus rows (`models/mvanchor.py:22`). Its graph subtraction removes the deleted rows' same contribution, then symmetrizes and re-sums degrees (`models/mvanchor.py:27`, `unlearn/anchor.py:35`). The pilot row-normalizes its eigenvectors as above and uses `random_state=self.seed, n_init=10, max_iter=300` (`models/mvanchor.py:59`, `models/mvanchor.py:63`, `models/mvanchor.py:65`).

## 3. Record labels

**a. Vote.** For a record `x` and an aligned anchor slot `a`, the consensus is the weighted sum of its aligned per-view rows. Let `g_a` denote the spectral k-means cluster of aligned anchor `a`.

```text
b(x)[a] = Σ_v w_v b_v(x)[p_v(a)].
score_h(x) = Σ_a b(x)[a] 1[g_a = h].
vote_h(x) = score_h(x) / max(Σ_j score_j(x), 10^(-300)).
label(x) = smallest index h attaining max_j vote_j(x).
```

`v6/graph.py:38` uses `b=sum(w*rows(*cache.gather(ids),self.n_anchors)[:,p] for w,cache,p in zip(self.weights_,self.caches_,self.permutations_)).tocsr()` and `self.labels_=self.u_.argmax(1)` at line 40. It labels active training IDs. For new inputs, `v6/graph.py:44` computes `rows(order,d,self.n_anchors)[:,p]` and line 45 sums `w*b`. `v5/graph.py:112` defines `predict_membership` as `self.vote(self.query(views)[0])`. `v8/models.py:97` implements the same per-record formula for `label_one`, including `graph.vote(sum(aligned).tocsr()).argmax(axis=1)[0]` at line 104.

`v5/graph.py:97`
```python
    def vote(self,b):
        u=np.asarray(b@np.eye(self.n_clusters)[self.anchor_labels_]);return u/np.maximum(u.sum(1,keepdims=True),1e-300)
```

**b. Tie.** `argmax` returns the first maximum, so a tie selects the smallest zero-based cluster ID. A row whose votes are all zero also selects 0. NumPy states that the indices “corresponding to the first occurrence are returned” (`site-packages/numpy/core/fromnumeric.py:1180`). The pilot uses the same one-hot vote and `argmax`, with uniform weights and the pilot's unpermuted rows (`models/mvanchor.py:51`, `models/mvanchor.py:67`, `models/mvanchor.py:71`). The separate `embed(b)` computation forms `b @ self.embedding_` and row-normalizes it for `full_features` (`v5/graph.py:102`, `v5/graph.py:110`).

## 4. Bipartite rows

**a–b. Closed form, k, distances, and ties.** Let `k_eff = min(k, m − 1)` and let `a_1, …, a_(k_eff+1)` be the raw anchor slots in stable ascending order of `δ_j = ||x − anchor[a_j]||₂²`. With `t = δ_(k_eff+1)`, define `u_j = max(t − δ_j, 0)` for `j = 1, …, k_eff` and `U = Σ_j u_j`. The weight on slot `a_j` is `u_j / U` if `U > 10^(-24)` and `1/k_eff` otherwise. All other slots have weight zero. Thus the `(k_eff+1)`-th neighbour determines the cutoff and receives zero weight, including in the fallback. A tie in squared distance is ordered by smaller raw anchor slot first, and a tied slot among the first `k_eff` can have zero weight in the nonfallback branch.

`v6/graph.py:12`
```python
def nearest(x,a,k=5):
    d=cdist(x,a,'sqeuclidean');order=np.argsort(d,axis=1,kind='stable')[:,:min(k+1,len(a))]
    return order,np.take_along_axis(d,order,axis=1)
```

`v6/graph.py:18`
```python
    k=order.shape[1]-1;numer=np.maximum(d[:,[k]]-d[:,:k],0);den=numer.sum(1,keepdims=True)
    w=np.divide(numer,den,out=np.full_like(numer,1/k),where=den>1e-24)
    return sparse.csr_matrix((w.ravel(),(np.repeat(np.arange(len(order)),k),order[:,:k].ravel())),shape=(len(order),m))
```

The final main spec sets `k:int=5` (`v6/factory.py:19`). `CompactGraph` uses the same builder and delegates nearest-neighbour search to v6, copying the returned order (`v8/compact_graph.py:11`, `v8/compact_graph.py:16`, `v8/compact_graph.py:60`). On a RANDOM hit, the affected-row screening uses the same cutoff and tie order. `v8/compact_graph.py:135` computes `entrants = (new < distances[:, [-1]]) | ((new == distances[:, [-1]]) & (slot_array < order[:, [-1]]))`. Line 136 also includes rows whose cached top `k_eff+1` contains a changed slot. The pilot `affinity` uses the same adaptive formula and writes only the selected columns into a dense zero matrix (`models/mvanchor.py:7`, `models/mvanchor.py:15`, `models/mvanchor.py:19`).

## 5. Cross-view anchor alignment

**a. Maximum-overlap assignment.** For the alignment set `A`, assign each record to its nearest raw anchor in each view. Call that slot `a_v(x)`. View 0 is the reference and `p_0(i) = i`. For each other view solve the one-to-one assignment

```text
H_v[i,j] = Σ_(x in A) 1[a_0(x) = i and a_v(x) = j].
p_v ∈ argmax_(permutations p) Σ_i H_v[i,p(i)].
```

The code calls SciPy `linear_sum_assignment` on `−H_v` and orders the returned columns by the reference-row indices. A project-specific tie-break between equally optimal global assignments is **not found**. The hard assignments use squared Euclidean distance and the first raw slot at equal distance (`v6/graph.py:12`, `v7/reservoir.py:19`).

**b. Which records and when.** For **PUBLIC**, both k-means anchors and the overlap matrix use the PUBLIC split. For the standard PUBLIC-PREP context that is the raw transformed PUBLIC partition before radius clipping. The anchors and permutations are cached together, and the graph uses `dynamic_alignment=False`. Row deletions use those frozen permutations, including on a graph rebuild (`v6/factory.py:32`, `v6/factory.py:61`, `v7/references.py:23`, `v8/compact_graph.py:106`).

`v6/factory.py:37`
```python
        centres=public_anchors(ctx['public'],m,ctx['seed'],ctx['n_init']);labels=[nearest(x,a)[0][:,0] for x,a in zip(ctx['public'],centres)];perms=[np.arange(m)]
        for assignment in labels[1:]:
            counts=np.zeros((m,m),np.int64);np.add.at(counts,(labels[0],assignment),1);r,c=linear_sum_assignment(-counts);perms.append(c[np.argsort(r)])
        value=(centres,perms)
```

PUBLIC anchor k-means is per view via `kmeans_fit(x,m,public_seed(seed,'public',v),n_init)` (`v3/anchors.py:44`). That helper runs k-means++ starts, with `n_init=1, tol=0, max_iter=1000` per fit and selects smallest inertia (`v3/anchors.py:31`). The context supplies 3 anchor starts on `LARGE`, and 10 otherwise (`v6/protocol.py:40`). These settings are distinct from spectral k-means.

For **RESERVOIR**, `A` is the top-priority subset of currently retained TRAIN IDs, shared across views. The code takes `r = min(multiple × m, n_retained)`, uses increasing ID to resolve a priority tie at the selection boundary, and returns the selected records in increasing global ID order (`v7/private.py:42`). The frozen audit target loads `RESERVOIR_5r_20c.pkl` (`v8/audit.py:63`). Each view fits anchors using its reservoir rows and `seed('reservoir_F', self.dataset, self.split_seed, self.m, view)` (`v7/reservoir.py:67`). The alignment uses the **same reservoir rows**, then the graph estimates row statistics on **all retained TRAIN** with those anchors and fixed permutations. A reservoir hit reselects using the same key bank and refits anchors and alignment. A miss leaves membership, anchors, and alignment in place and calls the row-delete route, whose dispatcher can rebuild the graph with the same anchors and permutation.

`v7/reservoir.py:19`, `v7/reservoir.py:62`, `v7/reservoir.py:71`, `v7/reservoir.py:78`
```python
    assignments = [cdist(x, a, 'sqeuclidean').argmin(1) for x, a in zip(views, anchors)]
    permutations = [np.arange(m)]
    for other in assignments[1:]:
        counts = np.zeros((m,m), np.int64)
        np.add.at(counts, (assignments[0], other), 1)
        rows, columns = linear_sum_assignment(-counts)
        permutations.append(columns[np.argsort(rows)])
```
```python
        chosen = self.bank.top(self.ids_[active], self.multiple*self.m)
        positions = active[chosen]
        reservoir = [x[positions] for x in self.views_]
```
```python
        return positions, anchors, alignment(reservoir, anchors), iterations, converged
```
```python
        graph = GraphModel(self.n_clusters, self.seed, anchors, permutations=permutations, dynamic_alignment=False)
```

The v7 graph fit is `graph.fit([x[active] for x in self.views_])` (`v7/reservoir.py:82`). The v8 owned stream uses `state._anchors(active)` and `graph.fit([view[active] for view in self.views])` (`v8/models.py:39`, `v8/models.py:46`). `v8/models.py:68` triggers the anchor rebuild when the request intersects `reservoir_set_`, and line 77 calls `row_delete_owned` on a miss. The E4 PUBLIC setup applies the same overlap logic through `alignment(context['public'], anchors)` (`v8/large_scale.py:93`).

For context, RANDOM uses `anchors=[x[ids] for x in views]` with a shared slot order (`v6/factory.py:51`). Its permutation defaults to identity (`v6/graph.py:35`), since it passes no permutation and enables dynamic alignment only for NONPRIVATE (`v6/factory.py:61`). A cross-view alignment stage in legacy `models/mvanchor.py` is **not found**. The pilot computes each view's anchors and affinities and sums the raw columns (`models/mvanchor.py:45`, `models/mvanchor.py:52`).

## 6. Preprocessing

The final code loads saved contexts rather than selecting or fitting a new transform for each deletion (`v8/audit.py:47`). In the context builder, `split(y,seed)` uses one uniform seeded permutation of all record positions. With default `p=.2` and `shift=False`, it reserves the first `max(2,floor(.2n))` positions as PUBLIC, the rest of the first `floor(.2n)+floor(.6n)` positions as TRAIN, and the remainder as NEVER (`v4/protocol.py:70`). The conditional class-shift branch is inactive for this call (`v6/protocol.py:32`).

**a. PUBLIC-PREP.** Fit all view transforms on PUBLIC only. For non-Reuters numeric views, densify a sparse view, then use a per-feature z-score `z_j = (x_j − μ_j) / s_j`. Here `μ_j` is the PUBLIC mean, `s_j = sqrt(PUBLIC population variance)`, and `s_j = 1` for a feature the installed scaler flags constant by its floating-point variance bound. The dense transform literally executes `X -= self.mean_` and `X /= self.scale_` (`site-packages/sklearn/preprocessing/_data.py:1096`, `:1098`). Centering and scaling default on (`:864`), population variance uses `ddof=0` (`:837`), and the constant mask and replacement scale are at `:88`, `:1046`, `:1049`, and `:123` in the same file.

For a numeric width `d > 50`, apply centered, unwhitened randomized PCA with `d_out = min(50, n_PUBLIC − 1)`, `iterated_power=7`, and `random_state=public_seed(split_seed, 'pca', v)`. If `d ≤ 50`, keep `d` standardized columns with no PCA or padding. The PCA map is `(z − μ_PCA) Wᵀ`, where the rows of `W` are the fitted principal components. The installed source sets `whiten=False` and computes `X_transformed = X @ self.components_.T` followed by the mean projection subtraction (`site-packages/sklearn/decomposition/_pca.py:404`, `site-packages/sklearn/decomposition/_base.py:148`, `:155`).

Reuters uses the supplied features as CSR. The raw loader returns the floating signed entries, and the PUBLIC-PREP TF-IDF call uses these values directly (`v5/protocol.py:23`, `v5/protocol.py:26`, `v4/protocol.py:30`, `v4/protocol.py:90`). For each feature, `idf_j = 1 + ln((1+n_PUBLIC)/(1+df_j))`, with `df_j` the CSR column-index count on PUBLIC. Multiply each entry `x_j` by `idf_j` and row-normalize the resulting vector to L2 norm one when nonzero. The default has `smooth_idf=True` and `sublinear_tf=False`. `site-packages/sklearn/feature_extraction/text.py:924` implements the count with `np.bincount(X.indices, minlength=X.shape[1])`. The defaults, smoothing, log, multiplication, and normalization are at `:1629`, `:1668`, `:1678`, `:1719`, and `:1722` in that file. Apply uncentered randomized `TruncatedSVD` to get `z Wᵀ` with `min(50, n_PUBLIC − 1, d − 1)` components, `n_iter=7`, and `public_seed(split_seed, 'svd', v)`. The installed default is `algorithm="randomized"` and the transform is `safe_sparse_dot(X, self.components_.T)` (`site-packages/sklearn/decomposition/_truncated_svd.py:175`, `:293`).

`v4/protocol.py:89`
```python
            if self.text:
                first=TfidfTransformer(norm='l2').fit(sparse.csr_matrix(x));z=first.transform(sparse.csr_matrix(x))
                reducer=TruncatedSVD(min(self.dim,z.shape[0]-1,z.shape[1]-1),n_iter=7,random_state=public_seed(self.seed,'svd',v)).fit(z)
            else:
                x=x.toarray() if sparse.issparse(x) else x
                first=StandardScaler().fit(x);z=first.transform(x)
                reducer=PCA(min(self.dim,z.shape[0]-1),svd_solver='randomized',iterated_power=7,
                            random_state=public_seed(self.seed,'pca',v)).fit(z) if z.shape[1]>self.dim else None
```

After the transform, `R_v` is the 90th percentile of the L2 norms of the **unclipped transformed PUBLIC rows** per view. NumPy's percentile default is `method="linear"` (`site-packages/numpy/lib/function_base.py:3998`). Each TRAIN and NEVER row `z` becomes `z × min(1, R_v / max(||z||₂, 10^(-300)))`. This clips row norms by scaling the whole row. The PUBLIC anchors and alignment receive `raw_transform(PUBLIC)` without that clipping. Output views are made contiguous floating arrays (`v4/protocol.py:105`).

`v4/protocol.py:98`, `v3/protocol.py:22`, and `v6/protocol.py:37`
```python
        z=self.raw_transform(public);self.radii=np.array([np.percentile(np.linalg.norm(x,axis=1),90) for x in z])
```
```python
def clip(views,radii):
    return [np.ascontiguousarray(x*np.minimum(1,r/np.maximum(np.linalg.norm(x,axis=1),1e-300))[:,None])
            for x,r in zip(views,radii)]
```
```python
        transform=Preprocessor(seed,50,text=name=='Reuters').fit([x[pub] for x in xs])
        public=transform.raw_transform([x[pub] for x in xs]);training=transform.transform([x[train] for x in xs]);controls=transform.transform([x[never] for x in xs]);projection_seeds=[]
```

**b. DI-PREP.** For every view apply the signed map `f(x_j) = sign(x_j) ln(1+|x_j|)`. Reuters uses it on CSR data entries, preserving zeros and signs. Define `L(z) = z / max(||z||₂, 10^(-300))`. Compute `u = L(f(x))`. For `d > 50`, set `y = u P_v` with `P_v` a `d × 50` Gaussian matrix with independent entries of mean 0 and standard deviation `1/sqrt(50)`. For `d ≤ 50` take `y = u`. Output `L(y)` in either case, so zero rows remain zero. The Reuters sparse branch uses `z @ p`, and the numeric branch uses `np.einsum('nd,df->nf',z,p,optimize=False)`. This transform learns no centering, PCA/SVD basis, feature frequencies, or clipping radius. The projection depends on the view width and seed `public_seed(0,'v5_DI_projection',dataset,v)`, the little-endian integer of the first four SHA-256 bytes of the UTF-8 text `0|v5_DI_projection|<dataset>|<v>`. It has no split-seed term (`v3/anchors.py:13`).

`v6/protocol.py:17` inherits the v5 transform and uses `dim=50` in the frozen context. `v6/protocol.py:22` and `v5/protocol.py:49` give the projection and row operations:

```python
            seed=public_seed(0,'v5_DI_projection',self.dataset,v);self.seeds.append(seed)
            self.projections.append(np.random.default_rng(seed).normal(0,1/np.sqrt(self.dim),size=(x.shape[1],self.dim)) if x.shape[1]>self.dim else None)
```
```python
                z.data=np.sign(z.data)*np.log1p(abs(z.data));norm=np.sqrt(np.asarray(z.multiply(z).sum(1)).ravel())
                z=z.multiply((1/np.maximum(norm,1e-300))[:,None]).tocsr()
                z=np.asarray(z@p) if p is not None else z.toarray()
            else:
                x=x.toarray() if sparse.issparse(x) else np.asarray(x,float)
                z=np.sign(x)*np.log1p(abs(x));z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-300)
                if p is not None:z=np.einsum('nd,df->nf',z,p,optimize=False)
            z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-300);result.append(np.ascontiguousarray(z))
```

The E4 YouTubeFace context has the same 50-dimensional rule and calls `DIPrep(NAME).fit(features)` and `Preprocessor(seed, 50).fit([x[public] for x in features])` (`v8/large_scale.py:70`, `v8/large_scale.py:74`). The original `MVAnchor` receives transformed arrays. Its legacy experiment fits `data.loaders.Preprocessor` on TRAIN and uses TF-IDF for BBCSport or StandardScaler otherwise (`experiments/run_pilot.py:111`, `data/loaders.py:75`).

## 7. Integer statistics

**Scale and rounding.** If `q` denotes the quantization step, `q = 10^(-13)`. If `q` denotes the integer multiplier, it is `Q = 10^13` (`v3/graph.py:13`). Quantization is on **each record's product in each pair of raw anchor slots**, before summing. The operator is NumPy `rint`, nearest integer with ties to even, then cast to signed `int64`.

```text
τ_vu(x)[a,b] = RNE((b_v(x)[a] × b_u(x)[b]) × 10^13).
C_vu[a,b] = Σ_(x in retained TRAIN) τ_vu(x)[a,b].
Dequantized C_vu = C_vu / 10^13.
```

`v6/statistics.py:7`
```python
def _cross(li,lp,lv,ri,rp,rv,m):
    hi=np.zeros((m,m),np.int64);lo=np.zeros((m,m),np.int64)
    for row in range(len(lp)-1):
        for a in range(lp[row],lp[row+1]):
            for b in range(rp[row],rp[row+1]):
                val=np.int64(np.rint((lv[a]*rv[b])*1e13));i=li[a];j=ri[b]
                hi[i,j]+=val>>32;lo[i,j]+=val & 4294967295
    for i in range(m):
        for j in range(m):
            hi[i,j]+=lo[i,j]>>32;lo[i,j]&=4294967295
    return (hi<<32)+lo
```

The kernel is compiled as `njit(nogil=True,fastmath=False,parallel=False,cache=False)` when Numba is available, and otherwise `cross_statistics` calls the NumPy kernel (`v6/statistics.py:19`, `v6/statistics.py:21`). The fallback computes `products=np.rint(lv[:,:,None]*rv[:,None,:]*PRODUCT_SCALE).astype(np.int64)` and uses `np.add.at` on the integer accumulator (`v3/graph.py:27`, `v3/graph.py:30`).

**Limbs.** Let `B = 2^32`. During compiled accumulation, `hi += val >> 32` is a signed arithmetic high part and `lo += val & (B−1)` is the low 32-bit value in a signed `int64` container. After summing, add `lo >> 32` to `hi`, mask `lo` by `B−1`, and repack `C = (hi << 32) + lo`. The live block is a single signed two's-complement `int64` matrix. For auditing, the code unpacks a block into `high = C >> 32` and `low = C & 0xffffffff` (`v8/audit.py:90`).

**Blocks stored and updated.** `τ_vu(x)` above is the row contribution. Persisted per-record integer `τ` tensors are **not found**. The graph caches nearest slot IDs and squared distances per row, computes each aggregate block with `v ≤ u`, and makes the `u,v` entry a transpose view. The live `cross_` therefore exposes all ordered pairs, with one materialized block per unordered view pair. Serialized MVAG target and reservoir models retain only the upper triangle and recreate the transpose on load. The audit exports both limbs of every ordered block.

`v8/compact_graph.py:60`, `v6/experiment.py:53`, and `v8/audit.py:144`
```python
        self.caches_ = [RowCache(*nearest(x, a, self.k)) for x, a in zip(views, self.anchors_)]
        matrices = [rows(cache.order, cache.distances, self.n_anchors) for cache in self.caches_]
        n_views = len(views)
        self.cross_ = [[None] * n_views for _ in views]
        for i in range(n_views):
            for j in range(i, n_views):
                matrix = cross_statistics(matrices[i], matrices[j])
                self.cross_[i][j] = matrix
                self.cross_[j][i] = matrix.T
```
```python
    else:cached.cross_=[[model.cross_[i][j] if j>=i else None for j in range(len(model.cross_))] for i in range(len(model.cross_))]
```
```python
    for i, row in enumerate(graph.cross_):
        for j, matrix in enumerate(row):
            hi, lo = limbs(matrix)
            yield f'T_high_v{i}_v{j}', hi
            yield f'T_low_v{i}_v{j}', lo
```

`v6/experiment.py:45` and `v7/common.py:75` restore the transposes. `v7/common.py:61` applies the same one-triangle serialization. For an incremental delete, the update is `C_new = C_old − Σ_deleted τ_old − Σ_affected τ_old + Σ_affected τ_new`, with the affected term empty when no anchor changes. The code subtracts the deleted products at `v8/compact_graph.py:121`, then subtracts and re-adds products on the retained affected union at `v8/compact_graph.py:143`. The shared kernel update is `self.cross_[i][j]+=sign*cross_statistics(bs[i],bs[j])` for `j ≥ i` (`v6/graph.py:50`). Aligned indexing and division by `Q` happen downstream (`v5/graph.py:76`, `v5/graph.py:80`).

**Separate anchor quantization in the Q baseline.** A coordinate grid for PUBLIC, RANDOM, or RESERVOIR anchors is **not found** in their fit paths (`v6/factory.py:49`, `v7/reservoir.py:67`). The v8 E2 Q comparison invokes `GinartPipeline` (`v8/efficiency.py:90`), whose Q learner separately quantizes each anchor coordinate as `ε × (RNE(a/ε − phase) + phase)`. Here `a` is the balanced cluster mean, `(sum + (D − count) × previous) / D` with `D = max(count, γ n/k)` and `γ=.2`. The default grid is `ε = 2^RNE(−log10(n/(k d^1.5)) − 3)`. The phase is uniform on `[−.5,.5)` per coordinate and step, and the fit accepts only strict decreases in squared-error loss for up to 10 steps (`v7/ginart_adapters.py:19`, `v7/ginart_adapters.py:61`, `v7/ginart_adapters.py:65`, `v7/ginart_adapters.py:71`, `v7/ginart_adapters.py:88`). The literal coordinate quantizer is `return epsilon*(np.rint(analog/epsilon-phase)+phase)` (`v7/ginart_adapters.py:62`). The v8 fast scope changes the sampler and key-bank binding (`v8/ginart_adapters_fast.py:66`). That comparison still builds the same v6 integer-statistics graph from its learned anchors (`v7/ginart_adapters.py:199`).
