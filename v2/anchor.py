import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans, kmeans_plusplus
from ..models.mvanchor import affinity, graph_statistics

def nearest_state(x, centres):
    distances = cdist(x, centres)
    order = np.argsort(distances, axis=1, kind='stable')
    return order[:, 0], np.take_along_axis(distances, order[:, :2], axis=1), order[:, :7], distances

def hard_statistics(x, labels, m):
    sums = np.zeros((m, x.shape[1]))
    np.add.at(sums, labels, x)
    return sums, np.bincount(labels, minlength=m).astype(float)

def anchor_kmeans(x, m, seed, initial=None, max_iter=1000):
    best = None
    for restart in range(10 if initial is None else 1):
        if initial is None:
            start, ids = kmeans_plusplus(x, m, random_state=seed + restart * 100003)
        else:
            start, ids = np.array(initial, copy=True), None
        km = KMeans(m, init=start, n_init=1, random_state=seed + restart * 100003,
                    max_iter=max_iter, tol=0., algorithm='lloyd').fit(x)
        if best is None or km.inertia_ < best[0].inertia_:
            best = km, start.copy(), ids
    return best

class MVAnchor:
    def __init__(self, n_clusters, seed=0, n_anchors=None, neighbors=5, max_iter=1000):
        self.n_clusters, self.seed = n_clusters, seed
        self.n_anchors, self.neighbors, self.max_iter = n_anchors, neighbors, max_iter

    def fit(self, views, init_centres=None, align=True):
        m = self.n_anchors or min(200, len(views[0]) // 5)
        if m < self.n_clusters or len(views[0]) < m:
            raise ValueError('Insufficient samples or anchors')
        self.n_anchors = m
        self.anchors_, self.initial_centres_, self.initial_ids_ = [], [], []
        self.assignments_, self.sums_, self.counts_, self.distance_bounds_ = [], [], [], []
        self.neighbor_ids_, self.graph_bounds_, self.b_views_, iterations, objectives = [], [], [], [], []
        for v, x in enumerate(views):
            km, start, ids = anchor_kmeans(x, m, self.seed + v * 1009,
                                          initial=None if init_centres is None else init_centres[v], max_iter=self.max_iter)
            centres = km.cluster_centers_
            labels, bounds, neighbors, full_distances = nearest_state(x, centres)
            if v and align and init_centres is None:
                # Independently fitted anchor indices have no shared meaning.
                overlap = np.zeros((m, m), dtype=int)
                np.add.at(overlap, (self.assignments_[0], labels), 1)
                rows, columns = linear_sum_assignment(-overlap)
                permutation = columns[np.argsort(rows)]
                centres, start = centres[permutation], start[permutation]
                ids = ids[permutation] if ids is not None else None
                labels, bounds, neighbors, full_distances = nearest_state(x, centres)
            sums, counts = hard_statistics(x, labels, m)
            self.anchors_.append(centres.copy())
            self.initial_centres_.append(start)
            self.initial_ids_.append(ids)
            self.assignments_.append(labels)
            self.sums_.append(sums); self.counts_.append(counts)
            self.distance_bounds_.append(bounds); self.neighbor_ids_.append(neighbors)
            sorted_distances=np.take_along_axis(full_distances,neighbors,axis=1)
            self.graph_bounds_.append(sorted_distances[:,6]-sorted_distances[:,5] if m>6 else np.full(len(x),np.inf))
            self.b_views_.append(affinity(x, centres, self.neighbors))
            iterations.append(km.n_iter_); objectives.append(km.inertia_)
        self.anchor_iterations_ = iterations
        self.anchor_objective_ = float(sum(objectives))
        self.anchor_converged_ = all(i < self.max_iter for i in iterations)
        self.n_rechecked_, self.n_graph_rows_ = 0, len(views[0])
        self.fuse()
        return self.spectral()

    def fuse(self, build_graph=True):
        self.weights_ = np.full(len(self.b_views_), 1 / len(self.b_views_))
        previous = None
        self.fusion_converged_ = False
        for iteration in range(200):
            b = sum(w * bv for w, bv in zip(self.weights_, self.b_views_))
            losses = np.array([np.sum((bv - b) ** 2) for bv in self.b_views_])
            objective = float(np.sqrt(losses + 1e-12).sum())
            w = 1 / np.sqrt(losses + 1e-12); w /= w.sum()
            if previous is not None and (abs(objective - previous) / max(previous, 1e-12) < 1e-7 or np.max(abs(w - self.weights_)) < 1e-7):
                self.fusion_converged_ = True
                self.weights_ = w
                break
            self.weights_, previous = w, objective
        self.fusion_iterations_, self.graph_loss_ = iteration + 1, objective
        self.b_ = sum(w * bv for w, bv in zip(self.weights_, self.b_views_))
        if build_graph:
            self.s0_, self.degree_ = graph_statistics(self.b_)
        return self

    def spectral(self):
        m = len(self.s0_)
        inv = 1 / np.sqrt(np.maximum(self.degree_, 1e-15))
        norm = self.s0_ * inv[:, None] * inv[None, :]
        _, vectors = eigh((norm + norm.T) / 2, subset_by_index=(m - self.n_clusters, m - 1))
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-15)
        km = KMeans(self.n_clusters, n_init=20, random_state=self.seed, max_iter=1000).fit(vectors)
        self.anchor_labels_, self.embedding_ = km.labels_, vectors
        self.spectral_iterations_ = km.n_iter_
        self.u_ = self.vote(self.b_); self.labels_ = self.u_.argmax(1)
        self.n_iter_ = int(max(getattr(self, 'anchor_iterations_', [0])) + self.fusion_iterations_ + km.n_iter_)
        self.converged_ = bool(getattr(self, 'anchor_converged_', True) and self.fusion_converged_ and km.n_iter_ < 1000)
        self.objective_ = self.graph_loss_
        return self

    def vote(self, b):
        votes = b @ np.eye(self.n_clusters)[self.anchor_labels_]
        return votes / np.maximum(votes.sum(1, keepdims=True), 1e-300)

    def query_graph(self, views):
        return sum(w * affinity(x, anchors, self.neighbors) for w, x, anchors in zip(self.weights_, views, self.anchors_))

    def predict_membership(self, views):
        return self.vote(self.query_graph(views))

    def attack_features(self, views):
        b = self.query_graph(views)
        d = sum(w * cdist(x, a, 'sqeuclidean').min(1) for w, x, a in zip(self.weights_, views, self.anchors_))
        return np.column_stack((self.vote(b).max(1), np.sqrt(d), b.sum(1)))

    def lira_features(self, views):
        return self.attack_features(views)[:, [1]]
