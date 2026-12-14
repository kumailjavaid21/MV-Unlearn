"""Multi-view adaptive-neighbour anchor graph with exact row contributions."""
import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

def affinity(x, anchors, neighbors=5):
    distances = cdist(x, anchors, 'sqeuclidean')
    k = min(neighbors, len(anchors) - 1)
    if k < 1:
        raise ValueError('At least two anchors required')
    # Stable ordering makes equal distances deterministic.
    indices = np.argsort(distances, axis=1, kind='stable')[:, :k + 1]
    near = np.take_along_axis(distances, indices, axis=1)
    numer = np.maximum(near[:, [-1]] - near[:, :k], 0)
    denom = numer.sum(1, keepdims=True)
    weights = np.divide(numer, denom, out=np.full_like(numer, 1 / k), where=denom > 1e-24)
    b = np.zeros_like(distances)
    np.put_along_axis(b, indices[:, :k], weights, axis=1)
    return b

def graph_statistics(b):
    row_degree = b.sum(1)
    s0 = b.T @ (b / np.maximum(row_degree[:, None], 1e-300))
    return s0, s0.sum(1)

def subtract_graph(s0, deleted_b):
    # Each contribution is stored factorised as b_i and r_i, avoiding n*m*m memory.
    ds, _ = graph_statistics(deleted_b)
    updated = (s0 - ds)
    updated = (updated + updated.T) / 2
    return updated, updated.sum(1)

class MVAnchor:
    def __init__(self, n_clusters, seed=0, max_anchors=200, neighbors=5):
        self.n_clusters, self.seed = n_clusters, seed
        self.max_anchors, self.neighbors = max_anchors, neighbors

    def fit(self, views, init_anchors=None):
        n = len(views[0])
        m = min(self.max_anchors, n // 5)
        if m < self.n_clusters or m < 2:
            raise ValueError('Not enough samples/anchors for the requested clusters')
        self.anchors_, self.b_views_ = [], []
        for v, x in enumerate(views):
            initial = 'k-means++' if init_anchors is None else init_anchors[v][:m]
            anchors = KMeans(n_clusters=m, random_state=self.seed + v, n_init=1,
                             init=initial, max_iter=300, algorithm='lloyd').fit(x).cluster_centers_
            self.anchors_.append(anchors)
            self.b_views_.append(affinity(x, anchors, self.neighbors))
        self.weights_ = np.full(len(views), 1 / len(views))
        self.b_ = sum(w * b for w, b in zip(self.weights_, self.b_views_))
        self.row_degree_ = self.b_.sum(1)
        self.s0_, self.degree_ = graph_statistics(self.b_)
        return self.spectral()

    def spectral(self):
        m = len(self.s0_)
        inv = 1 / np.sqrt(np.maximum(self.degree_, 1e-15))
        norm = self.s0_ * inv[:, None] * inv[None, :]
        _, vectors = eigh((norm + norm.T) / 2, subset_by_index=(m - self.n_clusters, m - 1))
        # Largest normalised-adjacency eigenvectors = smallest normalised-Laplacian.
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-15)
        self.embedding_ = vectors
        self.anchor_labels_ = KMeans(n_clusters=self.n_clusters, random_state=self.seed,
                                    n_init=10, max_iter=300).fit_predict(vectors)
        self.u_ = self.vote(self.b_)
        self.labels_ = self.u_.argmax(1)
        return self

    def vote(self, b):
        votes = b @ np.eye(self.n_clusters)[self.anchor_labels_]
        return votes / np.maximum(votes.sum(1, keepdims=True), 1e-300)

    def query_graph(self, views):
        return sum(w * affinity(x, anchors, self.neighbors)
                   for w, x, anchors in zip(self.weights_, views, self.anchors_))

    def predict_membership(self, views):
        return self.vote(self.query_graph(views))

    def attack_features(self, views):
        b = self.query_graph(views)
        d = sum(w * cdist(x, anchors, 'sqeuclidean').min(1)
                for w, x, anchors in zip(self.weights_, views, self.anchors_))
        # The requested affinity-sum feature is constant by graph construction.
        return np.column_stack((self.vote(b).max(1), np.sqrt(d), b.sum(1)))
