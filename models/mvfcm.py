"""Weighted multi-view fuzzy c-means; sufficient statistics are exact for stored U."""
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import kmeans_plusplus

def memberships(distance, m=2.0):
    d = np.maximum(np.asarray(distance), 0)
    zeros = d <= 1e-24
    has_zero = zeros.any(axis=1)
    log_scores = -np.log(np.maximum(d, 1e-300)) / (m - 1)
    log_scores -= log_scores.max(axis=1, keepdims=True)
    u = np.exp(log_scores)
    u /= u.sum(axis=1, keepdims=True)
    u[has_zero] = zeros[has_zero] / zeros[has_zero].sum(axis=1, keepdims=True)
    return u

def statistics(views, u, m=2.0):
    um = u ** m
    return [um.T @ x for x in views], um.sum(axis=0)

def view_weights(losses, p=2.0):
    losses = np.maximum(losses, 0)
    zeros = losses <= 1e-24
    if zeros.any():
        return zeros / zeros.sum()
    log_w = -np.log(losses) / (p - 1)
    w = np.exp(log_w - log_w.max())
    return w / w.sum()

class MVFCM:
    def __init__(self, n_clusters, seed=0, m=2.0, p=2.0, tol=1e-6, max_iter=300):
        if m <= 1 or p <= 1 or n_clusters < 2 or max_iter < 1:
            raise ValueError('Need m,p > 1, at least two clusters, and max_iter >= 1')
        self.n_clusters, self.seed = n_clusters, seed
        self.m, self.p, self.tol, self.max_iter = m, p, tol, max_iter

    def fit(self, views, init_u=None, init_weights=None, init_stats=None):
        if not views or any(len(x) != len(views[0]) for x in views) or len(views[0]) < self.n_clusters:
            raise ValueError('Views must share a sample count >= n_clusters')
        w = np.full(len(views), 1 / len(views)) if init_weights is None else np.asarray(init_weights).copy()
        w /= w.sum()
        if init_u is None:
            _, indices = kmeans_plusplus(np.concatenate(views, axis=1), self.n_clusters, random_state=self.seed)
            d = sum(wv ** self.p * cdist(x, x[indices], 'sqeuclidean') for wv, x in zip(w, views))
            u = memberships(d, self.m)
        else:
            u = np.array(init_u, dtype=float, copy=True)
            if u.shape != (len(views[0]), self.n_clusters) or np.any(u < 0) or not np.allclose(u.sum(1), 1):
                raise ValueError('Invalid initial memberships')
        self.objective_history_ = []
        for iteration in range(self.max_iter):
            s, n = init_stats if iteration == 0 and init_stats is not None else statistics(views, u, self.m)
            centres = [sv / np.maximum(n[:, None], 1e-300) for sv in s]
            distances = [cdist(x, cv, 'sqeuclidean') for x, cv in zip(views, centres)]
            losses = np.array([np.sum(u ** self.m * dv) for dv in distances])
            w = view_weights(losses, self.p)
            new_u = memberships(sum(wv ** self.p * dv for wv, dv in zip(w, distances)), self.m)
            self.objective_history_.append(float(sum(wv ** self.p * np.sum(new_u ** self.m * dv)
                                                     for wv, dv in zip(w, distances))))
            delta = np.max(np.abs(new_u - u))
            u = new_u
            if delta < self.tol:
                break
        self.u_, self.weights_, self.n_iter_ = u, w, iteration + 1
        self.s_, self.n_ = statistics(views, u, self.m)
        self.centres_ = [sv / np.maximum(self.n_[:, None], 1e-300) for sv in self.s_]
        self.labels_ = u.argmax(axis=1)
        return self

    def distances(self, views):
        return sum(w ** self.p * cdist(x, c, 'sqeuclidean')
                   for w, x, c in zip(self.weights_, views, self.centres_))

    def predict_membership(self, views):
        return memberships(self.distances(views), self.m)

    def attack_features(self, views):
        d = self.distances(views)
        return np.column_stack((memberships(d, self.m).max(1), np.sqrt(d.min(1))))
