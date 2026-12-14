import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import kmeans_plusplus
from ..models.mvfcm import MVFCM as BaseFCM, memberships, statistics, view_weights

class MVFCM(BaseFCM):
    def __init__(self, n_clusters, seed=0, m=1.3, max_iter=1000, tol=1e-5, objective_tol=1e-7):
        super().__init__(n_clusters, seed, m=m, tol=tol, max_iter=max_iter)
        self.objective_tol = objective_tol

    def fit(self, views, init_centres=None, init_u=None, init_weights=None, init_stats=None):
        w = np.full(len(views), 1 / len(views)) if init_weights is None else np.array(init_weights, float, copy=True)
        w /= w.sum()
        if init_centres is None and init_u is None:
            _, ids = kmeans_plusplus(np.concatenate(views, axis=1), self.n_clusters, random_state=self.seed)
            init_centres = [x[ids].copy() for x in views]
            self.initial_ids_ = [ids.copy() for _ in views]
        else:
            self.initial_ids_ = None
        self.initial_centres_ = [c.copy() for c in init_centres] if init_centres is not None else None
        if init_u is None:
            u = memberships(sum(wv ** self.p * cdist(x, cv, 'sqeuclidean')
                                for wv, x, cv in zip(w, views, init_centres)), self.m)
        else:
            u = np.array(init_u, copy=True)
        self.objective_history_, self.converged_ = [], False
        previous = None
        for iteration in range(self.max_iter):
            s, n = init_stats if iteration == 0 and init_stats is not None else statistics(views, u, self.m)
            centres = [sv / np.maximum(n[:, None], 1e-300) for sv in s]
            distances = [cdist(x, c, 'sqeuclidean') for x, c in zip(views, centres)]
            w = view_weights(np.array([np.sum(u ** self.m * d) for d in distances]), self.p)
            new_u = memberships(sum(wv ** self.p * d for wv, d in zip(w, distances)), self.m)
            objective = float(sum(wv ** self.p * np.sum(new_u ** self.m * d) for wv, d in zip(w, distances)))
            self.objective_history_.append(objective)
            delta = float(np.max(np.abs(new_u - u)))
            relative = abs(objective - previous) / max(abs(previous), 1e-300) if previous is not None else np.inf
            u, previous = new_u, objective
            if delta < self.tol or relative < self.objective_tol:
                self.converged_ = True
                break
        self.u_, self.weights_, self.n_iter_ = u, w, iteration + 1
        self.s_, self.n_ = statistics(views, u, self.m)
        self.centres_ = [sv / np.maximum(self.n_[:, None], 1e-300) for sv in self.s_]
        self.labels_ = u.argmax(1)
        self.objective_ = float(np.sum(u ** self.m * self.distances(views)))
        return self

def health(model):
    counts = np.bincount(model.labels_, minlength=model.n_clusters)
    return int(np.sum(counts >= .01 * len(model.labels_))), float(model.u_.max(1).mean())

def select_fuzzifier(views, n_clusters, seed, record=None):
    candidates = []
    for m in (2., 1.5, 1.3, 1.2, 1.1, 1.05):
        model = MVFCM(n_clusters, seed, m=m).fit(views)
        effective, confidence = health(model)
        candidates.append(dict(chosen_m=m, effective_clusters=effective, max_membership=confidence,
                               converged=model.converged_, n_iter=model.n_iter_, final_objective=model.objective_))
        if record:
            record(model, 'fuzzifier_candidate', m)
        if confidence > 1.5 / n_clusters and effective == n_clusters:
            return model, candidates, True
    return model, candidates, False
