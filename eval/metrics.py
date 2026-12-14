import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

def cluster_alignment(labels, reference, n_clusters=None):
    labels, reference = np.asarray(labels, int), np.asarray(reference, int)
    c = n_clusters or int(max(labels.max(), reference.max()) + 1)
    counts = np.zeros((c, c), dtype=np.int64)
    np.add.at(counts, (labels, reference), 1)
    rows, cols = linear_sum_assignment(-counts)
    mapping = np.empty(c, int)
    mapping[rows] = cols
    return mapping, counts[rows, cols].sum() / len(labels)

def quality(labels, truth):
    return {'acc': cluster_alignment(labels, truth)[1],
            'nmi': normalized_mutual_info_score(truth, labels),
            'ari': adjusted_rand_score(truth, labels)}

def fidelity(model, reference, fuzzy=False):
    result = {'fidelity_ari': adjusted_rand_score(reference.labels_, model.labels_),
              'membership_error': np.nan, 'centre_shift': np.nan}
    if fuzzy:
        mapping, _ = cluster_alignment(model.labels_, reference.labels_, model.n_clusters)
        order = np.argsort(mapping)
        result['membership_error'] = np.linalg.norm(model.u_[:, order] - reference.u_) / np.sqrt(len(model.u_))
        # The caller removes the old, deleted view for NO-UNLEARN comparison.
        result['centre_shift'] = np.mean([np.linalg.norm(a[order] - b, axis=1).mean()
                                          for a, b in zip(model.centres_, reference.centres_)])
    return result
