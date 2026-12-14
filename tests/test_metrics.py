from types import SimpleNamespace
import numpy as np
from mvunlearn.eval.metrics import quality, fidelity

def test_label_permutations():
    labels = np.array([0, 0, 1, 1, 2, 2])
    pred = (labels + 1) % 3
    assert quality(pred, labels) == {'acc': 1, 'nmi': 1, 'ari': 1}
    a = SimpleNamespace(labels_=labels, u_=np.eye(3)[labels], centres_=[np.arange(6).reshape(3, 2)], n_clusters=3)
    b = SimpleNamespace(labels_=pred, u_=a.u_[:, [2, 0, 1]], centres_=[a.centres_[0][[2, 0, 1]]], n_clusters=3)
    f = fidelity(b, a, fuzzy=True)
    assert f['fidelity_ari'] == 1 and f['membership_error'] == 0 and f['centre_shift'] == 0
