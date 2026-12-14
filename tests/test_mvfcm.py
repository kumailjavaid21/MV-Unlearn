import numpy as np
from mvunlearn.models.mvfcm import MVFCM, memberships, statistics

def test_fit(toy):
    a, b = MVFCM(3, seed=7).fit(toy), MVFCM(3, seed=7).fit(toy)
    np.testing.assert_array_equal(a.labels_, b.labels_)
    np.testing.assert_allclose(a.u_.sum(1), 1)
    assert np.all(a.u_ >= 0) and np.isclose(a.weights_.sum(), 1)
    assert np.all(np.diff(a.objective_history_) <= 1e-8)
    assert len(np.unique(a.labels_)) == 3
    s, n = statistics(toy, a.u_)
    for actual, expected in zip(s, a.s_):
        np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(n, a.n_)

def test_zero_distances():
    np.testing.assert_allclose(memberships([[0, 0, 1], [1, 4, 4]]), [[.5, .5, 0], [2/3, 1/6, 1/6]])
