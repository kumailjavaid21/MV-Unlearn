import numpy as np
from mvunlearn.v2.preprocess import Preprocessor
from mvunlearn.v2.fuzzy import MVFCM, health, select_fuzzifier
from mvunlearn.v2.anchor import MVAnchor

def test_preprocessing_train_only():
    rng = np.random.default_rng(4)
    x = [rng.normal(size=(80, 70)), rng.normal(size=(80, 10))]
    p = Preprocessor(2).fit(x)
    z = p.transform(x)
    assert [a.shape[1] for a in z] == [50, 10]
    before = p.transforms_[0][0].mean_.copy()
    p.transform([a + 100 for a in x])
    np.testing.assert_array_equal(before, p.transforms_[0][0].mean_)

def test_fuzzy_health_and_objective(toy):
    model, candidates, healthy = select_fuzzifier(toy, 3, 6)
    assert healthy and health(model)[0] == 3 and model.converged_
    assert model.m == 2.
    assert np.isfinite(model.objective_) and model.n_iter_ <= 1000
    np.testing.assert_allclose(model.u_.sum(1), 1)

def test_anchor_initialisation_and_statistics(toy):
    a = MVAnchor(3, seed=4, n_anchors=6).fit(toy)
    b = MVAnchor(3, seed=4, n_anchors=6).fit(toy, init_centres=a.initial_centres_, align=False)
    for x, ca, cb, sums, counts in zip(toy, a.anchors_, b.anchors_, a.sums_, a.counts_):
        np.testing.assert_allclose(ca, cb, atol=1e-12)
        np.testing.assert_allclose(sums.sum(0), x.sum(0))
        assert counts.sum() == len(x)
    np.testing.assert_array_equal(a.labels_, b.labels_)
    assert a.converged_ and np.isclose(a.weights_.sum(), 1)
