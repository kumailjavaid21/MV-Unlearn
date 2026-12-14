import numpy as np
import pytest
from mvunlearn.models.mvanchor import MVAnchor, affinity, graph_statistics, subtract_graph
from mvunlearn.unlearn.anchor import unlearn_anchor

def test_adaptive_neighbors(toy):
    b = affinity(toy[0], toy[0][::5])
    np.testing.assert_allclose(b.sum(1), 1)
    assert np.all(b >= 0) and np.all((b > 0).sum(1) <= 5)
    tied = affinity(np.zeros((3, 2)), np.zeros((8, 2)))
    np.testing.assert_allclose(tied.sum(1), 1)
    np.testing.assert_allclose(tied[:, :5], .2)

@pytest.mark.parametrize('method', ['RETRAIN', 'NO-UNLEARN', 'WARM-START', 'GRAPH-DOWNDATE'])
def test_zero_deletion(toy, method):
    model = MVAnchor(3, seed=8).fit(toy)
    updated = unlearn_anchor(model, toy, method=method)
    np.testing.assert_array_equal(updated.labels_, model.labels_)

def test_graph_downdate(toy):
    model = MVAnchor(3, seed=7).fit(toy)
    deleted = np.arange(0, 72, 7)
    keep = np.ones(72, bool)
    keep[deleted] = False
    s, degree = subtract_graph(model.s0_, model.b_[deleted])
    expected, expected_degree = graph_statistics(model.b_[keep])
    assert np.max(np.abs(s - expected)) < 1e-8
    assert np.max(np.abs(degree - expected_degree)) < 1e-8
    updated = unlearn_anchor(model, toy, deleted, method='GRAPH-DOWNDATE')
    np.testing.assert_allclose(updated.s0_, expected, atol=1e-8)
    np.testing.assert_allclose(updated.u_.sum(1), 1)
    np.testing.assert_array_equal(model.b_.shape, (72, 14))

def test_nonunit_row_degrees():
    b = np.random.default_rng(9).uniform(size=(20, 6))
    s, _ = graph_statistics(b)
    actual, d = subtract_graph(s, b[:7])
    expected, ed = graph_statistics(b[7:])
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    np.testing.assert_allclose(d, ed, atol=1e-12)

def test_view_downdate(toy):
    model = MVAnchor(3, seed=1).fit(toy)
    updated = unlearn_anchor(model, toy, drop_view=0, method='GRAPH-DOWNDATE')
    s, _ = graph_statistics(model.b_views_[1])
    np.testing.assert_allclose(updated.s0_, s, atol=1e-12)
    assert len(updated.anchors_) == 1
