import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score
from mvunlearn.models.mvfcm import MVFCM, statistics
from mvunlearn.unlearn.fuzzy import unlearn_fuzzy, subtract_statistics

@pytest.mark.parametrize('method', ['RETRAIN', 'NO-UNLEARN', 'WARM-START', 'STAT-DOWNDATE'])
def test_zero_deletion(toy, method):
    model = MVFCM(3, seed=9).fit(toy)
    updated = unlearn_fuzzy(model, toy, method=method)
    np.testing.assert_array_equal(updated.labels_, model.labels_)
    np.testing.assert_array_equal(updated.u_, model.u_)

def test_statistics_and_long_update(toy):
    model = MVFCM(3, seed=2).fit(toy)
    deleted = np.arange(0, 72, 6)
    keep = np.ones(72, bool)
    keep[deleted] = False
    actual_s, actual_n = subtract_statistics(model, [x[deleted] for x in toy], model.u_[deleted])
    expected_s, expected_n = statistics([x[keep] for x in toy], model.u_[keep])
    assert max(np.max(np.abs(a - b)) for a, b in zip(actual_s, expected_s)) < 1e-8
    assert np.max(np.abs(actual_n - expected_n)) < 1e-8
    warm = MVFCM(3, seed=2).fit([x[keep] for x in toy], init_u=model.u_[keep], init_weights=model.weights_)
    stat = unlearn_fuzzy(model, toy, deleted, method='STAT-DOWNDATE', budget=300)
    assert adjusted_rand_score(warm.labels_, stat.labels_) >= .999
    np.testing.assert_allclose(warm.u_, stat.u_, atol=1e-8)

def test_view_deletion(toy):
    model = MVFCM(3, seed=2).fit(toy)
    updated = unlearn_fuzzy(model, toy, drop_view=0, method='STAT-DOWNDATE')
    assert len(updated.centres_) == 1
    assert updated.weights_[0] == 1
