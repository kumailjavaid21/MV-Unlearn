import pickle
import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from mvunlearn.v7 import private
from mvunlearn.v7.reservoir import Reservoir


def toy(multiple=2):
    random = np.random.default_rng(703)
    views = [random.normal(size=(24,3)), random.normal(size=(24,4))]
    ctx = dict(dataset='Handwritten', prep='DI', seed=903, n_clusters=2, n_init=3)
    return Reservoir(ctx, views, np.arange(24), 6, multiple, ('unit',multiple)).fit()


@pytest.mark.parametrize('multiple',[1,2,5,10])
def test_reservoir_stream_matches_cold_keys(multiple):
    model = toy(multiple)
    chosen = [int(model.reservoir_[0]), int(model.reservoir_[-1])]
    missing = [i for i in range(24) if i not in model.reservoir_set_]
    if missing:chosen.insert(0,missing[0])
    for index in chosen:
        changed = model.delete([index]);cold = changed.cold()
        np.testing.assert_array_equal(changed.reservoir_,cold.reservoir_)
        np.testing.assert_array_equal(changed.graph_.s0_,cold.graph_.s0_)
        np.testing.assert_array_equal(changed.label(),cold.label())
        model = changed
    changed = model.delete([i for i in range(24) if i not in model.deleted_][:3])
    cold = changed.cold()
    np.testing.assert_array_equal(changed.graph_.s0_,cold.graph_.s0_)
    np.testing.assert_array_equal(changed.label(),cold.label())


def test_r_equals_m_anchor_points_and_private_release(monkeypatch):
    model = toy(1)
    for x,a in zip(model.views_,model.graph_.anchors_):
        left,right=linear_sum_assignment(cdist(x[model.reservoir_],a))
        np.testing.assert_allclose(x[model.reservoir_][left],a[right],atol=1e-14,rtol=0)
    model.label();released=model.released()
    assert not any(key in released.__dict__ for key in ('bank','keys','reservoir_','reservoir_set_'))
    values=model.bank.values(np.arange(24))
    assert values.tobytes() not in pickle.dumps(model.bank)
    assert values.tobytes() not in pickle.dumps(released)
    def forbidden(*args):raise AssertionError('Scoring attempted to read keys')
    monkeypatch.setattr(private,'_read_keys',forbidden)
    assert model.full_features([x[:3] for x in model.views_]).shape==(3,4)


def test_reservoir_miss_dispatch_paths_equal():
    model=toy(1);index=next(i for i in range(24) if i not in model.reservoir_set_)
    incremental=model.delete([index],mode='incremental');rebuild=model.delete([index],mode='rebuild')
    np.testing.assert_array_equal(incremental.graph_.s0_,rebuild.graph_.s0_)
    np.testing.assert_array_equal(incremental.label(),rebuild.label())
