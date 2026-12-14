import numpy as np
import pytest

from mvunlearn.v7.ginart_adapters import QLearner,DCLearner,GinartPipeline,balance,quantize,kpp,paper_epsilon,paper_width


def test_q_certifies_stable_geometry_and_removes_actual_row():
    x=np.r_[np.linspace(-.1,.1,10),10+np.linspace(-.1,.1,10)][:,None]
    original=QLearner(x,np.arange(20),2,('q_unit_stable',),20,epsilon_factor=8,initial=np.array([[0.],[10.]]),phases=np.zeros((10,1))).fit()
    changed=original.delete([0]);cold=QLearner(x,np.arange(20),2,('q_unit_stable',),20,epsilon_factor=8,initial=np.array([[0.],[10.]]),phases=np.zeros((10,1)))
    cold.deleted={0};cold.fit()
    assert not changed.retrained_ and changed.n==19 and changed.deleted=={0}
    np.testing.assert_array_equal(changed.centres_,cold.centres_)
    np.testing.assert_allclose(changed.layers_[0]['sums'],cold.layers_[0]['sums'],atol=1e-12)


@pytest.mark.parametrize('kind',['Q','DC'])
def test_ginart_pipeline_cold_key_equality(kind):
    random=np.random.default_rng(917);views=[random.normal(size=(70,3)),random.normal(size=(70,4))]
    ctx=dict(dataset='Handwritten',seed=97,n_clusters=2,n_init=3,prep='PUBLIC',train=views,train_ids=np.arange(70))
    model=GinartPipeline(ctx,kind,parameter='default')
    # Real protocol caps m at floor(n/5), so m=14 in this unit case.
    for request in [0,13,26]:
        model=model.delete([request]);cold=model.cold()
        for a,b in zip(model.graph_.anchors_,cold.graph_.anchors_):np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(model.graph_.s0_,cold.graph_.s0_)
        np.testing.assert_array_equal(model.label(),cold.label())
    changed=model.delete([2,4,6]);cold=changed.cold()
    np.testing.assert_array_equal(changed.graph_.s0_,cold.graph_.s0_)
    np.testing.assert_array_equal(changed.label(),cold.label())


def test_private_race_kpp_and_small_leaf_width():
    x=np.ones((20,2));centres,ids=kpp(x,np.arange(20),6,('constant_unit',),20)
    assert len(set(ids))==6 and np.isfinite(centres).all()
    learner=DCLearner(np.arange(40,dtype=float).reshape(20,2),np.arange(20),6,('dc_small_unit',),20,width=32).fit()
    assert learner.width_<=2 and learner.counts_.min()>=6
    assert learner.centres_.shape==(6,2) and learner.leaf_cap_count_==0


def test_balance_and_paper_heuristics():
    actual=balance(np.array([[6.],[10.]]),np.array([1,5]),np.array([[4.],[2.]]),10,2,.4)
    np.testing.assert_array_equal(actual,np.array([[5.],[2.]]))
    assert paper_epsilon(6000,200,50)==.25
    assert paper_width(6000)==16
    np.testing.assert_array_equal(quantize(np.array([[.31]]),.5,np.array([.1])),np.array([[.55]]))
