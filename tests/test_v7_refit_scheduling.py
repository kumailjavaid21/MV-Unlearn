import numpy as np
import pytest
from mvunlearn.v6.factory import build,Spec
from mvunlearn.v7 import references
from mvunlearn.v7.baselines import refit_input


@pytest.mark.parametrize('method',['MATCHED-RETRAIN','FRESH-RETRAIN'])
def test_blocked_refits_equal_sequential_cumulative_refits(monkeypatch,tmp_path,method):
    random=np.random.default_rng(721)
    views=[random.normal(size=(24,3)),random.normal(size=(24,4))]
    ctx=dict(dataset='Handwritten',identifier='v7_refit_test',seed=907,prep='PUBLIC',n_clusters=2,n_init=3,train=views,train_ids=np.arange(24),directory=str(tmp_path))
    base=build(ctx,views,Spec('NONPRIVATE','PUBLIC',20),('test',),m=6)
    monkeypatch.setattr(references,'frozen_graph',lambda *args:(base,'synthetic reference'))
    original=references.Reference(ctx,method);running=original;order=np.array([0,6,18])
    for prior,index in enumerate(order):
        running=running.delete([int(index)])
        blocked=refit_input(original,order,prior).delete([int(index)])
        assert running.deleted_==blocked.deleted_ and running.requests_==blocked.requests_
        for a,b in zip(running.graph_.anchors_,blocked.graph_.anchors_):np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(running.graph_.s0_,blocked.graph_.s0_)
        np.testing.assert_array_equal(running.label(),blocked.label())
