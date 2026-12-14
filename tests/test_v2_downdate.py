import numpy as np
from scipy.spatial.distance import cdist
from mvunlearn.v2.anchor import MVAnchor
from mvunlearn.v2.references import matched
from mvunlearn.v2.downdate import anchor_update, refine
from mvunlearn.models.mvanchor import graph_statistics

def test_long_anchor_downdate_matches_matched_no_ties():
    rng=np.random.default_rng(21)
    groups=np.repeat(np.arange(6),30)
    x=[rng.normal(scale=.1,size=(180,4))+np.eye(6,4)[groups]*10+groups[:,None]*8]
    original=MVAnchor(3,seed=11,n_anchors=6).fit(x)
    deleted=np.arange(0,180,30)+7
    updated=anchor_update(original,x,deleted,method='ANCHOR-DOWNDATE',budget=1000)
    reference=matched(original,x,deleted)
    assert updated.anchor_converged_
    np.testing.assert_allclose(updated.anchors_[0],reference.anchors_[0],atol=1e-6,rtol=0)

def test_s0_after_anchor_update_equals_rebuild(toy):
    original=MVAnchor(3,seed=4,n_anchors=8).fit(toy)
    updated=anchor_update(original,toy,deleted=np.arange(0,72,9),budget=3)
    expected,_=graph_statistics(updated.b_)
    assert np.max(np.abs(updated.s0_-expected))<1e-8
    assert 0<=updated.n_rechecked_<=64

def test_sparse_row_recomputation_is_exact(toy):
    from mvunlearn.models.mvanchor import affinity
    original=MVAnchor(3,seed=4,n_anchors=8).fit(toy)
    deleted=np.array([1,9,30]); keep=np.ones(72,bool); keep[deleted]=False
    updated=anchor_update(original,toy,deleted,budget=1)
    for x,centres,b in zip(toy,updated.anchors_,updated.b_views_):
        np.testing.assert_allclose(b,affinity(x[keep],centres),atol=1e-12)

def test_bound_refinement_agrees_with_full_lloyd():
    from mvunlearn.v2.anchor import nearest_state, hard_statistics
    rng=np.random.default_rng(44); x=rng.normal(size=(120,3))
    centres=x[[0,30,60,90]].copy()
    labels,bounds,_,_=nearest_state(x,centres)
    sums,counts=hard_statistics(x,labels,4)
    result=refine(x,centres,labels,bounds,sums.copy(),counts.copy(),1000)
    expected=centres.copy()
    for _ in range(1000):
        label=cdist(x,expected).argmin(1)
        s,n=hard_statistics(x,label,4)
        new=s/n[:,None]
        if np.max(abs(new-expected))<1e-12: break
        expected=new
    np.testing.assert_allclose(result[0],new,atol=1e-10)
