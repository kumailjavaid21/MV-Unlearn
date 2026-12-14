import numpy as np
from mvunlearn.v4.factory import Spec,build,matched,update
from mvunlearn.v4.protocol import anchor_count

def test_public_factory_freezes_anchors_and_comparison_seed(toy,tmp_path):
    ctx=dict(directory=str(tmp_path),identifier='unit',seed=5,n_clusters=3,n_init=1,train=toy,public=toy,
        radii=np.array([10.,10.]))
    original=build(ctx,toy,Spec('PUBLIC'),'target',fit_seed=11)
    deleted=np.array([0,7,50]);keep=np.ones(len(toy[0]),bool);keep[deleted]=False
    row=update(ctx,original,toy,deleted,'ROW-DELETE','delete')
    fresh=build(ctx,[x[keep] for x in toy],Spec('PUBLIC'),'fresh',fit_seed=99)
    assert original.seed==fresh.seed
    for a,b in zip(original.anchors_,fresh.anchors_):np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(row.labels_,fresh.labels_)
    assert np.max(abs(row.s0_-fresh.s0_))<1e-8
    floor=build(ctx,[x[keep] for x in toy],Spec('PUBLIC'),'floor',fit_seed=101,spectral_seed=123)
    assert floor.seed==123

def test_scarce_public_cap_can_be_infeasible():
    ctx=dict(n_clusters=100,train=[np.zeros((8532,1))],public=[np.zeros((108,1))])
    assert anchor_count(ctx,'PUBLIC')==(54,'public_floor_n_over_2')
    assert anchor_count(ctx,'DP-REFINE')==(54,'public_floor_n_over_2')
    assert anchor_count(ctx,'NONPRIVATE')==(500,'5c')
