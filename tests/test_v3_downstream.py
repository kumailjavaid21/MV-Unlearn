import numpy as np
from sklearn.metrics import adjusted_rand_score
from mvunlearn.v3.graph import GraphModel

def test_row_delete_equals_exact_reconstruction(toy):
    anchors=[x[np.arange(0,72,6)].copy() for x in toy]
    original=GraphModel(3,13,anchors).fit(toy)
    deleted=np.array([1,7,28,50,62]); keep=np.ones(72,bool); keep[deleted]=False
    updated=original.row_delete(deleted)
    cold=GraphModel(3,13,anchors).fit([x[keep] for x in toy])
    assert np.max(np.abs(updated.s0_-cold.s0_))<1e-8
    assert np.max(np.abs(updated.weights_-cold.weights_))<1e-6
    assert adjusted_rand_score(updated.labels_,cold.labels_)==1
    direct=(updated.b_.T@updated.b_).toarray()
    assert np.max(np.abs(updated.s0_-direct))<1e-8

def test_public_row_delete_identical_labels_and_s0():
    rng=np.random.default_rng(34)
    public=[rng.normal(size=(90,d)) for d in (3,4,5)]
    train=[rng.normal(size=(120,d)) for d in (3,4,5)]
    anchors=[x[::6] for x in public]
    original=GraphModel(3,35,anchors).fit(train)
    deleted=np.arange(0,120,11); keep=np.ones(120,bool); keep[deleted]=False
    updated=original.row_delete(deleted)
    cold=GraphModel(3,35,anchors).fit([x[keep] for x in train])
    np.testing.assert_array_equal(updated.labels_,cold.labels_)
    assert np.max(np.abs(updated.s0_-cold.s0_))<1e-8
    assert np.max(np.abs(updated.weights_-cold.weights_))<1e-6

def test_sequential_row_delete_is_exact(toy):
    anchors=[x[::6] for x in toy]; original=GraphModel(3,42,anchors).fit(toy)
    after=original.row_delete([0]).row_delete([0]).row_delete([0])
    cold=GraphModel(3,42,anchors).fit([x[3:] for x in toy])
    assert np.max(np.abs(after.s0_-cold.s0_))<1e-8
    np.testing.assert_array_equal(after.labels_,cold.labels_)

def test_real_public_degenerate_spectrum_regression():
    import pickle
    import pytest
    from mvunlearn.v3.protocol import OUTPUT
    from mvunlearn.v3.anchors import public_seed
    directory=OUTPUT/'jobs/BBCSport_3'
    if not (directory/'target_PUBLIC.pkl').exists():pytest.skip('Optional real-data regression fixture absent')
    with (directory/'context.pkl').open('rb') as f:ctx=pickle.load(f)
    with (directory/'target_PUBLIC.pkl').open('rb') as f:old=pickle.load(f)
    original=GraphModel(ctx['n_clusters'],old.seed,old.anchors_).fit(ctx['train'])
    n=len(ctx['train'][0]); deleted=np.random.default_rng(public_seed(3,'deletion')).permutation(n)[:round(.05*n)]
    keep=np.ones(n,bool);keep[deleted]=False
    result=original.row_delete(deleted)
    cold=GraphModel(ctx['n_clusters'],old.seed,old.anchors_).fit([x[keep] for x in ctx['train']])
    np.testing.assert_array_equal(result.labels_,cold.labels_)
    np.testing.assert_array_equal(result.s0_,cold.s0_)
