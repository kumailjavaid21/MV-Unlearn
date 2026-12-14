import numpy as np
from mvunlearn.v4.lsc import LSCModel,canonical_gram,subtract_gram,materialise

def test_lsc_delete_exact_rebuild(toy):
    anchors=[x[::6] for x in toy];model=LSCModel(3,17,anchors).fit(toy)
    deleted=np.array([0,9,30,60]);keep=np.ones(72,bool);keep[deleted]=False
    updated=model.row_delete(deleted);cold=LSCModel(3,17,anchors).fit([x[keep] for x in toy])
    np.testing.assert_array_equal(updated.labels_,cold.labels_)
    assert np.max(abs(updated.g_-cold.g_))<1e-8
    assert np.max(abs(updated.g_-updated.z_.T@updated.z_))<1e-8

def test_signed_limb_statistics_are_associative():
    # Each product fits one int64, while the diagonal sum exceeds int64.
    z=np.random.default_rng(8).normal(size=(80,9))*150
    h,l=canonical_gram(z);dh,dl=canonical_gram(z[:7]);h,l=subtract_gram(h,l,dh,dl)
    eh,el=canonical_gram(z[7:])
    np.testing.assert_array_equal(h,eh);np.testing.assert_array_equal(l,el)
    np.testing.assert_array_equal(materialise(h,l,9),materialise(eh,el,9))

def test_lsc_coding_is_batch_independent(toy):
    model=LSCModel(3,18,[x[::6] for x in toy],alpha=.1).fit(toy)
    all_z,_=model.encode(toy);part,_=model.encode([x[[0,4,19]] for x in toy])
    np.testing.assert_array_equal(part,all_z[[0,4,19]])
