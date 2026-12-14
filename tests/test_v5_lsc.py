import numpy as np
from mvunlearn.v5.lsc import canonical_gram,LSCModel
from mvunlearn.v4.lsc import canonical_gram as previous,LSCModel as Previous

def test_compiled_gram_is_bit_identical_to_v4():
    rng=np.random.default_rng(48)
    for scale in (.03,150.):
        z=rng.normal(size=(80,19))*scale
        for a,b in zip(previous(z),canonical_gram(z)):np.testing.assert_array_equal(a,b)

def test_compiled_lsc_preserves_v4_and_cold_deletion(toy):
    anchors=[x[::6] for x in toy];old=Previous(3,17,anchors).fit(toy);model=LSCModel(3,17,anchors).fit(toy)
    np.testing.assert_array_equal(old.g_,model.g_);np.testing.assert_array_equal(old.labels_,model.labels_)
    deleted=np.array([0,9,30,60]);keep=np.ones(72,bool);keep[deleted]=False
    updated=model.row_delete(deleted);cold=LSCModel(3,17,anchors).fit([x[keep] for x in toy])
    np.testing.assert_array_equal(updated.g_,cold.g_);np.testing.assert_array_equal(updated.labels_,cold.labels_)
