import numpy as np
import pytest
from mvunlearn.v2.fuzzy import MVFCM
from mvunlearn.v2.anchor import MVAnchor
from mvunlearn.v2.references import matched, initialisation, noise_floor

@pytest.mark.parametrize('kind',[MVFCM,MVAnchor])
def test_matched_no_deletion_really_refits(toy,kind):
    original=kind(3,seed=5).fit(toy)
    result=matched(original,toy)
    assert result is not original
    np.testing.assert_array_equal(result.labels_,original.labels_)
    centres='centres_' if kind is MVFCM else 'anchors_'
    for a,b in zip(getattr(result,centres),getattr(original,centres)):
        np.testing.assert_allclose(a,b,atol=1e-12)

def test_deleted_initial_sample_replacement(toy):
    original=MVFCM(3,seed=7).fit(toy)
    deleted=[original.initial_ids_[0][0]]
    starts=initialisation(original,toy,deleted)
    for v,start in enumerate(starts):
        expected=np.delete(toy[v],deleted,axis=0)
        assert np.min(np.linalg.norm(expected-start[0],axis=1))==0

def test_noise_floor_has_five_independent_seeds(toy):
    original=MVFCM(3,seed=7).fit(toy)
    seen=[]
    floor=noise_floor(original,toy,[101,102,103,104,105],lambda m,r,**kw:seen.append(m.seed))
    assert seen==[101,102,103,104,105] and -1<=floor<=1
