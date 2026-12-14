import numpy as np
import pytest
from scipy.io import savemat
from mvunlearn.v4.protocol import read_external,split,anchor_count
from mvunlearn.v4.attacks import select_from_shadows
from mvunlearn.v2.lira import shadow_membership
from mvunlearn.v4.mvag import GraphModel
from mvunlearn.v4.protocol import Preprocessor
from scipy import sparse

def test_external_shape_checks(tmp_path):
    cells=np.empty((5,1),object)
    for v in range(5):cells[v,0]=np.ones((12,2))
    path=tmp_path/'Reuters.mat';savemat(path,{'X':cells,'Y':np.arange(12)%6})
    with pytest.raises(ValueError,match='Expected N/V/classes'):read_external(path,'Reuters')
    # Validate the specified shape without allocating real per-language vocabularies.
    for v in range(5):cells[v,0]=np.ones((18758,1))
    savemat(path,{'X':cells,'Y':np.arange(18758)%6})
    xs,y=read_external(path,'Reuters');assert len(xs)==5 and len(y)==18758

def test_loso_selection_is_shadow_only():
    rng=np.random.default_rng(29);masks=shadow_membership(300,8,30)
    statistics=rng.normal(size=(8,300,4));statistics[:,:,0]+=masks*3
    result=select_from_shadows(statistics,masks)
    assert set(result)=={'selected_attack','loso_auc_anchor','loso_auc_full'}
    assert result['loso_auc_anchor']>.9
    # The API accepts no target model or target membership argument.
    with pytest.raises(TypeError):select_from_shadows(statistics,masks,target_membership=np.ones(300))

def test_three_restart_public_exactness(toy):
    anchors=[x[::6] for x in toy];original=GraphModel(3,7,anchors).fit(toy)
    deleted=np.array([2,14,46]);keep=np.ones(72,bool);keep[deleted]=False
    result=original.row_delete(deleted);cold=GraphModel(3,7,anchors).fit([x[keep] for x in toy])
    assert result.spectral_n_init==3
    np.testing.assert_array_equal(result.labels_,cold.labels_)
    assert np.max(abs(result.s0_-cold.s0_))<1e-8

def test_nested_public_fraction_and_shift():
    y=np.arange(1000)%10
    a=split(y,3,.01);b=split(y,3,.2)
    assert set(a[0])<=set(b[0]);np.testing.assert_array_equal(a[2],b[2])
    p,t,n,classes=split(y,3,.2,True)
    assert len(classes)==7 and set(y[p])<=set(classes)
    assert not set(p)&set(t) and not set(p)&set(n)

def test_reuters_sparse_preprocessing_fits_public_only():
    rng=np.random.default_rng(311)
    public=[sparse.csr_array(rng.poisson(.4,size=(40,120)))]
    prep=Preprocessor(5,dim=16,text=True).fit(public)
    original_idf=prep.transforms[0][0].idf_.copy();original_radius=prep.radii.copy()
    private=[sparse.csc_array(rng.poisson(5.,size=(60,120)))]
    transformed=prep.transform(private)
    assert prep.n_fit_rows_==40 and transformed[0].shape==(60,16)
    assert np.isfinite(transformed[0]).all()
    assert np.linalg.norm(transformed[0],axis=1).max()<=original_radius[0]+1e-12
    np.testing.assert_array_equal(prep.transforms[0][0].idf_,original_idf)
    np.testing.assert_array_equal(prep.radii,original_radius)
