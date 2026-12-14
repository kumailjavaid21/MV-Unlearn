import numpy as np
from mvunlearn.v3.protocol import split, PublicPreprocessor
from mvunlearn.v3.graph import GraphModel
from mvunlearn.v2.lira import Calibration,shadow_membership,attack_metrics

def test_split_disjoint_seeded():
    p,t,n=split(1000,9)
    assert (len(p),len(t),len(n))==(200,600,200)
    assert len(set(p)&set(t))==len(set(t)&set(n))==len(set(p)&set(n))==0
    assert len(set(np.r_[p,t,n]))==1000
    for a,b in zip((p,t,n),split(1000,9)): np.testing.assert_array_equal(a,b)

def test_public_preprocessing_never_fits_private_rows():
    rng=np.random.default_rng(17); public=[rng.normal(size=(80,70))]
    prep=PublicPreprocessor(3).fit(public)
    mean=prep.transformer_.transforms_[0][0].mean_.copy(); radius=prep.radii_.copy()
    transformed=prep.transform([np.ones((150,70))*1e5])
    assert prep.n_fit_rows_==80
    np.testing.assert_array_equal(mean,prep.transformer_.transforms_[0][0].mean_)
    np.testing.assert_array_equal(radius,prep.radii_)
    assert np.linalg.norm(transformed[0],axis=1).max()<=radius[0]+1e-10

def test_public_no_memorisation_both_attacks_at_chance():
    rng=np.random.default_rng(31)
    def draw(n): return [rng.normal(size=(n,3))]
    public=draw(100); anchors=[public[0][np.arange(0,100,10)]]
    training=draw(180); targets=draw(600)
    target=GraphModel(3,7,anchors).fit(training)
    masks=shadow_membership(600,16,8); statistics=[]
    for j,inside in enumerate(masks):
        model=GraphModel(3,100+j,anchors).fit([x[inside] for x in targets])
        statistics.append(model.full_features(targets))
    statistics=np.stack(statistics); target_features=target.full_features(targets)
    permutation=np.random.default_rng(32).permutation(600)
    for columns in ([0],[0,1,2,3]):
        cal=Calibration(statistics[:,:,columns],masks)
        scores=cal.score(target_features[:,columns],np.arange(600))
        result=attack_metrics(scores[permutation],300)
        assert .4<=result['lira_auc']<=.6,result

def test_full_output_statistics_and_released_only_model(toy):
    from scipy.spatial.distance import cdist
    anchors=[x[::6] for x in toy];model=GraphModel(3,19,anchors).fit(toy)
    values=model.full_features(toy);expected=[]
    for x,a in zip(toy,anchors):
        d=np.sort(cdist(x,a),axis=1)
        expected.append(np.log(np.maximum(d[:,[0,5]],1e-12)))
    np.testing.assert_allclose(values[:,:2],np.mean(expected,axis=0))
    release=model.released()
    assert not hasattr(release,'cross_') and not hasattr(release,'anchor_state_')
    np.testing.assert_array_equal(values,release.full_features(toy))
    np.testing.assert_allclose(model.sample_embedding_,release.embed(release.query(toy)[0]),atol=1e-12)
