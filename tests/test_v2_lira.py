import numpy as np
from mvunlearn.v2.fuzzy import MVFCM
from mvunlearn.v2.lira import shadow_membership, Calibration, train_shadows, features, attack_metrics

def test_balanced_online_shadows():
    membership=shadow_membership(101,16,31)
    np.testing.assert_array_equal(membership.sum(0),8)
    assert set(membership.sum(1))=={50,51}
    np.testing.assert_array_equal(membership,shadow_membership(101,16,31))

def test_fixed_variance_is_pooled_and_point_means_separate():
    rng=np.random.default_rng(9); masks=shadow_membership(60,16,2)
    values=rng.normal(size=(16,60,2))+np.arange(60)[None,:,None]
    cal=Calibration(values,masks)
    assert all(v.shape==(2,) for v in cal.variances_)
    assert all(m.shape==(60,2) for m in cal.means_)
    for mask,mean in zip((masks,~masks),cal.means_):
        np.testing.assert_allclose(mean[0],values[mask[:,0],0].mean(0))

def test_never_trained_target_model_is_chance():
    rng=np.random.default_rng(77)
    def draw(n):
        groups=rng.integers(0,3,n)
        return [rng.normal(scale=.7,size=(n,3))+groups[:,None]*4]
    training=draw(240); targets=draw(800)
    model=MVFCM(3,seed=31,m=1.3).fit(training)
    calibration,_,_=train_shadows(model,targets,16,32)
    scores=calibration.score(features(model,targets),np.arange(800))
    order=np.random.default_rng(78).permutation(800)
    result=attack_metrics(scores[order],400)
    assert .4<=result['lira_auc']<=.6, result
    assert 0<=result['tpr_at_1fpr']<=result['tpr_at_5fpr']<=1
