import numpy as np
from mvunlearn.v2.lira import Calibration, shadow_membership, attack_metrics
from mvunlearn.v2.experiment import controls

def test_likelihood_ratio_orientation():
    rng=np.random.default_rng(22); membership=shadow_membership(200,16,9)
    values=rng.normal(0,.2,(16,200,1))+np.where(membership[:,:,None],0,3)
    calibration=Calibration(values,membership)
    target=np.r_[np.zeros(100),np.full(100,3)][:,None]
    result=attack_metrics(calibration.score(target,np.arange(200)),100)
    assert result['lira_auc']==1 and result['tpr_at_1fpr']==1

def test_adversarial_controls_use_same_ambiguity_rule():
    class Model:
        def predict_membership(self,views): return views[0]
    u=np.array([[.9,.1],[.51,.49],[.6,.4],[.5,.5]])
    np.testing.assert_array_equal(controls(Model(),[u],2,'sample_adversarial',4),[3,1])
