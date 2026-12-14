import numpy as np
from mvunlearn.eval.mia import membership_attack

class Probe:
    def attack_features(self, views):
        return views[0]

def test_attack_reproducible_and_separable():
    rng = np.random.default_rng(1)
    deleted = [rng.normal(3, .1, (40, 2))]
    never = [rng.normal(-3, .1, (70, 2))]
    a = membership_attack(Probe(), deleted, never, 9)
    assert a == membership_attack(Probe(), deleted, never, 9)
    assert a == {'mia_auc': 1, 'mia_train_pairs': 20, 'mia_test_pairs': 20}

def test_tiny_attack():
    result = membership_attack(Probe(), [np.zeros((1, 2))], [np.zeros((10, 2))], 1)
    assert np.isnan(result['mia_auc'])
