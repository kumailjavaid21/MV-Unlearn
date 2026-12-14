"""Balanced, label-free attack with disjoint train/test pairs."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def membership_attack(model, deleted_views, never_views, seed):
    n = min(len(deleted_views[0]), len(never_views[0]))
    if n < 2:
        return {'mia_auc': np.nan, 'mia_train_pairs': 0, 'mia_test_pairs': 0}
    rng = np.random.default_rng(seed)
    pos = rng.choice(len(deleted_views[0]), n, replace=False)
    neg = rng.choice(len(never_views[0]), n, replace=False)
    positive = model.attack_features([x[pos] for x in deleted_views])
    negative = model.attack_features([x[neg] for x in never_views])
    pairs = rng.permutation(n)
    half = n // 2
    train, test = pairs[:half], pairs[half:]
    xtrain = np.concatenate((positive[train], negative[train]))
    xtest = np.concatenate((positive[test], negative[test]))
    ytrain = np.repeat([1, 0], len(train))
    ytest = np.repeat([1, 0], len(test))
    attack = make_pipeline(StandardScaler(), LogisticRegression(random_state=seed, solver='liblinear', max_iter=1000))
    attack.fit(xtrain, ytrain)
    auc = roc_auc_score(ytest, attack.predict_proba(xtest)[:, 1])
    return {'mia_auc': float(auc), 'mia_train_pairs': half, 'mia_test_pairs': n - half}
