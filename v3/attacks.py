"""Attack calibration and scoring. No private seed/cache access is available here."""
import numpy as np
from ..v2.lira import Calibration,shadow_membership,attack_metrics

def calibrations(statistics,membership):
    result={}
    for name,columns in [('anchor',[0]),('full',[0,1,2,3])]:
        values=statistics[:,:,columns]
        calibrated=Calibration(values,membership)
        constant=np.ptp(values,axis=0)<=1e-12
        mean=values.mean(0)
        for conditional in calibrated.means_:conditional[constant]=mean[constant]
        for feature in range(len(columns)):
            if constant[:,feature].all():
                for variance in calibrated.variances_:variance[feature]=1e-6
        result[name]=calibrated
    return result

def score(model,views,ids,calibration,attack,n_positive):
    values=model.full_features(views)
    if attack=='anchor':values=values[:,[0]]
    scores=calibration.score(values,ids)
    return attack_metrics(scores,n_positive)

def controls(model,never,count,setting,seed):
    if setting=='adversarial':
        u=model.predict_membership(never); gap=np.diff(np.sort(u,axis=1)[:,-2:],axis=1).ravel()
        return np.argsort(gap,kind='stable')[:count]
    return np.random.default_rng(seed).permutation(len(never[0]))[:count]
