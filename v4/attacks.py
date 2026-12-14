"""Shadow-only attack selection; no target model/membership or private cache IO."""
import numpy as np
from sklearn.metrics import roc_auc_score
from ..v2.lira import Calibration,attack_metrics

def calibration(statistics,membership,columns):
    values=statistics[:,:,columns];cal=Calibration(values,membership)
    constant=np.ptp(values,axis=0)<=1e-12;mean=values.mean(0)
    for conditional in cal.means_:conditional[constant]=mean[constant]
    for j in range(len(columns)):
        if constant[:,j].all():
            for variance in cal.variances_:variance[j]=1e-6
    return cal

def select_from_shadows(statistics,membership):
    """All IN/OUT points per held-out shadow; settings never use target data."""
    statistics=np.asarray(statistics);membership=np.asarray(membership,bool)
    if statistics.shape[:2]!=membership.shape:raise ValueError('Shadow shape mismatch')
    scores={'anchor':[],'full':[]};ids=np.arange(membership.shape[1])
    for j in range(len(statistics)):
        rest=np.arange(len(statistics))!=j
        for name,columns in [('anchor',[0]),('full',list(range(statistics.shape[2])))]:
            cal=calibration(statistics[rest],membership[rest],columns)
            value=cal.score(statistics[j][:,columns],ids)
            scores[name].append(roc_auc_score(membership[j],value))
    anchor=float(np.mean(scores['anchor']));full=float(np.mean(scores['full']))
    return dict(selected_attack='full' if full>anchor else 'anchor',loso_auc_anchor=anchor,loso_auc_full=full)

def all_calibrations(statistics,membership):
    return {'anchor':calibration(statistics,membership,[0]),'full':calibration(statistics,membership,list(range(statistics.shape[2])))}

def evaluate(values,ids,n_positive,calibrations,selection):
    result={}
    for name,cal in calibrations.items():
        columns=[0] if name=='anchor' else list(range(values.shape[1]))
        result[name]=attack_metrics(cal.score(values[:,columns],ids),n_positive)
    result['selected']=dict(result[selection['selected_attack']])
    return result
