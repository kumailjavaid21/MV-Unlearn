"""Pure scoring helpers. No private-cache imports."""
import numpy as np
from ..v2.lira import attack_metrics

def evaluate(values,ids,n_positive,calibrations,selection):
    result={};raw={}
    for name,cal in calibrations.items():
        columns=[0] if name=='anchor' else list(range(values.shape[1]));score=cal.score(values[:,columns],ids)
        result[name]=attack_metrics(score,n_positive);raw[name]=score
    result['selected']=dict(result[selection['selected_attack']]);raw['selected']=raw[selection['selected_attack']]
    return result,raw
