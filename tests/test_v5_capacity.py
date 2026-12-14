import pandas as pd
import pytest
from mvunlearn.v5.capacity import cells


def test_capacity_imports_v2_random_reference_without_view_or_adversarial_rows():
    rows=[]
    for setting in ('sample_random','sample_adversarial','view'):
        for rate in (.01,.05,.1):
            for method in ('FRESH-RETRAIN','NO-UNLEARN'):
                rows.append(dict(dataset='legacy',seed=0,n_train=435,setting=setting,rate=rate,
                    method=method,lira_auc=.5 if method=='FRESH-RETRAIN' else .7,
                    tpr_at_1fpr=.02 if method=='FRESH-RETRAIN' else .06))
    result=cells(pd.DataFrame(rows),'v2','legacy protocol','v2_original_LiRA')
    assert len(result)==1
    cell=result[0]
    assert cell['n_anchors']==87 and cell['n_paired_cells']==2
    assert cell['attack']=='v2_original_LiRA'
    assert cell['samples_per_anchor']==5
    assert cell['excess_auc_vs_fresh']==pytest.approx(.2)
    assert cell['tpr_ratio']==pytest.approx(3)
