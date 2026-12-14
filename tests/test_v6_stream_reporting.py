import numpy as np
import pandas as pd


def test_di_stream_summary_reads_scores_from_shared_stream_workspace(tmp_path,monkeypatch):
    from mvunlearn.v6 import streams
    monkeypatch.setattr(streams,'OUTPUT',tmp_path)
    def forbidden_prepare(*args,**kwargs):
        raise AssertionError('Stream aggregation must not load fit contexts')
    monkeypatch.setattr(streams,'prepare',forbidden_prepare)
    rows=[]
    for seed in range(3):
        directory=tmp_path/'jobs'/f'unit_PUBLIC_50_{seed}';directory.mkdir(parents=True)
        np.savez_compressed(directory/'stream_scores_MVAG_RANDOM_DI_20c_k5_a1.npz',
            score=np.r_[np.full(3,2.),np.zeros(3)],fresh=np.ones(6),n_positive=np.array(3))
        rows.append(dict(dataset='unit',seed=seed,strategy='RANDOM',prep='DI',method='R-DELETE',
            attack='selected',lira_auc=1.,tpr_at_1fpr=1.,excess_auc_vs_fresh=.5,
            excess_tpr_at_1fpr=1.,fresh_auc=.5))
    pd.DataFrame(rows).to_csv(tmp_path/'stream_attacks.csv',index=False)
    streams.summarize_stream_privacy(3)
    result=pd.read_csv(tmp_path/'stream_privacy.csv').iloc[0]
    assert result.n_seeds==3 and result.n_deleted==3
    assert result.auc==result.auc_ci_low==result.auc_ci_high==1.
    assert result.excess_auc==result.excess_auc_ci_low==result.excess_auc_ci_high==.5
    assert result.excess_tpr_at_1fpr==1. and result.fresh_auc_ci_low==.5
    assert result.calibrated
