import pandas as pd
from pathlib import Path
import pytest
from mvunlearn.data.fetch_data import ROOT

def test_end_to_end_completed_seed():
    path=ROOT/'results/v2/jobs/BBCSport_0/pilot_rows.csv'
    if not path.exists(): pytest.skip('End-to-end seed not yet run')
    frame=pd.read_csv(path)
    assert len(frame)==114
    matched=frame[frame.method=='MATCHED-RETRAIN']
    assert (matched.fidelity_ari_matched==1).all()
    headline=frame[frame.headline]
    assert headline.setting.eq('sample_random').all() and set(headline.rate)=={.05,.1}
    assert headline.lira_auc.notna().all()
