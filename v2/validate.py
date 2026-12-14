import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from ..data.fetch_data import ROOT
from ..data.loaders import EXPECTED
from .reporting import GROUPS

def preservation(output):
    hashes=json.loads((Path(output)/'v1_preservation.json').read_text())
    changed=[]
    for name,digest in hashes.items():
        path=ROOT/name
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest: changed.append(name)
    if changed: raise AssertionError(f'v1 files changed: {changed}')
    print(f'v1 preservation: all {len(hashes)} pre-existing file hashes unchanged.',flush=True)

def validate(output):
    output=Path(output); frame=pd.read_csv(output/'pilot_results.csv')
    assert not frame.duplicated(GROUPS+['seed']).any()
    expected_rows=0
    for dataset in frame.dataset.unique():
        n,dims,c=EXPECTED[dataset]; views=len(dims) if dims else 3
        for seed in range(5):
            for model in ('MVFCM','MVAG'):
                part=frame[(frame.dataset==dataset)&(frame.seed==seed)&(frame.model==model)]
                assert len(part)==1+(6+views)*7,(dataset,seed,model,len(part))
                assert len(part[part.setting=='baseline'])==1
                assert (part.n_train==int(.8*n)).all()
                for (setting,rate,view),block in part[part.setting!='baseline'].groupby(['setting','rate','drop_view']):
                    assert len(block)==7
                    fixed={('FRESH-RETRAIN',0),('MATCHED-RETRAIN',0),('NO-UNLEARN',0),('WARM-START',0)}
                    fixed |= {('STAT-DOWNDATE',t) for t in (1,3,5)} if model=='MVFCM' else {('GRAPH-DOWNDATE',0),('ANCHOR-DOWNDATE',1),('ANCHOR-DOWNDATE',3)}
                    assert set(zip(block.method,block.budget))==fixed
                    fresh=block[block.method=='FRESH-RETRAIN'].iloc[0]
                    matched=block[block.method=='MATCHED-RETRAIN'].iloc[0]
                    assert matched.fidelity_ari_matched==1
                    np.testing.assert_allclose(block.speedup,fresh.seconds/block.seconds,rtol=1e-9)
                    np.testing.assert_allclose(block.speedup_matched,matched.seconds/block.seconds,rtol=1e-9)
                    assert block.noise_floor_ari.nunique()==1
                    if setting.startswith('sample'):
                        assert block.lira_auc.between(0,1).all()
                        assert block.mia_auc.between(0,1).all()
                        assert block.tpr_at_1fpr.between(0,1).all()
                        assert (block.tpr_at_1fpr<=block.tpr_at_5fpr).all()
                    else: assert block.lira_auc.isna().all()
                expected_rows+=len(part)
            directory=output/'jobs'/f'{dataset}_{seed}'
            for model in ('MVFCM','MVAG'):
                files=list(directory.glob(f'shadows_{model}_*.npz')); assert len(files)==1
                data=np.load(files[0]); masks=data['membership']
                assert masks.shape[1]==n and (masks.sum(0)==len(masks)//2).all()
    assert len(frame)==expected_rows
    stat=frame[frame.method=='STAT-DOWNDATE']; assert (stat.iterations<=stat.budget).all()
    anchor=frame[frame.method=='ANCHOR-DOWNDATE']; assert (anchor.n_rechecked<=anchor.n_train-anchor.n_deleted).all()
    assert np.isfinite(frame.final_objective).all()
    preservation(output)
    print(f'v2 artifact audit passed: {len(frame)} rows, all seeds/settings, references, noise floors, attacks, and shadow counts.',flush=True)
    return frame
