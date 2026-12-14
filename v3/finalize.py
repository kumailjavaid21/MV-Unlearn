from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from .protocol import OUTPUT,SPECS,SMALL,preservation,COMMIT,EXTRA,ROOT,CHECKSUMS
from ..data.fetch_data import sha256
from .anchors import STRATEGIES,epsilon
from .graph import STATS_VERSION
from .reporting import collect,report
from .decisions import decide
from .plots import plot_all

def annotate_auxiliary(output=OUTPUT):
    cal=pd.read_csv(output/'calibration.csv')
    keys=['dataset','strategy','rho','g_scale','n_anchors']
    full=cal[cal.attack=='full'][keys+['calibrated','calibration_status']]
    for name in ('scaling.csv','stream.csv','stream_attacks.csv'):
        path=output/name
        if not path.exists():continue
        frame=pd.read_csv(path)
        for column in ('calibrated','calibration_status'):
            if column in frame:frame=frame.drop(columns=column)
        if 'attack' in frame:
            frame=frame.merge(cal[keys+['attack','calibrated','calibration_status']],on=keys+['attack'],how='left')
        else:frame=frame.merge(full,on=keys,how='left')
        frame.to_csv(path,index=False)

def validate(output=OUTPUT):
    pilot=pd.read_csv(output/'pilot_results.csv')
    key=['dataset','seed','strategy','rho','g_scale','setting','rate','method','attack']
    assert not pilot.duplicated(key).any(),'Duplicate pilot cells'
    for dataset in pilot.dataset.unique():
        seeds=range(5 if dataset in SMALL else 3)
        for seed in seeds:
            selected=pilot[(pilot.dataset==dataset)&(pilot.seed==seed)]
            assert len(selected)==216,(dataset,seed,len(selected))
            assert set(selected.attack)=={'anchor','full'}
            assert set(selected.setting)=={'random','adversarial'}
            assert len(selected[selected.headline])==108
            directory=output/'jobs'/f'{dataset}_{seed}'
            done=json.loads((directory/'complete.json').read_text());assert done['stats_version']==STATS_VERSION
            for strategy,rho,g in STRATEGIES:
                block=selected[(selected.strategy==strategy)&(selected.rho==rho)&(selected.g_scale==g)]
                assert len(block)==48 if strategy=='NONPRIVATE' else len(block)==24
                fresh=block[block.method=='FRESH-RETRAIN']
                assert (fresh.excess_auc_vs_fresh==0).all() and (fresh.excess_tpr_at_1fpr==0).all()
                files=list(directory.glob(f'shadows_{strategy}*_{STATS_VERSION}.npz'))
                # Each hyperparameter has its own file; all cover TRAIN union NEVER.
                assert files
                for f in files:
                    data=np.load(f);membership=data['membership']
                    assert (membership.sum(0)==len(membership)//2).all()
                    assert data['statistics'].shape[2]==4
    row=pilot[pilot.method.isin(['ROW-DELETE','GRAPH-DOWNDATE'])]
    frozen=row[row.strategy.isin(['PUBLIC','DP'])]
    assert (frozen.fidelity_ari_matched==1).all(),'Frozen-anchor numerical exactness failure'
    q=pilot[pilot.method=='Q-DELETE'];assert (q.fidelity_ari_matched==1).all(),'Fixed-grid Q exactness failure'
    assert pilot.lira_auc.between(0,1).all()
    assert (pilot.tpr_at_1fpr<=pilot.tpr_at_5fpr).all()
    assert np.isfinite(pilot.final_objective).all()
    for _,g in pilot.groupby(['dataset','seed','strategy','rho','g_scale','setting','rate']):
        ref=g[(g.method=='FRESH-RETRAIN')&g.attack.eq('full')].seconds.iloc[0]
        np.testing.assert_allclose(g.speedup_vs_own_fresh,ref/g.seconds,rtol=1e-9)
    old=pd.read_csv(output.parent/'v2/pilot_results.csv',nrows=0)
    assert set(old.columns)<=set(pilot.columns),'Missing v2 columns'
    secret=(output/'private/master_seed.bin').read_bytes()
    forbidden={secret.hex(),str(int.from_bytes(secret,'little'))}
    for path in output.iterdir():
        if path.is_file() and path.suffix in ('.csv','.json','.md'):
            text=path.read_text(encoding='utf-8')
            assert not any(value in text for value in forbidden),'Private seed material found in output'
    protected=preservation(output)
    print(f'v3 audit passed: {len(pilot)} cells, exact frozen/Q references, calibrated flags, private seed isolation; {protected} protected files unchanged.',flush=True)
    return dict(pilot_rows=len(pilot),protected_files=protected,datasets=list(pilot.dataset.unique()))

def finalize(manifest,output=OUTPUT):
    assert hashlib.sha256((output/'private/master_seed.bin').read_bytes()).hexdigest()==manifest['master_seed_sha256'], 'Private seed fingerprint changed'
    collect(output);annotate_auxiliary(output)
    accountant=[]
    for rho in (.05,.25,1.,4.):
        for k in range(1,51):accountant.append(dict(rho=rho,K=k,rho_group=k*k*rho,epsilon=epsilon(rho,k=k),delta=1e-5))
    pd.DataFrame(accountant).to_csv(output/'privacy_accountant.csv',index=False)
    audit=validate(output);manifest['audit']=audit
    fits=pd.read_csv(output/'fit_diagnostics.csv')
    failed=fits[~fits.converged.astype(bool)];failed.to_csv(output/'fit_failures.csv',index=False)
    manifest['failed_fit_records']=len(failed)
    manifest['dataset_commit']=COMMIT
    manifest['additional_checksums']=EXTRA
    verified={}
    for dataset in audit['datasets']:
        name=dataset+'.mat';digest=sha256(ROOT/'data/raw'/name)
        assert digest=={**CHECKSUMS,**EXTRA}[name],f'Final dataset checksum mismatch: {name}'
        verified[name]=digest
    manifest['verified_dataset_checksums']=verified
    if (output/'capacity.csv').exists():assert len(pd.read_csv(output/'capacity.csv'))==500
    if (output/'stream.csv').exists():assert len(pd.read_csv(output/'stream.csv'))==2700
    if (output/'scaling.csv').exists():assert len(pd.read_csv(output/'scaling.csv'))==84
    decision=decide(output)
    manifest['overall_pass']=bool(decision[decision.criterion.isin(['C1','C2','C3','C4','C5'])].passed.all())
    plot_all(output)
    report(manifest,output)
    (output/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    return decision
