from pathlib import Path
import json
import pickle
import numpy as np
import pandas as pd
from .protocol import OUTPUT,preservation
from .factory import fixed_rebuild

def exactness():
    path=OUTPUT/'exactness.csv'
    rows=pd.read_csv(path).to_dict('records') if path.exists() else []
    checked={(r['context'],r['pipeline'],r['alpha']) for r in rows};preprocessing=[]
    for context_path in sorted((OUTPUT/'jobs').glob('*/context.pkl')):
        with context_path.open('rb') as f:ctx=pickle.load(f)
        preprocessing.append(dict(context=ctx['identifier'],dataset=ctx['dataset'],seed=ctx['seed'],dim=ctx['dim'],
            public_fraction=ctx['public_fraction'],shift=ctx['shift'],n_public=len(ctx['public'][0]),n_train=len(ctx['train'][0]),
            n_never=len(ctx['never'][0]),actual_dims=json.dumps(ctx['actual_dims']),public_clip_radii=json.dumps(ctx['radii'].tolist()),
            public_classes=json.dumps(ctx['public_classes']),preprocessing_seconds=ctx['preprocessing_seconds']))
        for model_path in sorted(context_path.parent.glob('target_*_PUBLIC_*.pkl')):
            with model_path.open('rb') as f:model=pickle.load(f)
            identity=(ctx['identifier'],model.spec_.pipeline,model.spec_.alpha)
            if identity in checked:continue
            deleted=np.random.default_rng(ctx['seed']+1307).permutation(len(ctx['train'][0]))[:max(1,round(.05*len(ctx['train'][0])))]
            keep=np.ones(len(ctx['train'][0]),bool);keep[deleted]=False
            updated=model.row_delete(deleted);cold=fixed_rebuild(model,[x[keep] for x in ctx['train']])
            matrix='s0_' if model.spec_.pipeline=='MVAG' else 'g_'
            error=float(np.max(abs(getattr(updated,matrix)-getattr(cold,matrix))))
            identical=bool(np.array_equal(updated.labels_,cold.labels_))
            rows.append(dict(context=ctx['identifier'],dataset=ctx['dataset'],seed=ctx['seed'],pipeline=model.spec_.pipeline,
                alpha=model.spec_.alpha,n_deleted=len(deleted),matrix='S0' if matrix=='s0_' else 'G',max_abs_diff=error,labels_identical=identical,
                passed=identical and error<1e-8))
            if not identical or error>=1e-8:raise AssertionError(f'PUBLIC exactness failed: {rows[-1]}')
    pd.DataFrame(preprocessing).to_csv(OUTPUT/'preprocessing.csv',index=False)
    result=pd.DataFrame(rows);result.to_csv(path,index=False);return result

def check_outputs(pilot):
    old=pd.read_csv(OUTPUT.parent/'v3/pilot_results.csv',nrows=0)
    missing=set(old.columns)-set(pilot.columns)
    if missing:raise AssertionError(f'Missing v3 columns: {missing}')
    selected=pilot[pilot.attack.eq('selected') & pilot.status.eq('complete') & pilot.method.ne('FRESH-FIT')]
    key=['dataset','seed','study','pipeline','dim','public_fraction','shift','strategy','rho','T','alpha','setting','rate','method']
    for choice in ('anchor','full'):
        s=selected[selected.selected_attack.eq(choice)]
        other=pilot[pilot.attack.eq(choice)]
        joined=s.merge(other,on=key,suffixes=('_selected','_reference'))
        if len(joined)!=len(s):raise AssertionError('Selected attack missing reference rows')
        for metric in ('lira_auc','tpr_at_1fpr','tpr_at_5fpr'):
            if not np.allclose(joined[metric+'_selected'],joined[metric+'_reference'],atol=0,rtol=0):raise AssertionError('Selected metrics do not match LOSO choice')
    if selected.duplicated(key).any():raise AssertionError('Duplicate selected cells')
    return dict(protected_files=preservation(),selected_rows=len(selected),v3_columns_preserved=len(old.columns),selected_copies_exact=True)
