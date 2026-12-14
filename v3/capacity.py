from concurrent.futures import ProcessPoolExecutor
import time
import numpy as np
import pandas as pd
from ..eval.metrics import quality
from ..v2.fuzzy import MVFCM,select_fuzzifier
from ..v2.lira import Calibration,shadow_membership,features as fuzzy_features,attack_metrics
from .protocol import OUTPUT,SMALL,prepare
from .anchors import public_seed
from .factory import build
from .training import shadows
from .attacks import controls

def capacity_job(task):
    dataset,seed=task;ctx=prepare(dataset,seed);directory=OUTPUT/'jobs'/f'{dataset}_{seed}'
    destination=directory/'capacity_rows.csv'
    if destination.exists():return str(destination)
    n=len(ctx['train'][0]); c=ctx['n_clusters']; train=ctx['train']; never=ctx['never']; pool=[np.concatenate((a,b)) for a,b in zip(train,never)]
    order=np.random.default_rng(public_seed(seed,'deletion')).permutation(n)
    capacities=sorted(set(min(mult*c,n//5) for mult in (2,5,10,20)))
    records=[];fits=[]
    def record(model,role,**extra):
        fits.append(dict(dataset=dataset,seed=seed,role=role,iterations=model.n_iter_,converged=model.converged_,
                         final_objective=model.objective_,**extra))
    for m in capacities:
        if m==ctx['n_anchors']:
            existing=pd.read_csv(directory/'pilot_rows.csv')
            selected=existing[(existing.strategy=='NONPRIVATE')&existing.attack.eq('full')&existing.headline&existing.method.isin(['FRESH-RETRAIN','NO-UNLEARN'])]
            for row in selected.to_dict('records'):
                records.append(dict(dataset=dataset,seed=seed,model='MVAG',n_anchors=m,n_train=n,rate=row['rate'],method=row['method'],
                    acc=row['acc'],nmi=row['nmi'],ari=row['ari'],lira_auc=row['lira_auc'],tpr_at_1fpr=row['tpr_at_1fpr'],tpr_at_5fpr=row['tpr_at_5fpr'],
                    calibrated=False,attack='full',converged=row['converged']))
            continue
        original=build(ctx,train,'NONPRIVATE',m=m,scope=('capacity',m,'target'));record(original,'ORIGINAL',n_anchors=m)
        cal=shadows(ctx,'NONPRIVATE',0.,0.,directory,m=m,record=lambda model,role,**extra:record(model,role,n_anchors=m,**extra))['full']
        for rate in (.05,.1):
            deleted=np.sort(order[:round(n*rate)]);keep=np.ones(n,bool);keep[deleted]=False
            negative=controls(original,never,len(deleted),'random',public_seed(seed,'controls',rate))
            ids=np.r_[deleted,n+negative];queries=[x[ids] for x in pool]
            fresh=build(ctx,[x[keep] for x in train],'NONPRIVATE',fit_seed=public_seed(seed,'capacity_fresh',m,rate),m=m,scope=('capacity',m,rate,'fresh'))
            record(fresh,'FRESH-RETRAIN',n_anchors=m,rate=rate)
            for method,model,labels in [('FRESH-RETRAIN',fresh,fresh.labels_),('NO-UNLEARN',original,original.labels_[keep])]:
                metrics=attack_metrics(cal.score(model.full_features(queries),ids),len(deleted))
                records.append(dict(dataset=dataset,seed=seed,model='MVAG',n_anchors=m,n_train=n,rate=rate,method=method,
                                    **quality(labels,ctx['truth'][keep]),**metrics,calibrated=False,attack='full',converged=model.converged_))
        print(f'v3 capacity {dataset} seed={seed} m={m} complete',flush=True)
    # The lowest-capacity reference uses the v2 fuzzy algorithm in v3 coordinates.
    fuzzy,candidates,qualified=select_fuzzifier(train,c,seed,lambda model,role,m:record(model,role,chosen_m=m,n_anchors=c))
    masks=shadow_membership(len(pool[0]),ctx['n_shadows'],public_seed(seed,'fuzzy_halves'))
    stats=[]
    for j,inside in enumerate(masks):
        model=MVFCM(c,public_seed(seed,'fuzzy_shadow',j),m=fuzzy.m).fit([x[inside] for x in pool])
        record(model,'shadow',n_anchors=c,chosen_m=fuzzy.m,shadow_index=j);stats.append(fuzzy_features(model,pool))
    calibration=Calibration(np.stack(stats),masks)
    for rate in (.05,.1):
        deleted=np.sort(order[:round(n*rate)]);keep=np.ones(n,bool);keep[deleted]=False
        negative=controls(fuzzy,never,len(deleted),'random',public_seed(seed,'controls',rate))
        ids=np.r_[deleted,n+negative];queries=[x[ids] for x in pool]
        fresh=MVFCM(c,public_seed(seed,'fuzzy_fresh',rate),m=fuzzy.m).fit([x[keep] for x in train])
        record(fresh,'FRESH-RETRAIN',n_anchors=c,chosen_m=fuzzy.m,rate=rate)
        for method,model,labels in [('FRESH-RETRAIN',fresh,fresh.labels_),('NO-UNLEARN',fuzzy,fuzzy.labels_[keep])]:
            values=fuzzy_features(model,queries); metrics=attack_metrics(calibration.score(values,ids),len(deleted))
            records.append(dict(dataset=dataset,seed=seed,model='MVFCM',n_anchors=c,n_train=n,rate=rate,method=method,**quality(labels,ctx['truth'][keep]),
                                **metrics,chosen_m=fuzzy.m,fuzzifier_qualified=qualified,calibrated=False,attack='fuzzy',converged=model.converged_))
    pd.DataFrame(records).to_csv(destination,index=False);pd.DataFrame(fits).to_csv(directory/'capacity_fit_rows.csv',index=False)
    return str(destination)

def run_capacity():
    tasks=[(dataset,seed) for dataset in SMALL for seed in range(5)]
    with ProcessPoolExecutor(max_workers=4) as ex:paths=list(ex.map(capacity_job,tasks))
    frame=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
    calibrations=[]
    for values,g in frame[frame.method=='FRESH-RETRAIN'].groupby(['dataset','model','n_anchors']):
        calibrated=abs(g.lira_auc.mean()-.5)<=.05+1e-12
        calibrations.append(dict(zip(['dataset','model','n_anchors'],values),fresh_auc=g.lira_auc.mean(),calibrated=calibrated,
                                 calibration_status='calibrated' if calibrated else 'uncalibrated'))
    calibration=pd.DataFrame(calibrations);frame=frame.drop(columns='calibrated').merge(calibration,on=['dataset','model','n_anchors'])
    frame.to_csv(OUTPUT/'capacity.csv',index=False);calibration.to_csv(OUTPUT/'capacity_calibration.csv',index=False)
    pd.concat([pd.read_csv(OUTPUT/'jobs'/f'{dataset}_{seed}'/'capacity_fit_rows.csv') for dataset,seed in tasks],ignore_index=True).to_csv(OUTPUT/'capacity_fit_diagnostics.csv',index=False)
    (OUTPUT/'CAPACITY.md').write_text('## Capacity sweep\n\nNONPRIVATE on the five small datasets, five seeds, m in {2c,5c,10c,20c} capped at floor(n_train/5), duplicates removed. NO-UNLEARN and fresh full-output attacks use paired 5%/10% random deletions and controls. The m=5c cells reuse the identical main experiment. The lowest-capacity point is v2 MVFCM with c centres, reselected training-only m and v3 PUBLIC preprocessing/clipping; its original two-feature fuzzy LiRA is identified separately. Capacity calibration is checked independently at each model/capacity; uncalibrated cells are marked in capacity.csv and shown with open markers. No capacity cells enter the main calibrated headline mean.\n',encoding='utf-8')
