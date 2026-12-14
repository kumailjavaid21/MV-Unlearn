"""Independent seeded job; fits and all attack calibration stay within v2."""
from copy import copy
from itertools import combinations
from pathlib import Path
import pickle
import time
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from ..eval.metrics import quality, fidelity
from ..eval.mia import membership_attack
from .prepare import fit_info
from .references import retained, fresh, matched, fuzzy_update
from .downdate import anchor_update, enrich_graph_cache
from .lira import train_shadows, Calibration, attack_scores, attack_metrics

RATES=(.01,.05,.1)

def settings(model,views,seed):
    n=len(model.labels_)
    gap=np.diff(np.sort(model.u_,axis=1)[:,-2:],axis=1).ravel()
    orders={'sample_random':np.random.default_rng(seed+10000).permutation(n),
            'sample_adversarial':np.argsort(gap,kind='stable')}
    for rate in RATES:
        count=max(1,int(round(n*rate)))
        for name,order in orders.items(): yield name,rate,-1,np.sort(order[:count])
    for view in range(len(views)): yield 'view',0.,view,np.array([],int)

def controls(original,never,count,setting,seed):
    if setting=='sample_adversarial':
        u=original.predict_membership(never)
        gap=np.diff(np.sort(u,axis=1)[:,-2:],axis=1).ravel()
        return np.argsort(gap,kind='stable')[:count]
    return np.random.default_rng(seed+20000).permutation(len(never[0]))[:count]

def compare(model,reference,fuzzy,drop_view):
    aligned=model
    if fuzzy and len(model.centres_)!=len(reference.centres_):
        aligned=copy(model); aligned.centres_=[c for v,c in enumerate(model.centres_) if v!=drop_view]
    return fidelity(aligned,reference,fuzzy=fuzzy)

def run_job(directory,n_shadows=16):
    directory=Path(directory)
    with (directory/'context.pkl').open('rb') as f: ctx=pickle.load(f)
    dataset,seed=ctx['dataset'],ctx['seed']
    train,never,truth=ctx['train'],ctx['never'],ctx['truth']
    pool=[np.concatenate((a,b)) for a,b in zip(train,never)]
    rows_file=directory/'pilot_rows.csv'; diagnostic_file=directory/'fit_diagnostics.csv'
    rows=pd.read_csv(rows_file).to_dict('records') if rows_file.exists() else []
    diagnostics=pd.read_csv(diagnostic_file).to_dict('records') if diagnostic_file.exists() else []
    if (directory/'complete.json').exists():
        import json
        if json.loads((directory/'complete.json').read_text())['n_shadows']!=n_shadows:
            raise ValueError('Existing job uses a different shadow count')
        return str(directory)
    started=time.perf_counter()
    for model_name,key in [('MVFCM','fuzzy'),('MVAG','anchor')]:
        original=ctx[key]; fuzzy=model_name=='MVFCM'
        if not fuzzy: enrich_graph_cache(original,train)
        current={}
        def record(model,role,**extra):
            diagnostics.append(dict(dataset=dataset,target_seed=seed,model_name=model_name,
                                    **current,**fit_info(model,role,**extra)))
        shadow_file=directory/f'shadows_{model_name}_{n_shadows}.npz'
        if shadow_file.exists():
            saved=np.load(shadow_file); calibration=Calibration(saved['statistics'],saved['membership'])
        else:
            calibration,statistics,membership=train_shadows(original,pool,n_shadows,seed,record)
            np.savez_compressed(shadow_file,statistics=statistics,membership=membership)
            pd.DataFrame(diagnostics).to_csv(diagnostic_file,index=False)
        base=dict(dataset=dataset,model=model_name,seed=seed,n_train=len(train[0]),n_never=len(never[0]),chosen_m=getattr(original,'m',np.nan),n_shadows=n_shadows)
        if not any(r['model']==model_name and r['setting']=='baseline' for r in rows):
            health_row=next(r for r in ctx['health'] if r['model']==model_name)
            rows.append(dict(**base,setting='baseline',rate=0.,drop_view=-1,n_deleted=0,method='ORIGINAL',budget=0,
                **quality(original.labels_,truth),fidelity_ari=1.,membership_error=0. if fuzzy else np.nan,
                centre_shift=0. if fuzzy else np.nan,fidelity_ari_matched=1.,membership_error_matched=0. if fuzzy else np.nan,
                centre_shift_matched=0. if fuzzy else np.nan,noise_floor_ari=np.nan,seconds=health_row['seconds'],speedup=1.,speedup_matched=1.,
                n_iter=original.n_iter_,iterations=original.n_iter_,converged=original.converged_,final_objective=original.objective_,
                effective_clusters=health_row['effective_clusters'],max_membership=health_row['max_membership'],mia_auc=np.nan,
                mia_train_pairs=0,mia_test_pairs=0,lira_auc=np.nan,tpr_at_1fpr=np.nan,tpr_at_5fpr=np.nan,n_rechecked=0,
                n_recheck_evaluations=0,n_graph_rows=0,n_view_graph_rows=0,headline=False))
        for setting,rate,drop_view,deleted in settings(original,train,seed):
            existing=[r for r in rows if r['model']==model_name and r['setting']==setting and r['rate']==rate and r['drop_view']==drop_view]
            if len(existing)==7: continue
            if existing: raise RuntimeError('Partial setting; preserve it and choose a new job directory')
            current=dict(setting=setting,rate=rate,drop_view=drop_view)
            remaining,keep,active=retained(train,deleted,drop_view)
            t=time.perf_counter(); reference_fresh=fresh(original,remaining); fresh_seconds=time.perf_counter()-t
            record(reference_fresh,'fresh_reference',seconds=fresh_seconds)
            t=time.perf_counter(); reference_matched=matched(original,train,deleted,drop_view); matched_seconds=time.perf_counter()-t
            record(reference_matched,'matched_reference',seconds=matched_seconds)
            labels=[reference_fresh.labels_.copy()]
            for j in range(4):
                noise_seed=seed+100000+(j+1)*1009
                fitted=fresh(original,remaining,noise_seed)
                labels.append(fitted.labels_.copy()); record(fitted,'noise_floor',noise_seed=noise_seed)
            floor=float(np.mean([adjusted_rand_score(a,b) for a,b in combinations(labels,2)]))
            methods=[('FRESH-RETRAIN',0),('MATCHED-RETRAIN',0),('NO-UNLEARN',0),('WARM-START',0)]
            methods+= [('STAT-DOWNDATE',t) for t in (1,3,5)] if fuzzy else [('GRAPH-DOWNDATE',0),('ANCHOR-DOWNDATE',1),('ANCHOR-DOWNDATE',3)]
            if len(deleted):
                count=min(len(deleted),len(never[0]))
                positive=deleted[:count]; negative=controls(original,never,count,setting,seed)
            block=[]
            for method,budget in methods:
                if method=='FRESH-RETRAIN': updated,seconds=reference_fresh,fresh_seconds
                elif method=='MATCHED-RETRAIN': updated,seconds=reference_matched,matched_seconds
                else:
                    t=time.perf_counter()
                    if fuzzy:
                        updated=fuzzy_update(original,train,deleted,drop_view,method,budget or 3)
                    else:
                        updated=anchor_update(original,train,deleted,drop_view,method,budget or 1)
                    seconds=time.perf_counter()-t
                    record(updated,method,budget=budget,seconds=seconds)
                compared=compare(updated,reference_fresh,fuzzy,drop_view)
                matched_metrics=compare(updated,reference_matched,fuzzy,drop_view)
                metrics=dict(**quality(updated.labels_,truth[keep]),**compared,
                    fidelity_ari_matched=matched_metrics['fidelity_ari'],membership_error_matched=matched_metrics['membership_error'],
                    centre_shift_matched=matched_metrics['centre_shift'],noise_floor_ari=floor)
                if len(deleted):
                    metrics.update(membership_attack(updated,[x[positive] for x in train],[x[negative] for x in never],seed+30000))
                    scores=attack_scores(calibration,updated,pool,positive,negative+len(train[0]))
                    metrics.update(attack_metrics(scores,len(positive)))
                else:
                    metrics.update(mia_auc=np.nan,mia_train_pairs=0,mia_test_pairs=0,lira_auc=np.nan,tpr_at_1fpr=np.nan,tpr_at_5fpr=np.nan)
                counts=np.bincount(updated.labels_,minlength=original.n_clusters)
                block.append(dict(**base,setting=setting,rate=rate,drop_view=drop_view,n_deleted=len(deleted),method=method,budget=budget,
                    **metrics,seconds=seconds,speedup=fresh_seconds/max(seconds,1e-12),speedup_matched=matched_seconds/max(seconds,1e-12),
                    n_iter=updated.n_iter_,iterations=updated.n_iter_,converged=updated.converged_ if method!='NO-UNLEARN' else False,
                    final_objective=updated.objective_,effective_clusters=int((counts>=.01*len(updated.labels_)).sum()),
                    max_membership=float(updated.u_.max(1).mean()),n_rechecked=getattr(updated,'n_rechecked_',0) if method=='ANCHOR-DOWNDATE' else 0,
                    n_recheck_evaluations=getattr(updated,'n_recheck_evaluations_',0),n_graph_rows=getattr(updated,'n_graph_rows_',0),
                    n_view_graph_rows=getattr(updated,'n_view_graph_rows_',0),headline=setting=='sample_random' and rate in (.05,.1)))
            rows.extend(block)
            pd.DataFrame(rows).to_csv(rows_file,index=False); pd.DataFrame(diagnostics).to_csv(diagnostic_file,index=False)
            print(f'{dataset} seed={seed} {model_name} {setting} {rate:g} view={drop_view} done',flush=True)
    import json
    (directory/'complete.json').write_text(json.dumps(dict(n_shadows=n_shadows,wall_seconds=time.perf_counter()-started,rows=len(rows))))
    return str(directory)
