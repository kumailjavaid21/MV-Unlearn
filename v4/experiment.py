"""Cached four-worker experiments; private fitting is separate from attacks."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
import json
import pickle
import time
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from ..eval.metrics import quality
from ..eval.mia import membership_attack
from ..v2.lira import shadow_membership
from ..v3.anchors import public_seed,epsilon
from ..v3.attacks import controls
from ..v3.graph import PROFILE
from .protocol import OUTPUT,MAIN,LARGE,prepare,seeds,anchor_count
from .factory import Spec,MAIN_SPECS,build,matched,fixed_rebuild,update
from .attacks import select_from_shadows,all_calibrations,evaluate

def metadata(ctx,spec,study):
    m,reason=anchor_count(ctx,spec.strategy)
    return dict(dataset=ctx['dataset'],seed=ctx['seed'],model='MVAG' if spec.pipeline=='MVAG' else 'LSC',
        strategy=spec.strategy,rho=spec.rho,g_scale=0.,n_anchors=m,epsilon=epsilon(spec.rho) if spec.rho else np.nan,
        chosen_m=np.nan,n_train=len(ctx['train'][0]),n_never=len(ctx['never'][0]),n_shadows=ctx['n_shadows'],
        pipeline=spec.pipeline,dim=ctx['dim'],public_fraction=ctx['public_fraction'],shift=ctx['shift'],T=spec.T,
        alpha=spec.alpha,m_cap_reason=reason,study=study,status='complete')

def target(ctx,spec):
    path=Path(ctx['directory'])/f'target_{spec.key()}.pkl'
    if path.exists():
        with path.open('rb') as f:return pickle.load(f)
    t=time.perf_counter();model=build(ctx,ctx['train'],spec,'target');model.original_seconds_=time.perf_counter()-t
    with path.open('wb') as f:pickle.dump(model,f,protocol=5)
    return model

def shadows(ctx,spec):
    path=Path(ctx['directory'])/f'shadows_{spec.key()}.npz'
    if path.exists():
        with np.load(path) as data:stats,masks=data['statistics'],data['membership']
    else:
        pool=[np.concatenate((t,n)) for t,n in zip(ctx['train'],ctx['never'])]
        masks=shadow_membership(len(pool[0]),ctx['n_shadows'],public_seed(ctx['seed'],'v4_shadow_halves'))
        statistics=[]
        for j,inside in enumerate(masks):
            model=build(ctx,[x[inside] for x in pool],spec,('shadow',j),fit_seed=public_seed(ctx['seed'],'v4_shadow',j))
            statistics.append(model.full_features(pool))
        stats=np.stack(statistics);np.savez_compressed(path,statistics=stats,membership=masks)
    return all_calibrations(stats,masks),select_from_shadows(stats,masks)

def conditions(model,seed,settings):
    n=len(model.labels_);order=np.random.default_rng(public_seed(seed,'deletion')).permutation(n)
    for setting,rate in settings:
        count=max(1,round(n*rate))
        if setting=='random':ids=order[:count]
        else:
            gap=np.diff(np.sort(model.u_,axis=1)[:,-2:],axis=1).ravel();ids=np.argsort(gap,kind='stable')[:count]
        yield setting,rate,np.sort(ids)

def health(ctx,spec,model,study):
    base=metadata(ctx,spec,study);n=len(model.labels_);counts=np.bincount(model.labels_,minlength=ctx['n_clusters'])
    return dict(**base,**quality(model.labels_,ctx['truth']),occupied_clusters=int((counts>0).sum()),
        effective_clusters=int((counts>=.01*n).sum()),max_membership=float(model.u_.max(1).mean()),
        converged=model.converged_,iterations=model.n_iter_,final_objective=model.objective_,seconds=model.original_seconds_)

DEFAULT_SETTINGS=[('random',.01),('random',.05),('random',.1),('adversarial',.05)]

def cell_job(task):
    name,seed,dim,p,shift,spec,study,settings,attack_enabled=task
    ctx=prepare(name,seed,dim,p,shift);base=metadata(ctx,spec,study)
    directory=Path(ctx['directory']);prefix=f'{study}_{spec.key()}'
    result_path=directory/f'{prefix}_pilot.csv';health_path=directory/f'{prefix}_health.csv'
    if result_path.exists() and health_path.exists():return str(result_path)
    if base['n_anchors']<ctx['n_clusters']:
        reason=f'infeasible_m_lt_c: m={base["n_anchors"]}, c={ctx["n_clusters"]}'
        row=dict(base,status='infeasible',reason=reason,acc=np.nan,nmi=np.nan,ari=np.nan,occupied_clusters=0,converged=False)
        pd.DataFrame([row]).to_csv(health_path,index=False)
        pd.DataFrame([dict(row,method='FRESH-FIT',attack='selected',setting='baseline',rate=0.,headline=False)]).to_csv(result_path,index=False)
        print(f'v4 {study} {name} seed={seed} {spec.key()} SKIP {reason}',flush=True);return str(result_path)
    original=target(ctx,spec);pd.DataFrame([health(ctx,spec,original,study)]).to_csv(health_path,index=False)
    if not attack_enabled:
        pd.DataFrame([dict(health(ctx,spec,original,study),method='FRESH-FIT',attack='selected',setting='baseline',rate=0.,headline=False)]).to_csv(result_path,index=False)
        return str(result_path)
    cals,selection=shadows(ctx,spec);rows=[];n=len(ctx['train'][0]);pool=[np.concatenate((t,nv)) for t,nv in zip(ctx['train'],ctx['never'])]
    if spec.strategy=='NONPRIVATE':
        methods=['FRESH-RETRAIN','MATCHED-RETRAIN','NO-UNLEARN'] if spec.pipeline=='LSC' else ['FRESH-RETRAIN','MATCHED-RETRAIN','WARM-START','ANCHOR-DOWNDATE','GRAPH-DOWNDATE','NO-UNLEARN']
    else:methods=['FRESH-RETRAIN','LSC-DELETE' if spec.pipeline=='LSC' else 'ROW-DELETE','NO-UNLEARN']
    # Public-fraction/shift studies request only the specified ROW vs FRESH pair.
    if study in ('public_fraction','shift'):
        methods=['FRESH-RETRAIN','LSC-DELETE' if spec.pipeline=='LSC' else 'ROW-DELETE']
    for setting,rate,deleted in conditions(original,seed,settings):
        keep=np.ones(n,bool);keep[deleted]=False;remaining=[x[keep] for x in ctx['train']]
        t=time.perf_counter();fresh=build(ctx,remaining,spec,(study,'fresh',setting,rate),fit_seed=public_seed(seed,'fresh',setting,rate));fresh_seconds=time.perf_counter()-t
        t=time.perf_counter();reference=matched(ctx,original,ctx['train'],deleted,(study,'matched',setting,rate));matched_seconds=time.perf_counter()-t
        # Same five-fit noise floor as v3, changing all active public seeds.
        noise=[]
        for j in range(5):
            fit=build(ctx,remaining,spec,(study,'noise_floor',setting,rate,j),fit_seed=public_seed(seed,'noise_floor',setting,rate,j),
                spectral_seed=public_seed(seed,'noise_spectral',setting,rate,j));noise.append(fit.labels_.copy())
        floor=float(np.mean([adjusted_rand_score(a,b) for a,b in combinations(noise,2)]))
        count=min(len(deleted),len(ctx['never'][0]));positive=deleted[:count]
        negative=controls(original,ctx['never'],count,setting,public_seed(seed,'controls',rate));ids=np.r_[positive,n+negative];queries=[x[ids] for x in pool]
        fresh_metrics=evaluate(fresh.full_features(queries),ids,count,cals,selection)
        for method in methods:
            if method=='FRESH-RETRAIN':model,seconds=fresh,fresh_seconds
            elif method=='MATCHED-RETRAIN':model,seconds=reference,matched_seconds
            else:
                t=time.perf_counter();model=update(ctx,original,ctx['train'],deleted,method,(study,'delete',setting,rate,method));seconds=time.perf_counter()-t
            metrics=quality(model.labels_,ctx['truth'][keep]);simple=membership_attack(model,[x[positive] for x in ctx['train']],[x[negative] for x in ctx['never']],public_seed(seed,'simple',rate))
            attacks=evaluate(model.full_features(queries),ids,count,cals,selection)
            fm=adjusted_rand_score(model.labels_,reference.labels_);ff=adjusted_rand_score(model.labels_,fresh.labels_)
            for attack,inference in attacks.items():
                ref=fresh_metrics[attack];counts=np.bincount(model.labels_,minlength=ctx['n_clusters'])
                rows.append(dict(**base,**selection,setting=setting,rate=rate,drop_view=-1,n_deleted=len(deleted),method=method,
                    budget=int(method=='ANCHOR-DOWNDATE'),attack=attack,**metrics,**simple,**inference,
                    fidelity_ari=ff,fidelity_ari_matched=fm,fidelity=ff if spec.strategy!='NONPRIVATE' else fm,
                    fidelity_reference='fresh' if spec.strategy!='NONPRIVATE' else 'matched',membership_error=np.nan,centre_shift=np.nan,
                    membership_error_matched=np.nan,centre_shift_matched=np.nan,noise_floor_ari=floor,
                    fidelity_vs_noise=float(np.mean([adjusted_rand_score(model.labels_,a) for a in noise])),
                    n_iter=model.n_iter_,iterations=model.n_iter_,converged=model.converged_ if method!='NO-UNLEARN' else False,
                    final_objective=model.objective_,occupied_clusters=int((counts>0).sum()),effective_clusters=int((counts>=.01*keep.sum()).sum()),
                    max_membership=float(model.u_.max(1).mean()),seconds=seconds,speedup=fresh_seconds/max(seconds,1e-12),
                    speedup_matched=matched_seconds/max(seconds,1e-12),speedup_vs_np_matched=matched_seconds/max(seconds,1e-12) if spec.strategy=='NONPRIVATE' else np.nan,
                    speedup_vs_own_fresh=fresh_seconds/max(seconds,1e-12),n_rechecked=getattr(model,'n_rechecked_',0),n_recheck_evaluations=0,
                    n_graph_rows=0 if method in ('ROW-DELETE','GRAPH-DOWNDATE','LSC-DELETE') else int(keep.sum()),
                    n_view_graph_rows=0 if method in ('ROW-DELETE','GRAPH-DOWNDATE','LSC-DELETE') else int(keep.sum()),trigger_rate=0.,
                    excess_auc_vs_fresh=inference['lira_auc']-ref['lira_auc'],excess_tpr_at_1fpr=inference['tpr_at_1fpr']-ref['tpr_at_1fpr'],
                    epsilon_deleted=epsilon(spec.rho,k=len(deleted)) if spec.rho else np.nan,headline=setting=='random' and rate in (.05,.1),calibrated=False,
                    fit_seed=model.fit_seed_,spectral_seed=model.seed,**{k:model.profile_.get(k,0) for k in PROFILE+['fusion_iterations']}))
        print(f'v4 {study} {name} seed={seed} {spec.key()} {setting} {rate:g} complete',flush=True)
    pd.DataFrame(rows).to_csv(result_path,index=False);return str(result_path)

def run_tasks(tasks,destination=None):
    with ProcessPoolExecutor(max_workers=4) as ex:paths=list(ex.map(cell_job,tasks))
    frame=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True) if paths else pd.DataFrame()
    if destination:frame.to_csv(OUTPUT/destination,index=False)
    return frame

def run_main(available):
    tasks=[(name,seed,50,.2,False,spec,'main',DEFAULT_SETTINGS,True) for name in available for seed in seeds(name) for spec in MAIN_SPECS]
    run_tasks(tasks)
    tasks=[(name,seed) for name in MAIN if name in available for seed in seeds(name)]
    with ProcessPoolExecutor(max_workers=4) as ex:parts=list(ex.map(spectral_job,tasks))
    pd.concat(parts,ignore_index=True).to_csv(OUTPUT/'spectral_ninit.csv',index=False)

def spectral_job(task):
    name,seed=task;ctx=prepare(name,seed);rows=[]
    for strategy in ('NONPRIVATE','PUBLIC'):
        spec=Spec(strategy);original=target(ctx,spec)
        from .mvag import GraphModel
        larger=GraphModel(ctx['n_clusters'],original.seed,original.anchors_,spectral_n_init=20).fit(ctx['train'])
        a=quality(original.labels_,ctx['truth']);b=quality(larger.labels_,ctx['truth'])
        rows.append(dict(dataset=name,seed=seed,strategy=strategy,acc_ninit3=a['acc'],acc_ninit20=b['acc'],
            acc_difference=b['acc']-a['acc'],nmi_ninit3=a['nmi'],nmi_ninit20=b['nmi'],nmi_difference=b['nmi']-a['nmi']))
    return pd.DataFrame(rows)

def run_variants(available):
    tasks=[]
    for name in LARGE:
        if name not in available:continue
        for seed in seeds(name):
            tasks.append((name,seed,50,.2,False,Spec('DP-REFINE',1.,2),'T2',DEFAULT_SETTINGS,True))
            for spec in MAIN_SPECS[:-1]:tasks.append((name,seed,16,.2,False,spec,'dim16',DEFAULT_SETTINGS,True))
    return run_tasks(tasks)
