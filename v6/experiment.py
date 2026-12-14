from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from itertools import combinations
import pickle,time,gzip
from copy import copy
from types import SimpleNamespace
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from ..eval.metrics import quality
from ..eval.mia import membership_attack
from ..v2.lira import shadow_membership
from ..v3.anchors import public_seed
from ..v3.attacks import controls
from ..v4.attacks import all_calibrations,select_from_shadows
from .attack_scores import evaluate
from .protocol import OUTPUT,MAIN,prepare,seeds
from .factory import Spec,MAIN_SPECS,anchor_count,build,matched,fixed_rebuild,update,label

SETTINGS=[('random',.01),('random',.05),('random',.1),('adversarial',.05)]

def metadata(ctx,spec,study):
    m,reason=anchor_count(ctx,spec)
    return dict(dataset=ctx['dataset'],seed=ctx['seed'],model=spec.pipeline,pipeline=spec.pipeline,strategy=spec.strategy,
        prep=spec.prep,anchor_type=spec.anchor_type,multiple=spec.multiple,rho=0.,g_scale=0.,epsilon=np.nan,T=0,alpha=spec.alpha,dim=ctx['dim'],
        public_fraction=.2,shift=False,study=study,status='complete',n_anchors=m,m_cap_reason=reason,chosen_m=np.nan,
        n_train=len(ctx['train'][0]),n_never=len(ctx['never'][0]),n_shadows=ctx['n_shadows'])

def target(ctx,spec):
    path=Path(ctx['directory'])/f'target_{spec.key()}.pkl'
    if path.exists():
        with path.open('rb') as f:compressed=f.read(2)==b'\x1f\x8b'
        with (gzip.open(path,'rb') if compressed else path.open('rb')) as f:model=pickle.load(f)
        if getattr(model,'compact_cache_',False):
            model.views_=ctx['train']
            if spec.pipeline=='LSC':
                from ..v4.lsc import materialise
                if model.coders_ is None:
                    from .lsc import make_coder
                    model.coders_=[make_coder(a,model.alpha) for a in model.anchors_]
                if getattr(model,'alpha_public_',None) is None and spec.alpha==0:model.alpha_public_=ctx['public']
                model.z_,_=model.encode(ctx['train']);model.g_=materialise(model.gram_hi_,model.gram_lo_,model.z_.shape[1])
            else:
                for i in range(len(model.cross_)):
                    for j in range(i+1,len(model.cross_)):model.cross_[j][i]=model.cross_[i][j].T
        return model
    t=time.perf_counter();model=build(ctx,ctx['train'],spec,'target');model.original_update_seconds_=time.perf_counter()-t
    model.original_label_seconds_=label(model);model.original_seconds_=model.original_update_seconds_+model.original_label_seconds_
    if hasattr(model,'alpha_grid_'):
        pd.DataFrame([{**metadata(ctx,spec,'lsc_alpha'),**row,'selected':row['alpha']==model.alpha} for row in model.alpha_grid_]).to_csv(Path(ctx['directory'])/f'alpha_target_{spec.key()}.csv',index=False)
    cached=copy(model);cached.views_=None;cached.compact_cache_=True
    if spec.pipeline=='LSC':cached.z_=None;cached.g_=None;cached.coders_=None;cached.alpha_public_=None
    else:cached.cross_=[[model.cross_[i][j] if j>=i else None for j in range(len(model.cross_))] for i in range(len(model.cross_))]
    with gzip.open(path,'wb',compresslevel=2) as f:pickle.dump(cached,f,protocol=5)
    return model

def shadows(ctx,spec):
    path=Path(ctx['directory'])/f'shadows_{spec.key()}.npz'
    if path.exists():
        with np.load(path) as data:statistics,masks=data['statistics'],data['membership']
    else:
        pool=[np.concatenate((a,b)) for a,b in zip(ctx['train'],ctx['never'])];m=anchor_count(ctx,spec)[0]
        masks=shadow_membership(len(pool[0]),ctx['n_shadows'],public_seed(ctx['seed'],'v5_shadow_halves'))
        stats=[]
        for j,inside in enumerate(masks):
            checkpoint=Path(ctx['directory'])/f'shadow_{spec.key()}_{j}.npz'
            if checkpoint.exists():
                with np.load(checkpoint) as saved:stats.append(saved['statistics'])
                continue
            model=build(ctx,[x[inside] for x in pool],spec,('shadow',j),fit_seed=public_seed(ctx['seed'],'v5_shadow',j),m=m)
            values=model.full_features(pool);stats.append(values)
            np.savez_compressed(checkpoint,statistics=values)
            model=None
            print(f'v6 shadow {ctx["dataset"]} seed={ctx["seed"]} {spec.key()} {j+1}/{ctx["n_shadows"]} complete',flush=True)
        statistics=np.stack(stats);np.savez_compressed(path,statistics=statistics,membership=masks)
    return all_calibrations(statistics,masks),select_from_shadows(statistics,masks)

def health(ctx,spec,model,study):
    counts=np.bincount(model.labels_,minlength=ctx['n_clusters'])
    return {**metadata(ctx,spec,study),**quality(model.labels_,ctx['truth']),**dict(alpha=getattr(model,'alpha',1.),occupied_clusters=int((counts>0).sum()),effective_clusters=int((counts>=.01*len(model.labels_)).sum()),
        converged=model.converged_,iterations=model.n_iter_,final_objective=model.objective_,max_membership=float(model.u_.max(1).mean()),
        seconds=model.original_seconds_,update_seconds=model.original_update_seconds_,label_seconds=model.original_label_seconds_)}

def conditions(original,seed,settings):
    n=len(original.labels_);order=np.random.default_rng(public_seed(seed,'deletion')).permutation(n)
    for setting,rate in settings:
        count=max(1,round(n*rate))
        if setting=='random':deleted=order[:count]
        else:
            gap=np.diff(np.sort(original.u_,axis=1)[:,-2:],axis=1).ravel();deleted=np.argsort(gap,kind='stable')[:count]
        yield setting,rate,np.asarray(deleted,int)

def audit(original,updated,remaining,base,setting,rate,method,cold=None):
    retained_samples=np.nan
    if updated.spec_.strategy=='RANDOM':
        retained_samples=not any(int(i) in updated.deleted_ for i in updated.anchor_ids_) and all(
            np.array_equal(a,x[updated.anchor_ids_]) for a,x in zip(updated.anchors_,original.views_))
        if not retained_samples:raise AssertionError('RANDOM anchor slots are not the same retained samples across views')
    if cold is None:cold=fixed_rebuild(updated,remaining);label(cold)
    matrix='g_' if updated.spec_.pipeline=='LSC' else 's0_'
    error=float(np.max(abs(getattr(updated,matrix)-getattr(cold,matrix))));identical=bool(np.array_equal(updated.labels_,cold.labels_))
    row=dict(**base,setting=setting,rate=rate,method=method,matrix=matrix,max_abs_diff=error,labels_identical=identical,anchors_are_retained_samples=retained_samples,passed=identical and error<1e-8)
    if not row['passed']:raise AssertionError(f'Exactness failure: {row}')
    return row,None

def cell_job(task):
    name,seed,spec,study,settings,attacked=task;directory=OUTPUT/'jobs'/f'{name}_{spec.prep}_50_{seed}';prefix=f'{study}_{spec.key()}'
    path=directory/f'{prefix}_pilot.csv';health_path=directory/f'{prefix}_health.csv'
    if path.exists() and health_path.exists():return str(path)
    ctx=prepare(name,seed,spec.prep)
    directory=Path(ctx['directory']);path=directory/f'{prefix}_pilot.csv';health_path=directory/f'{prefix}_health.csv'
    print(f'v6 {study} {name} seed={seed} {spec.key()} starting unfinished cell',flush=True)
    original=target(ctx,spec);base=metadata(ctx,spec,study);pd.DataFrame([health(ctx,spec,original,study)]).to_csv(health_path,index=False)
    if spec.pipeline=='LSC':
        from .lsc_study import oracle_target
        oracle_target(ctx,spec,original)
        if spec.strategy=='RANDOM' and all(np.intersect1d(deleted,original.anchor_ids_).size for _,_,deleted in conditions(original,seed,settings)):
            # Every requested batch rebuilds after an anchor hit; old codes are
            # never consulted on that branch. Prediction still uses coders.
            original.z_=None
    if spec.strategy=='NONPRIVATE' and spec.prep=='DI':
        row={**health(ctx,spec,original,study),**dict(method='FRESH-FIT',attack='selected',setting='baseline',rate=0.,n_deleted=0,headline=False,
            selected_attack='not evaluated',loso_auc_anchor=np.nan,loso_auc_full=np.nan,anchor_hit_fraction=0.,rows_recomputed=len(ctx['train'][0]))}
        pd.DataFrame([row]).to_csv(path,index=False);return str(path)
    cals,selection=shadows(ctx,spec) if attacked else (None,dict(selected_attack='not evaluated',loso_auc_anchor=np.nan,loso_auc_full=np.nan))
    n=len(ctx['train'][0]);pool=[np.concatenate((a,b)) for a,b in zip(ctx['train'],ctx['never'])];parts=[];audits=[]
    if spec.strategy=='NONPRIVATE':methods=['FRESH-RETRAIN'] if spec.prep=='DI' else ['FRESH-RETRAIN','LSC-DELETE','NO-UNLEARN'] if spec.pipeline=='LSC' else ['FRESH-RETRAIN','MATCHED-RETRAIN','ANCHOR-DOWNDATE','GRAPH-DOWNDATE','NO-UNLEARN']
    elif spec.strategy=='PUBLIC':methods=['FRESH-RETRAIN','LSC-DELETE' if spec.pipeline=='LSC' else 'ROW-DELETE','NO-UNLEARN']
    else:methods=['FRESH-RETRAIN','R-DELETE']+(['NO-UNLEARN'] if attacked else [])
    for setting,rate,deleted in conditions(original,seed,settings):
        case_path=directory/f'case_{prefix}_{setting}_{rate:g}.csv';exact_path=directory/f'exact_{prefix}_{setting}_{rate:g}.csv'
        if case_path.exists():
            parts.append(pd.read_csv(case_path))
            if exact_path.exists():audits.extend(pd.read_csv(exact_path).to_dict('records'))
            continue
        keep=np.ones(n,bool);keep[deleted]=False;remaining=[x[keep] for x in ctx['train']]
        t=time.perf_counter();fresh=build(ctx,remaining,spec,(study,'fresh',setting,rate),fit_seed=public_seed(seed,'fresh',setting,rate),m=original.n_anchors);fresh_update=time.perf_counter()-t;fresh_label=label(fresh)
        if spec.pipeline=='LSC':
            print(f'v6 lsc {name} seed={seed} {spec.key()} {rate:g} FRESH UPDATE={fresh_update:.3f}s alpha={fresh.alpha:g}',flush=True)
            fresh.z_=None
        prepared={};method_exact=None
        if spec.strategy=='RANDOM':
            t=time.perf_counter();rdelete=update(ctx,original,ctx['train'],deleted,'R-DELETE',(study,setting,rate,'R-DELETE'));u=time.perf_counter()-t;l=label(rdelete)
            if spec.pipeline=='LSC':rdelete.z_=None
            prepared['R-DELETE']=(rdelete,u,l);reference=fixed_rebuild(rdelete,remaining);label(reference)
        elif spec.strategy=='NONPRIVATE':
            t=time.perf_counter();reference=matched(ctx,original,ctx['train'],deleted,(study,'matched',setting,rate));u=time.perf_counter()-t;l=label(reference)
            prepared['MATCHED-RETRAIN']=(reference,u,l)
        else:
            reference=fresh if spec.pipeline=='LSC' else fixed_rebuild(original,remaining);label(reference)
        audit_reference=SimpleNamespace(g_=reference.g_,labels_=reference.labels_.copy()) if spec.pipeline=='LSC' and spec.strategy!='NONPRIVATE' else None
        if spec.pipeline=='LSC':
            reference=SimpleNamespace(labels_=reference.labels_.copy());prepared.pop('MATCHED-RETRAIN',None)
        noise=[]
        for j in range(5 if attacked else 0):
            checkpoint=directory/f'noise_{prefix}_{setting}_{rate:g}_{j}.npz'
            if spec.pipeline=='LSC' and checkpoint.exists():
                with np.load(checkpoint) as saved:noise.append(saved['labels'])
                continue
            model=build(ctx,remaining,spec,(study,'noise_floor',setting,rate,j),fit_seed=public_seed(seed,'noise_floor',setting,rate,j),m=original.n_anchors,spectral_seed=public_seed(seed,'noise_spectral',setting,rate,j));label(model);noise.append(model.labels_.copy())
            if spec.pipeline=='LSC':
                np.savez_compressed(checkpoint,labels=noise[-1])
                print(f'v6 lsc {name} seed={seed} {spec.key()} {rate:g} noise floor {j+1}/5 complete',flush=True)
            model=None
        floor=float(np.mean([adjusted_rand_score(a,b) for a,b in combinations(noise,2)])) if noise else np.nan;count=len(deleted);positive=deleted
        negative=np.arange(len(ctx['never'][0])) if setting=='random' else controls(original,ctx['never'],count,setting,public_seed(seed,'controls',rate));ids=np.r_[positive,n+negative];queries=[x[ids] for x in pool]
        fresh_attacks,fresh_raw=evaluate(fresh.full_features(queries),ids,count,cals,selection) if attacked else ({'selected':dict(lira_auc=np.nan,tpr_at_1fpr=np.nan,tpr_at_5fpr=np.nan)}, {})
        block=[];case_audits=[];score_arrays={'n_positive':np.array(count),'ids':ids}
        for method in methods:
            if method=='FRESH-RETRAIN':model,u,l=fresh,fresh_update,fresh_label
            elif method in prepared:model,u,l=prepared[method]
            else:
                t=time.perf_counter();model=update(ctx,original,ctx['train'],deleted,method,(study,setting,rate,method));u=time.perf_counter()-t;l=label(model)
            if spec.pipeline=='LSC':model.z_=None
            if method in ('R-DELETE','ROW-DELETE','LSC-DELETE') and setting=='random' and rate in (.05,.1):
                record,_=audit(original,model,remaining,base,setting,rate,method,cold=audit_reference);case_audits.append(record)
            metric=quality(model.labels_,ctx['truth'][keep]);simple=membership_attack(model,[x[positive] for x in ctx['train']],[x[negative] for x in ctx['never']],public_seed(seed,'simple',rate)) if attacked else {}
            scores,raw=(fresh_attacks,fresh_raw) if method=='FRESH-RETRAIN' else evaluate(model.full_features(queries),ids,count,cals,selection) if attacked else (fresh_attacks,{})
            if attacked:score_arrays[method]=raw['selected']
            fm=adjusted_rand_score(model.labels_,reference.labels_);ff=adjusted_rand_score(model.labels_,fresh.labels_);events=getattr(model,'events_',[])
            hits=sum(e['anchor_hit'] for e in events);initial_hits=sum(int(i) in getattr(original,'anchor_slots_',{}) for i in deleted)
            rebuilt=int(keep.sum()) if method in ('FRESH-RETRAIN','MATCHED-RETRAIN','ANCHOR-DOWNDATE') else sum(e['rows_recomputed'] for e in events)
            rebuilt_views=rebuilt*len(ctx['train']) if method in ('FRESH-RETRAIN','MATCHED-RETRAIN','ANCHOR-DOWNDATE') else sum(e['view_rows_recomputed'] for e in events)
            counts=np.bincount(model.labels_,minlength=ctx['n_clusters']);seconds=u+l
            for attack,inference in scores.items():
                ref=fresh_attacks[attack]
                block.append({**base,**selection,**model.profile_,**metric,**simple,**inference,**dict(setting=setting,rate=rate,method=method,attack=attack,
                    drop_view=-1,n_deleted=len(deleted),budget=int(method=='ANCHOR-DOWNDATE'),fidelity_ari=ff,fidelity_ari_matched=fm,
                    fidelity=ff if spec.strategy=='PUBLIC' else fm,fidelity_reference='fresh' if spec.strategy=='PUBLIC' else 'resulting_anchors' if spec.strategy=='RANDOM' else 'matched',
                    noise_floor_ari=floor,fidelity_vs_noise=float(np.mean([adjusted_rand_score(model.labels_,a) for a in noise])) if noise else np.nan,
                    n_iter=model.n_iter_,iterations=model.n_iter_,converged=model.converged_ if method!='NO-UNLEARN' else False,final_objective=model.objective_,
                    occupied_clusters=int((counts>0).sum()),effective_clusters=int((counts>=.01*keep.sum()).sum()),max_membership=float(model.u_.max(1).mean()),
                    seconds=seconds,update_seconds=u,label_seconds=l,update_label_seconds=seconds,speedup=(fresh_update+fresh_label)/max(seconds,1e-12),
                    speedup_vs_own_fresh=(fresh_update+fresh_label)/max(seconds,1e-12),speedup_matched=np.nan,n_rechecked=getattr(model,'n_rechecked_',0),n_recheck_evaluations=0,
                    n_graph_rows=sum(e['rows_recomputed'] for e in events) if method in ('R-DELETE','ROW-DELETE','GRAPH-DOWNDATE') else int(keep.sum()),
                    n_view_graph_rows=sum(e['view_rows_recomputed'] for e in events),trigger_rate=float(hits>0),
                    anchor_hit_fraction=hits/len(deleted) if method=='R-DELETE' else initial_hits/len(deleted),initial_anchor_hit_fraction=initial_hits/len(deleted),
                    rows_recomputed=rebuilt,view_rows_recomputed=rebuilt_views,
                    retained_row_reads=getattr(model,'retained_row_reads_',np.nan),retained_feature_reads=getattr(model,'retained_feature_reads_',np.nan),
                    excess_auc_vs_fresh=inference['lira_auc']-ref['lira_auc'],excess_tpr_at_1fpr=inference['tpr_at_1fpr']-ref['tpr_at_1fpr'],
                    alpha=getattr(model,'alpha',1.),dispatcher_path=getattr(model,'dispatcher_path_','full_fit' if method=='FRESH-RETRAIN' else 'baseline'),
                    headline=study=='main' and setting=='random' and rate in (.05,.1),calibrated=False,fit_seed=model.fit_seed_,spectral_seed=model.seed)})
        if attacked:np.savez_compressed(directory/f'scores_{prefix}_{setting}_{rate:g}.npz',**score_arrays)
        frame=pd.DataFrame(block);frame.to_csv(case_path,index=False);parts.append(frame)
        if case_audits:pd.DataFrame(case_audits).to_csv(exact_path,index=False);audits.extend(case_audits)
        print(f'v6 {study} {name} seed={seed} {spec.key()} {setting} {rate:g} complete',flush=True)
    pd.concat(parts,ignore_index=True).to_csv(path,index=False)
    if audits:pd.DataFrame(audits).to_csv(directory/f'{prefix}_exact.csv',index=False)
    return str(path)

def run_tasks(tasks):
    with ProcessPoolExecutor(max_workers=4) as ex:return list(ex.map(cell_job,tasks))

def sweep_job(task):
    name,seed=task;rows=[]
    for prep in ('DI','PUBLIC'):
        ctx=prepare(name,seed,prep);path=Path(ctx['directory'])/'m_sweep.csv'
        if path.exists():rows.extend(pd.read_csv(path).to_dict('records'));continue
        local=[]
        for multiple in (5,10,20,40):
            spec=Spec('RANDOM',prep,multiple);t=time.perf_counter();model=build(ctx,ctx['train'],spec,'m_sweep');u=time.perf_counter()-t;l=label(model)
            local.append({**metadata(ctx,spec,'m_sweep'),**quality(model.labels_,ctx['truth']),**dict(update_seconds=u,label_seconds=l,seconds=u+l,occupied_clusters=len(np.unique(model.labels_)))})
        pd.DataFrame(local).to_csv(path,index=False);rows.extend(local)
    return pd.DataFrame(rows)

def run_main():
    run_tasks([(name,seed,spec,'main',SETTINGS,True) for name in MAIN for seed in seeds(name) for spec in MAIN_SPECS])
    from .lsc_study import run_lsc
    run_lsc()
    from .singles import run_singles
    run_singles()
