from copy import copy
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
from .protocol import OUTPUT,prepare
from .anchors import STRATEGIES,key,public_seed,epsilon
from .factory import build,matched_np,update
from .graph import GraphModel,PROFILE,STATS_VERSION
from .training import shadows
from .attacks import controls
from ..v2.lira import attack_metrics

def save_table(records,path):
    pd.DataFrame(records).to_csv(path,index=False)

def conditions(model,seed):
    n=len(model.labels_); random=np.random.default_rng(public_seed(seed,'deletion')).permutation(n)
    for rate in (.01,.05,.1):
        count=max(1,round(n*rate)); yield 'random',rate,np.sort(random[:count])
    gap=np.diff(np.sort(model.u_,axis=1)[:,-2:],axis=1).ravel()
    yield 'adversarial',.05,np.sort(np.argsort(gap,kind='stable')[:max(1,round(n*.05))])

def fixed_rebuild(original,remaining):
    model=GraphModel(original.n_clusters,original.seed,original.anchors_).fit(remaining)
    for name in ('strategy_','rho_','g_scale_','fit_seed_','anchor_state_'):
        setattr(model,name,getattr(original,name))
    return model

def original_model(ctx,strategy,rho,g_scale,directory,record):
    path=directory/f'target_{key(strategy,rho,g_scale)}.pkl'
    if path.exists():
        with path.open('rb') as f:cached=pickle.load(f)
        if getattr(cached,'stats_version_',None)==STATS_VERSION:return cached
    t=time.perf_counter(); model=build(ctx,ctx['train'],strategy,rho,g_scale,scope='target')
    model.original_seconds_=time.perf_counter()-t
    record(model,'ORIGINAL',seconds=model.original_seconds_)
    with path.open('wb') as f:pickle.dump(model,f,protocol=5)
    return model

def run_job(dataset,seed):
    ctx=prepare(dataset,seed); directory=OUTPUT/'jobs'/f'{dataset}_{seed}'
    done=directory/'complete.json'
    if done.exists() and json.loads(done.read_text()).get('stats_version')==STATS_VERSION:return str(directory)
    start=time.perf_counter(); results=[]; profiles=[]; localities=[]; health=[]; fits=[]
    work_version=directory/'work_version.json'
    resume=work_version.exists() and json.loads(work_version.read_text()).get('stats_version')==STATS_VERSION
    for name,records in [('pilot_rows.csv',results),('profile_rows.csv',profiles),('locality_rows.csv',localities),('health_rows.csv',health),('fit_rows.csv',fits)]:
        if resume and (directory/name).exists():records.extend(pd.read_csv(directory/name).to_dict('records'))
    work_version.write_text(json.dumps(dict(stats_version=STATS_VERSION)))
    train,never=ctx['train'],ctx['never']; pool=[np.concatenate((t,n)) for t,n in zip(train,never)]
    np_times={}; n=len(train[0]); c=ctx['n_clusters']; m=ctx['n_anchors']
    for strategy,rho,g_scale in STRATEGIES:
        skey=key(strategy,rho,g_scale)
        common=dict(dataset=dataset,seed=seed,model='MVAG',strategy=strategy,rho=rho,g_scale=g_scale,n_anchors=m,
                    epsilon=epsilon(rho) if strategy=='DP' else np.nan,chosen_m=np.nan,n_train=n,n_never=len(never[0]),n_shadows=ctx['n_shadows'])
        current=dict(setting='baseline',rate=0.)
        def record(model,method,seconds=np.nan,**extra):
            record_data=dict(**common,**current,method=method,fit_seed=model.fit_seed_,spectral_seed=model.seed,
                iterations=model.n_iter_,converged=model.converged_,final_objective=model.objective_,seconds=seconds,
                **{k:model.profile_.get(k,0) for k in PROFILE+['fusion_iterations']},**extra)
            fits.append(record_data)
            if method!='shadow':profiles.append(record_data)
        original=original_model(ctx,strategy,rho,g_scale,directory,record)
        if not any(r['strategy']==strategy and r['rho']==rho and r['g_scale']==g_scale for r in health):
            counts=np.bincount(original.labels_,minlength=c)
            health.append(dict(**common,**quality(original.labels_,ctx['truth']),converged=original.converged_,iterations=original.n_iter_,
                final_objective=original.objective_,occupied_clusters=int((counts>0).sum()),effective_clusters=int((counts>=.01*n).sum()),
                max_membership=float(original.u_.max(1).mean()),seconds=original.original_seconds_))
        calibration=shadows(ctx,strategy,rho,g_scale,directory,record=record)
        save_table(fits,directory/'fit_rows.csv')
        for setting,rate,deleted in conditions(original,seed):
            expected=12 if strategy=='NONPRIVATE' else 6
            existing=[r for r in results if r['strategy']==strategy and r['rho']==rho and r['g_scale']==g_scale and r['setting']==setting and r['rate']==rate]
            if len(existing)==expected:
                if strategy=='NONPRIVATE':
                    np_times[(setting,rate)]=next(r['seconds'] for r in existing if r['method']=='MATCHED-RETRAIN')
                continue
            if existing:raise RuntimeError('Incomplete setting found; preserve files and resolve before resuming')
            current=dict(setting=setting,rate=rate)
            keep=np.ones(n,bool); keep[deleted]=False; remaining=[x[keep] for x in train]
            fresh_seed=public_seed(seed,'fresh',setting,rate)
            t=time.perf_counter(); fresh=build(ctx,remaining,strategy,rho,g_scale,fresh_seed,scope=('fresh',setting,rate))
            fresh_seconds=time.perf_counter()-t; record(fresh,'FRESH-RETRAIN',fresh_seconds)
            if strategy=='NONPRIVATE':
                t=time.perf_counter(); matched=matched_np(ctx,original,train,deleted); matched_seconds=time.perf_counter()-t
                np_times[(setting,rate)]=matched_seconds; record(matched,'MATCHED-RETRAIN',matched_seconds)
            elif strategy=='Q':
                t=time.perf_counter(); matched=build(ctx,remaining,'Q',g_scale=g_scale,fit_seed=original.fit_seed_,scope=('matched',setting,rate),
                                                   initial=original.anchor_state_['initial'],offsets=original.anchor_state_['offsets'])
                matched_seconds=time.perf_counter()-t; record(matched,'CONDITIONAL-REFERENCE',matched_seconds)
            else:
                t=time.perf_counter(); matched=fixed_rebuild(original,remaining); matched_seconds=time.perf_counter()-t
                record(matched,'CONDITIONAL-REFERENCE',matched_seconds)
            noise_labels=[]
            for j in range(5):
                noise_seed_public=public_seed(seed,'noise_floor',setting,rate,j)
                noise=build(ctx,remaining,strategy,rho,g_scale,noise_seed_public,scope=('noise_floor',setting,rate,j),
                            spectral_seed=public_seed(seed,'noise_spectral',setting,rate,j))
                noise_labels.append(noise.labels_.copy()); record(noise,'NOISE-FLOOR',noise_index=j)
            floor=float(np.mean([adjusted_rand_score(a,b) for a,b in combinations(noise_labels,2)]))
            count=min(len(deleted),len(never[0])); positive=deleted[:count]
            negative=controls(original,never,count,setting,public_seed(seed,'controls',rate))
            ids=np.r_[positive,n+negative]; queries=[x[ids] for x in pool]
            methods=['FRESH-RETRAIN','MATCHED-RETRAIN','WARM-START','ANCHOR-DOWNDATE','GRAPH-DOWNDATE','NO-UNLEARN'] if strategy=='NONPRIVATE' else ['FRESH-RETRAIN','Q-DELETE' if strategy=='Q' else 'ROW-DELETE','NO-UNLEARN']
            fresh_attacks={}; block=[]
            for method in methods:
                trigger=False
                if method=='FRESH-RETRAIN':model,seconds=fresh,fresh_seconds
                elif method=='MATCHED-RETRAIN':model,seconds=matched,matched_seconds
                else:
                    t=time.perf_counter(); model,trigger,locality=update(ctx,original,train,deleted,method,scope=('delete',setting,rate,method))
                    seconds=time.perf_counter()-t; record(model,method,seconds)
                    localities.extend(dict(**common,**current,method=method,**r) for r in locality)
                metrics=quality(model.labels_,ctx['truth'][keep])
                simple=membership_attack(model,[x[positive] for x in train],[x[negative] for x in never],public_seed(seed,'simple',rate))
                values=model.full_features(queries)
                fidelity_matched=adjusted_rand_score(model.labels_,matched.labels_)
                fidelity_fresh=adjusted_rand_score(model.labels_,fresh.labels_)
                for attack,cal in calibration.items():
                    selected=values[:,[0]] if attack=='anchor' else values
                    inference=attack_metrics(cal.score(selected,ids),count)
                    if method=='FRESH-RETRAIN':fresh_attacks[attack]=inference
                    base=fresh_attacks[attack]
                    block.append(dict(**common,setting=setting,rate=rate,drop_view=-1,n_deleted=len(deleted),method=method,
                        budget=1 if method=='ANCHOR-DOWNDATE' else 0,attack=attack,**metrics,**simple,**inference,
                        fidelity_ari=fidelity_fresh,fidelity_ari_matched=fidelity_matched,
                        fidelity=fidelity_fresh if strategy in ('PUBLIC','DP') else fidelity_matched,
                        fidelity_reference='fresh' if strategy in ('PUBLIC','DP') else 'matched',
                        membership_error=np.nan,centre_shift=np.nan,membership_error_matched=np.nan,centre_shift_matched=np.nan,
                        noise_floor_ari=floor,fidelity_vs_noise=float(np.mean([adjusted_rand_score(model.labels_,a) for a in noise_labels])),
                        n_iter=model.n_iter_,iterations=model.n_iter_,converged=model.converged_ if method!='NO-UNLEARN' else False,
                        final_objective=model.objective_,effective_clusters=int((np.bincount(model.labels_,minlength=c)>=.01*keep.sum()).sum()),
                        max_membership=float(model.u_.max(1).mean()),seconds=seconds,speedup=fresh_seconds/max(seconds,1e-12),
                        speedup_matched=matched_seconds/max(seconds,1e-12),speedup_vs_np_matched=np_times[(setting,rate)]/max(seconds,1e-12),
                        speedup_vs_own_fresh=fresh_seconds/max(seconds,1e-12),n_rechecked=getattr(model,'n_rechecked_',0),
                        n_recheck_evaluations=0,n_graph_rows=0 if method in ('ROW-DELETE','GRAPH-DOWNDATE') else int(keep.sum()),
                        n_view_graph_rows=0 if method in ('ROW-DELETE','GRAPH-DOWNDATE') else int(keep.sum()),trigger_rate=float(trigger),
                        excess_auc_vs_fresh=inference['lira_auc']-base['lira_auc'],excess_tpr_at_1fpr=inference['tpr_at_1fpr']-base['tpr_at_1fpr'],
                        epsilon_deleted=epsilon(rho,k=len(deleted)) if strategy=='DP' else np.nan,
                        headline=setting=='random' and rate in (.05,.1),calibrated=False,
                        **{k:model.profile_.get(k,0) for k in PROFILE+['fusion_iterations']}))
            results.extend(block)
            for filename,records in [('pilot_rows.csv',results),('profile_rows.csv',profiles),('locality_rows.csv',localities),('health_rows.csv',health),('fit_rows.csv',fits)]:
                if records:save_table(records,directory/filename)
            print(f'v3 {dataset} seed={seed} {skey} {setting} {rate:g} complete',flush=True)
    done.write_text(json.dumps(dict(wall_seconds=time.perf_counter()-start,rows=len(results),stats_version=STATS_VERSION)))
    return str(directory)
