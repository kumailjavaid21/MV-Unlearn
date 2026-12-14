from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import numpy as np
import pandas as pd
from ..v3.anchors import public_seed
from .protocol import OUTPUT,LARGE,prepare,seeds
from .factory import Spec,build,matched,update,label
from .graph import coupled_rebuild

def scaling_job(task):
    name,seed=task;public=prepare(name,seed,'PUBLIC');di=prepare(name,seed,'DI');path=Path(public['directory'])/'scaling_rows_v6.csv'
    if path.exists():return str(path)
    full=len(public['train'][0]);sizes=sorted(set(n for n in (2000,4000,8000,16000,full) if n<=full));order=np.random.default_rng(public_seed(seed,'v5_scaling_nested')).permutation(full);records=[]
    for n in sizes:
        checkpoint=Path(public['directory'])/f'scaling_n{n}_v6.csv'
        if checkpoint.exists():records.extend(pd.read_csv(checkpoint).to_dict('records'));continue
        first_record=len(records)
        contexts={}
        for prep,ctx in [('PUBLIC',public),('DI',di)]:
            contexts[prep]=dict(ctx,train=[x[order[:n]] for x in ctx['train']],truth=ctx['truth'][order[:n]])
        originals={}
        for spec in (Spec('NONPRIVATE','PUBLIC',20),Spec('PUBLIC','PUBLIC',20),Spec('RANDOM','DI',20)):
            ctx=contexts[spec.prep];m=min(20*ctx['n_clusters'],400,1000,len(ctx['public'][0])//2 if spec.strategy=='PUBLIC' else 1000)
            originals[spec.strategy]=build(ctx,ctx['train'],spec,('scaling',n,'target'),m=m)
        chosen=np.random.default_rng(public_seed(seed,'v5_scaling_single',n)).choice(n,50,replace=False)
        requests=[('single',j,np.array([x])) for j,x in enumerate(chosen)]+[(f'batch_{round(100*rate)}pct',0,np.random.default_rng(public_seed(seed,'v5_scaling_batch',n)).permutation(n)[:max(1,round(rate*n))]) for rate in (.01,.05,.1)]
        for kind,j,deleted in requests:
            entries=[];ctx=contexts['PUBLIC'];views=ctx['train'];keep=np.ones(n,bool);keep[deleted]=False
            for method in ('MATCHED-RETRAIN','FRESH-RETRAIN','ANCHOR-DOWNDATE'):
                t=time.perf_counter()
                if method=='MATCHED-RETRAIN':model=matched(ctx,originals['NONPRIVATE'],views,deleted,('scaling',n,kind,j,'matched'))
                elif method=='FRESH-RETRAIN':model=build(ctx,[x[keep] for x in views],Spec('NONPRIVATE','PUBLIC',20),('scaling',n,kind,j,'fresh'),fit_seed=public_seed(seed,'v5_scaling_fresh',n,kind,j),m=originals['NONPRIVATE'].n_anchors)
                else:model=update(ctx,originals['NONPRIVATE'],views,deleted,method,('scaling',n,kind,j,method))
                seconds=time.perf_counter()-t;label_seconds=label(model);entries.append(('NONPRIVATE',method,model,seconds,label_seconds))
            for strategy,method in [('PUBLIC','ROW-DELETE'),('RANDOM','R-DELETE')]:
                ctx=contexts['DI' if strategy=='RANDOM' else 'PUBLIC'];t=time.perf_counter()
                model=update(ctx,originals[strategy],ctx['train'],deleted,method,('scaling',n,kind,j,method));seconds=time.perf_counter()-t
                label_seconds=label(model);entries.append((strategy,method,model,seconds,label_seconds))
            for strategy in ('PUBLIC','RANDOM'):
                ctx=contexts['DI' if strategy=='RANDOM' else 'PUBLIC'];spec=Spec(strategy,ctx['prep'],20);t=time.perf_counter()
                model=build(ctx,[x[keep] for x in ctx['train']],spec,('scaling',n,kind,j,strategy,'fresh'),fit_seed=public_seed(seed,'v5_scaling_fresh',n,kind,j),m=originals[strategy].n_anchors)
                seconds=time.perf_counter()-t;ls=label(model);entries.append((strategy,'OWN-FRESH',model,seconds,ls))
            for strategy,method,changed,_,_ in list(entries):
                if method not in ('ROW-DELETE','R-DELETE'):continue
                t=time.perf_counter();model=coupled_rebuild(changed);seconds=time.perf_counter()-t;ls=label(model)
                entries.append((strategy,'OWN-REBUILD',model,seconds,ls))
            mr=entries[0];fr=entries[1]
            for strategy,method,model,seconds,label_seconds in entries:
                events=getattr(model,'events_',[]);hits=sum(e['anchor_hit'] for e in events)
                records.append({**model.profile_,**dict(dataset=name,seed=seed,n_train=n,n_full=full,n_anchors=model.n_anchors,
                    multiple=20,capacity_policy='fixed_min_20c_400',dispatcher_path=getattr(model,'dispatcher_path_','full_fit'),prep='DI' if strategy=='RANDOM' else 'PUBLIC',strategy=strategy,method=method,request_type=kind,request=j,n_deleted=len(deleted),
                    update_seconds=seconds,label_seconds=label_seconds,seconds=seconds+label_seconds,update_label_seconds=seconds+label_seconds,
                    anchor_hit=bool(hits),anchor_hit_fraction=hits/len(deleted),rows_recomputed=getattr(model,'rows_recomputed_',sum(e['rows_recomputed'] for e in events)),
                    view_rows_recomputed=getattr(model,'view_rows_recomputed_',sum(e['view_rows_recomputed'] for e in events)),retained_row_reads=getattr(model,'retained_row_reads_',np.nan),
                    retained_feature_reads=getattr(model,'retained_feature_reads_',np.nan),speedup_update_vs_matched=mr[3]/seconds,
                    speedup_update_vs_fresh=fr[3]/seconds,speedup_total_vs_matched=(mr[3]+mr[4])/(seconds+label_seconds),
                    speedup_total_vs_fresh=(fr[3]+fr[4])/(seconds+label_seconds))})
        pd.DataFrame(records[first_record:]).to_csv(checkpoint,index=False)
        print(f'v6 scaling {name} seed={seed} n={n} complete',flush=True)
    pd.DataFrame(records).to_csv(path,index=False);return str(path)

def run_scaling():
    tasks=[(name,seed) for name in LARGE for seed in seeds(name)]
    from .warm import warm_graph
    with ProcessPoolExecutor(max_workers=4,initializer=warm_graph) as ex:paths=list(ex.map(scaling_job,tasks))
    frame=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
    # Full baseline calls rebuild every retained row; only deletion methods use
    # the per-hit event counters. Normalise cached measurements as well.
    full=frame.strategy.eq('NONPRIVATE')|frame.method.isin(['OWN-FRESH','OWN-REBUILD']);frame.loc[full,'rows_recomputed']=frame.loc[full,'n_train']-frame.loc[full,'n_deleted']
    from .protocol import SPECS
    frame.loc[full,'view_rows_recomputed']=frame.loc[full].apply(lambda r:r.rows_recomputed*SPECS[r.dataset][1],axis=1)
    frame.loc[full,'retained_feature_reads']=frame.loc[full,'view_rows_recomputed']
    frame.to_csv(OUTPUT/'scaling_v6.csv',index=False)
    rows=[]
    for values,g in frame.groupby(['dataset','n_train','n_full','strategy','method','request_type']):
        base=dict(zip(['dataset','n_train','n_full','strategy','method','request_type'],values));base['n_anchors']=g.n_anchors.iloc[0]
        for mode,column in [('UPDATE','update_seconds'),('UPDATE+LABEL','seconds')]:
            hit=g[g.anchor_hit];nonhit=g[~g.anchor_hit]
            rows.append(dict(**base,timing_mode=mode,mean_ms=1000*g[column].mean(),median_ms=1000*g.groupby('seed')[column].median().median(),
                seed_mean_std_ms=1000*g.groupby('seed')[column].mean().std(),seed_median_std_ms=1000*g.groupby('seed')[column].median().std(),
                anchor_hit_fraction=g.anchor_hit_fraction.mean(),hit_median_ms=1000*hit[column].median(),nonhit_median_ms=1000*nonhit[column].median(),n_requests=len(g)))
    summary=pd.DataFrame(rows);keys=['dataset','n_train','request_type','timing_mode']
    for method,prefix in [('MATCHED-RETRAIN','matched'),('FRESH-RETRAIN','fresh')]:
        reference=summary[summary.method.eq(method)&summary.strategy.eq('NONPRIVATE')][keys+['mean_ms','median_ms']].rename(columns={'mean_ms':prefix+'_mean_ms','median_ms':prefix+'_median_ms'})
        summary=summary.merge(reference,on=keys,how='left');summary['mean_ratio_vs_'+prefix]=summary[prefix+'_mean_ms']/summary.mean_ms;summary['median_ratio_vs_'+prefix]=summary[prefix+'_median_ms']/summary.median_ms
    own=summary[summary.method.eq('OWN-REBUILD')][keys+['strategy','mean_ms','median_ms']].rename(columns={'mean_ms':'own_mean_ms','median_ms':'own_median_ms'})
    summary=summary.merge(own,on=keys+['strategy'],how='left');summary['mean_ratio_vs_own']=summary.own_mean_ms/summary.mean_ms;summary['median_ratio_vs_own']=summary.own_median_ms/summary.median_ms
    slopes=[]
    for values,g in summary.groupby(['dataset','strategy','method','request_type','timing_mode']):
        base=dict(zip(['dataset','strategy','method','request_type','timing_mode'],values))
        slopes.append(dict(**base,median_slope=float(np.polyfit(np.log(g.n_train),np.log(g.median_ms),1)[0]),mean_slope=float(np.polyfit(np.log(g.n_train),np.log(g.mean_ms),1)[0])))
    slopes=pd.DataFrame(slopes);slopes.to_csv(OUTPUT/'scaling_slopes.csv',index=False)
    summary=summary.merge(slopes,on=['dataset','strategy','method','request_type','timing_mode']);summary.to_csv(OUTPUT/'scaling_summary.csv',index=False)
    pd.read_csv(OUTPUT.parent/'v5/scaling_v5.csv').to_csv(OUTPUT/'v5_growing_cap_scaling.csv',index=False)
    pd.read_csv(OUTPUT.parent/'v5/scaling_summary.csv').to_csv(OUTPUT/'v5_scaling_summary.csv',index=False)
    pd.read_csv(OUTPUT.parent/'v5/scaling_slopes.csv').to_csv(OUTPUT/'v5_scaling_slopes.csv',index=False)
    return summary
