from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pickle
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score
from .fuzzy import MVFCM
from .anchor import MVAnchor
from .references import fresh, matched, fuzzy_update
from .downdate import anchor_update, enrich_graph_cache
from .prepare import fit_info

def scaling_job(directory):
    directory=Path(directory)
    destination=directory/'scaling_rows.csv'
    if destination.exists(): return str(destination)
    with (directory/'context.pkl').open('rb') as f: ctx=pickle.load(f)
    seed=ctx['seed']; full=ctx['train']; n_all=len(full[0])
    sizes=sorted(set(n for n in (500,1000,2000,n_all) if n<=n_all))
    order=np.random.default_rng(seed+90000).permutation(n_all)
    rows=[]; diagnostics=[]
    for n in sizes:
        train=[x[order[:n]] for x in full]
        deleted=np.sort(np.random.default_rng(seed+91000).permutation(n)[:max(1,round(.05*n))])
        keep=np.ones(n,bool); keep[deleted]=False
        for model_name in ('MVFCM','MVAG'):
            fuzzy=model_name=='MVFCM'
            original=(MVFCM(ctx['n_clusters'],seed,m=ctx['fuzzy'].m) if fuzzy else
                      MVAnchor(ctx['n_clusters'],seed,n_anchors=min(200,n//5))).fit(train)
            diagnostics.append(dict(dataset=ctx['dataset'],target_seed=seed,n_train=n,**fit_info(original,'scaling_original')))
            if not fuzzy: enrich_graph_cache(original,train)
            remaining=[x[keep] for x in train]
            t=time.perf_counter(); ref_fresh=fresh(original,remaining); fresh_seconds=time.perf_counter()-t
            diagnostics.append(dict(dataset=ctx['dataset'],target_seed=seed,n_train=n,**fit_info(ref_fresh,'scaling_fresh',seconds=fresh_seconds)))
            t=time.perf_counter(); ref_matched=matched(original,train,deleted); matched_seconds=time.perf_counter()-t
            diagnostics.append(dict(dataset=ctx['dataset'],target_seed=seed,n_train=n,**fit_info(ref_matched,'scaling_matched',seconds=matched_seconds)))
            methods=[('WARM-START',0),('STAT-DOWNDATE',3)] if fuzzy else [('WARM-START',0),('GRAPH-DOWNDATE',0),('ANCHOR-DOWNDATE',1),('ANCHOR-DOWNDATE',3)]
            for method,budget in methods:
                t=time.perf_counter()
                updated=(fuzzy_update(original,train,deleted,method=method,budget=budget or 3) if fuzzy else
                         anchor_update(original,train,deleted,method=method,budget=budget or 1))
                seconds=time.perf_counter()-t
                diagnostics.append(dict(dataset=ctx['dataset'],target_seed=seed,n_train=n,**fit_info(updated,method,budget=budget,seconds=seconds)))
                rows.append(dict(dataset=ctx['dataset'],seed=seed,model=model_name,n_train=n,n_anchors=original.n_anchors if not fuzzy else 0,
                    method=method,budget=budget,rate=.05,n_deleted=len(deleted),seconds=seconds,fresh_seconds=fresh_seconds,
                    matched_seconds=matched_seconds,speedup=fresh_seconds/seconds,speedup_matched=matched_seconds/seconds,
                    fidelity_ari_matched=adjusted_rand_score(updated.labels_,ref_matched.labels_),n_rechecked=getattr(updated,'n_rechecked_',0),
                    converged=updated.converged_,iterations=updated.n_iter_,final_objective=updated.objective_))
        print(f'Scaling {ctx["dataset"]} seed={seed} n={n} complete',flush=True)
    pd.DataFrame(rows).to_csv(destination,index=False)
    pd.DataFrame(diagnostics).to_csv(directory/'scaling_fit_diagnostics.csv',index=False)
    return str(destination)

def run_scaling(output,workers):
    import subprocess,sys
    from ..data.fetch_data import ROOT
    subprocess.run([sys.executable,'-m','pytest','-q'],cwd=ROOT,check=True)
    health=pd.read_csv(output/'base_health.csv')
    largest=health.sort_values('n_train').iloc[-1].dataset
    directories=[Path(output)/'jobs'/f'{largest}_{seed}' for seed in range(5)]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        paths=list(executor.map(scaling_job,map(str,directories)))
    frame=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
    assert len(frame)==120 and not frame.duplicated(['seed','model','n_train','method','budget']).any()
    frame.to_csv(output/'scaling_results.csv',index=False)
    diagnostics=pd.concat([pd.read_csv(d/'scaling_fit_diagnostics.csv') for d in directories],ignore_index=True)
    diagnostics.to_csv(output/'scaling_fit_diagnostics.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    for ax,model in zip(axes,['MVFCM','MVAG']):
        part=frame[frame.model==model]
        for (method,budget),group in part.groupby(['method','budget']):
            label=method+(f' T={budget}' if method=='STAT-DOWNDATE' else f' L={budget}' if method=='ANCHOR-DOWNDATE' else '')
            stats=group.groupby('n_train').speedup_matched.agg(['mean','std'])
            ax.errorbar(stats.index,stats['mean'],yerr=stats['std'],marker='o',capsize=3,label=label)
        ax.set(xlabel='Training samples',ylabel='Speed-up vs matched retrain (mean ± SD)',title=model,yscale='log')
        ax.legend(fontsize=8); ax.axhline(1,color='grey',ls='--')
    fig.suptitle(f'{largest}: 5% random deletion, five seeds')
    fig.savefig(output/'scaling.png',dpi=160); plt.close(fig)
    (output/'SCALING.md').write_text(f'## Scaling check\n\nLargest available dataset: {largest}. Training sizes: {sorted(frame.n_train.unique())}. Five seeds, 5% random deletion; {len(frame)} timing rows.\n\nPreprocessing and m use the original 80% training fit and are frozen. Subsets are seeded and nested. The anchor count is min(200,floor(n/5)) for each training size, then held fixed within that deletion comparison. STAT uses T=3; ANCHOR uses L=1 and L=3. scaling_results.csv retains speed-up denominators for both fresh and matched retraining. scaling.png uses the matched denominator.\n',encoding='utf-8')
    print(f'Scaling complete: {len(frame)} rows on {largest}',flush=True)
    subprocess.run([sys.executable,'-m','pytest','-q'],cwd=ROOT,check=True)
    return frame
