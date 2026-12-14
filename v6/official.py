from pathlib import Path
import json,subprocess,time
import numpy as np
import pandas as pd
from scipy.io import savemat,loadmat
from ..eval.metrics import quality
from .protocol import OUTPUT,ROOT,MAIN,LSC_DATA,ALPHAS,prepare,seeds
from .lsc import LSCModel

def export(name,seed):
    ctx=prepare(name,seed);directory=OUTPUT/'matlab_inputs';directory.mkdir(exist_ok=True);path=directory/f'{name}_{seed}.mat'
    if not path.exists():
        x=np.empty((len(ctx['train']),1),object)
        for v,a in enumerate(ctx['train']):x[v,0]=a
        savemat(path,dict(X=x,y=ctx['truth']+1,c=ctx['n_clusters'],seed=seed),do_compression=False)
    return ctx,path

def matlab_task(name,seed,kind='lmvsc'):
    ctx,path=export(name,seed);directory=OUTPUT/'matlab_jobs'/f'{kind}_{name}_{seed}';directory.mkdir(parents=True,exist_ok=True)
    done=directory/'done.json'
    if done.exists() and json.loads(done.read_text())['status'] in ('complete','timeout'):return json.loads(done.read_text())
    command=['matlab','-batch',f"addpath('{(ROOT/'v6').as_posix()}');run_v6_official('{path.as_posix()}','{directory.as_posix()}','{kind}');"]
    start=time.perf_counter()
    attempt=1
    while (directory/f'matlab_attempt_{attempt}.log').exists():attempt+=1
    with (directory/f'matlab_attempt_{attempt}.log').open('w',encoding='utf-8') as log:
        try:
            process=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            code=process.wait(timeout=7200 if kind=='rcagl' else 14400)
            status='complete' if code==0 else 'failed'
        except subprocess.TimeoutExpired:
            subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],stdout=log,stderr=log);process.wait();status='timeout'
    result=dict(dataset=name,seed=seed,kind=kind,status=status,seconds=time.perf_counter()-start)
    done.write_text(json.dumps(result,indent=2));return result

def run_validation():
    rows=[];status=[]
    # Validation is seed 0 on the five specified datasets; context repeats the
    # official method on every protocol seed in Stage 3.
    for name in LSC_DATA:
        status.append(matlab_task(name,0));ctx=prepare(name,0);directory=OUTPUT/'matlab_jobs'/f'lmvsc_{name}_0'
        for alpha in ALPHAS:
            path=directory/f'alpha_{alpha:g}.mat'
            if not path.exists():continue
            saved=loadmat(path);anchors=[np.asarray(x,float) for x in saved['H'].ravel()];official=saved['labels'].ravel().astype(int)-1
            t=time.perf_counter();model=LSCModel(ctx['n_clusters'],5489,anchors,alpha).fit(ctx['train']);ours=quality(model.labels_,ctx['truth']);reference=quality(official,ctx['truth'])
            gap=ours['acc']-reference['acc'];row=dict(dataset=name,seed=0,alpha=alpha,n_anchors=len(anchors[0]),our_seconds=time.perf_counter()-t,our_acc=ours['acc'],official_acc=reference['acc'],acc_difference=gap,within_two_points=abs(gap)<=.02,our_nmi=ours['nmi'],official_nmi=reference['nmi'],our_ari=ours['ari'],official_ari=reference['ari'])
            # Rotate-free subspace comparison also detects postprocessing errors.
            if 'U' in saved:
                u=saved['U'];row['subspace_error']=float(np.linalg.norm(model.embedding_@ (model.embedding_.T@u)-u)/max(np.linalg.norm(u),1e-15))
            rows.append(row);pd.DataFrame(rows).to_csv(OUTPUT/'lsc_validation.csv',index=False)
            print('LSC validation',name,alpha,reference['acc'],ours['acc'],flush=True)
    pd.DataFrame(status).to_csv(OUTPUT/'official_status.csv',index=False)
    if len(rows)!=len(LSC_DATA)*len(ALPHAS):raise RuntimeError('Official validation incomplete; inspect official_status.csv and MATLAB logs')

def collect_context():
    rows=[]
    for name in MAIN:
        for seed in seeds(name):
            ctx=prepare(name,seed)
            for kind in ('lmvsc','rcagl'):
                directory=OUTPUT/'matlab_jobs'/f'{kind}_{name}_{seed}'
                for p in directory.glob('alpha_*.mat' if kind=='lmvsc' else 'trial_*.mat'):
                    saved=loadmat(p);metric=quality(saved['labels'].ravel().astype(int)-1,ctx['truth'])
                    rows.append(dict(dataset=name,seed=seed,method=kind.upper(),trial=p.stem,**metric,label_tuned=True,
                        alpha=float(saved['alpha'].item()) if 'alpha' in saved else np.nan,
                        n_anchors=len(saved['H'].ravel()[0]) if 'H' in saved else int(saved['m'].item()),
                        lambda_value=float(saved['lambda'].item()) if 'lambda' in saved else np.nan,seconds=float(saved['seconds'].item())))
    frame=pd.DataFrame(rows);frame.to_csv(OUTPUT/'sota_grid.csv',index=False)
    if not frame.empty:
        sizes=frame.groupby(['dataset','seed','method']).trial.transform('size');expected=np.where(frame.method.eq('RCAGL'),12,7);complete=frame[sizes.eq(expected)]
        if not complete.empty:
            best=complete.loc[complete.groupby(['dataset','seed','method']).acc.idxmax()].copy();best['complete_grid']=True;best.to_csv(OUTPUT/'sota_context.csv',index=False)

def compare_context_validation(name,seed):
    ctx=prepare(name,seed);directory=OUTPUT/'matlab_jobs'/f'lmvsc_{name}_{seed}';destination=directory/'python_validation.csv'
    if destination.exists():return
    rows=[]
    for alpha in ALPHAS:
        path=directory/f'alpha_{alpha:g}.mat'
        if not path.exists():continue
        saved=loadmat(path);anchors=[np.asarray(a,float) for a in saved['H'].ravel()];reference=quality(saved['labels'].ravel().astype(int)-1,ctx['truth'])
        model=LSCModel(ctx['n_clusters'],5489,anchors,alpha).fit(ctx['train']);ours=quality(model.labels_,ctx['truth'])
        rows.append(dict(dataset=name,seed=seed,alpha=alpha,n_anchors=len(anchors[0]),our_acc=ours['acc'],official_acc=reference['acc'],our_nmi=ours['nmi'],official_nmi=reference['nmi'],our_ari=ours['ari'],official_ari=reference['ari'],acc_difference=ours['acc']-reference['acc']))
    if len(rows)==len(ALPHAS):pd.DataFrame(rows).to_csv(destination,index=False)

def combine_context_validation():
    paths=[OUTPUT/'matlab_jobs'/f'lmvsc_{name}_{seed}'/'python_validation.csv' for name in LSC_DATA for seed in seeds(name)]
    frames=[pd.read_csv(p) for p in paths if p.exists()]
    if not frames:return
    frame=pd.concat(frames,ignore_index=True);frame['our_kmeans_seed']=5489;frame['official_kmeans_seed']=5489;frame.to_csv(OUTPUT/'lsc_validation_all_seeds.csv',index=False)
    summary=frame.groupby(['dataset','alpha']).agg(our_acc=('our_acc','mean'),our_acc_std=('our_acc','std'),official_acc=('official_acc','mean'),official_acc_std=('official_acc','std'),acc_difference=('acc_difference','mean'),n_seeds=('seed','nunique')).reset_index()
    summary['within_two_points']=summary.acc_difference.abs().le(.02)&summary.apply(lambda r:r.n_seeds==len(seeds(r.dataset)),axis=1)
    summary['our_kmeans_seed']=5489;summary['official_kmeans_seed']=5489
    summary.to_csv(OUTPUT/'lsc_validation_summary.csv',index=False)

def run_context(skip_large_rcagl=False):
    status=[]
    from .protocol import LARGE
    for name in MAIN:
        for seed in seeds(name):
            status.append(matlab_task(name,seed))
            if name in LSC_DATA:compare_context_validation(name,seed)
            if skip_large_rcagl and name in LARGE:status.append(dict(dataset=name,seed=seed,kind='rcagl',status='budget_skip'))
            else:status.append(matlab_task(name,seed,'rcagl'))
            pd.DataFrame(status).to_csv(OUTPUT/'context_status.csv',index=False);collect_context()
    combine_context_validation()
