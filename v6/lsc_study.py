from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from scipy.linalg import solve,eigh
from scipy.sparse.linalg import eigsh,LinearOperator
from .protocol import OUTPUT,LSC_DATA,ALPHAS,seeds,prepare
from .lsc import LSCModel,make_coder
from .factory import Spec

def oracle_target(ctx,spec,original):
    from ..eval.metrics import quality
    path=Path(ctx['directory'])/f'oracle_lsc_{spec.key()}.csv';rows=pd.read_csv(path).to_dict('records') if path.exists() else []
    finished={r['alpha'] for r in rows}
    for alpha in ALPHAS:
        if alpha in finished:continue
        model=original if alpha==original.alpha else LSCModel(ctx['n_clusters'],original.seed,original.anchors_,alpha).fit(ctx['train'])
        rows.append(dict(dataset=ctx['dataset'],seed=ctx['seed'],strategy=spec.strategy,prep=spec.prep,n_anchors=original.n_anchors,alpha=alpha,label_free_alpha=original.alpha,label_tuned=True,**quality(model.labels_,ctx['truth'])))
        pd.DataFrame(rows).to_csv(path,index=False)
        model=None
    return rows

def choose_alpha(public,anchors,c):
    key=hashlib.sha256()
    for a in [*anchors,*public]:key.update(np.ascontiguousarray(a).tobytes())
    directory=OUTPUT/'jobs/alpha_cache';directory.mkdir(exist_ok=True);path=directory/(key.hexdigest()+'.json')
    if path.exists():
        saved=json.loads(path.read_text());return saved['alpha'],saved['grid']
    grid=[]
    for alpha in ALPHAS:
        model=LSCModel(c,5489,anchors,alpha);model.coders_=[]
        for a in anchors:model.coders_.append(make_coder(a,alpha))
        z,_=model.encode(public);q=z.shape[1]
        if q<=250:values=eigh(z.T@z,subset_by_index=(q-c-1,q-1),eigvals_only=True)[::-1]
        else:
            operator=LinearOperator((q,q),matvec=lambda b:z.T@(z@b),dtype=np.float64)
            values=np.sort(eigsh(operator,k=c+1,which='LA',v0=np.linspace(1,2,q),tol=1e-9,return_eigenvectors=False))[::-1]
        gap=float((values[c-1]-values[c])/max(values[c-1],1e-15));grid.append(dict(alpha=alpha,relative_eigengap=gap))
    best=max(grid,key=lambda r:r['relative_eigengap'])['alpha'];path.write_text(json.dumps(dict(alpha=best,grid=grid)));return best,grid

def lsc_job(task):
    from .experiment import cell_job
    name,seed,strategy,prep=task
    return cell_job((name,seed,Spec(strategy,prep,20,'LSC',alpha=0.),'lsc',[('random',.05),('random',.1)],True))

def run_lsc():
    tasks=[(name,seed,s,p) for name in LSC_DATA for seed in seeds(name) for s,p in [('NONPRIVATE','PUBLIC'),('PUBLIC','PUBLIC'),('RANDOM','DI')]]
    from .warm import warm_lsc
    with ProcessPoolExecutor(max_workers=4,initializer=warm_lsc) as ex:list(ex.map(lsc_job,tasks))
