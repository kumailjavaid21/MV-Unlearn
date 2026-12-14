from pathlib import Path
import gzip,pickle,time
import numpy as np
import pandas as pd
from scipy.linalg import solve
from .protocol import OUTPUT,prepare,ALPHAS
from .lsc import active_qp,vertex_qp,make_coder

def main():
    from .warm import warm_lsc
    warm_lsc()
    for fn in (vertex_qp,active_qp):fn(np.eye(2),np.zeros((1,2)),np.full((1,2),.5))
    rows=[]
    for strategy,prep in [('NONPRIVATE','PUBLIC'),('PUBLIC','PUBLIC'),('RANDOM','DI')]:
        ctx=prepare('Handwritten',0,prep);path=Path(ctx['directory'])/f'target_LSC_{strategy}_{prep}_20c_k5_a0.pkl'
        with gzip.open(path,'rb') as f:model=pickle.load(f)
        for alpha in ALPHAS:
            old_time=new_time=0.;difference=0.;identical=True
            for a,x in zip(model.anchors_,ctx['train']):
                q,coder,one,projector=make_coder(a,alpha)
                x=x[:64];p=np.einsum('nd,md->nm',x,a,optimize=False);raw=np.einsum('nd,md->nm',x,coder,optimize=False);raw-=(raw.sum(1)-1)[:,None]/one.sum()*one[None,:]
                start=time.perf_counter();old,failed_old=vertex_qp(q,p,raw);old_time+=time.perf_counter()-start
                start=time.perf_counter();new,failed_new=active_qp(q,p,raw,projector,alpha);new_time+=time.perf_counter()-start
                if failed_old or failed_new:raise ArithmeticError('QP validation failed')
                difference=max(difference,float(np.max(abs(old-new))));identical=identical and np.array_equal(old,new)
            row=dict(dataset='Handwritten',strategy=strategy,prep=prep,alpha=alpha,rows_per_view=64,max_abs_code_difference=difference,bit_identical=identical,vertex_seconds=old_time,block_seconds=new_time,speedup=old_time/max(new_time,1e-12))
            rows.append(row);pd.DataFrame(rows).to_csv(OUTPUT/'qp_backend_validation.csv',index=False);print(row,flush=True)
    if max(r['max_abs_code_difference'] for r in rows)>1e-9:raise AssertionError('QP backends disagree')

if __name__=='__main__':main()
