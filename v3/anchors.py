"""Anchor mechanisms; stored data-dependent caches are private, not releases."""
from copy import deepcopy
import hashlib
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans,kmeans_plusplus
from ..v2.anchor import hard_statistics
from ..v2.downdate import refine

STRATEGIES=[('NONPRIVATE',0.,0.),('PUBLIC',0.,0.),*[('DP',r,0.) for r in (.05,.25,1.,4.)],
            *[('Q',0.,s) for s in (.1,.3)]]

def public_seed(seed,*parts):
    text='|'.join(map(str,(seed,*parts))).encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:4],'little')

def key(strategy,rho=0.,g_scale=0.):
    return strategy+(f'_rho{rho:g}' if strategy=='DP' else f'_g{g_scale:g}' if strategy=='Q' else '')

def epsilon(rho,delta=1e-5,k=1):
    group=k*k*rho
    return float(group+2*np.sqrt(group*np.log(1/delta)))

def scales(radii,rho,iterations=5):
    per=rho/(iterations*len(radii))
    return np.asarray(radii)/np.sqrt(per),float(1/np.sqrt(per))

def gaussian_statistics(sums,counts,sigma_s,sigma_c,rng):
    return sums+rng.normal(0,sigma_s,size=sums.shape),counts+rng.normal(0,sigma_c,size=counts.shape)

def kmeans_fit(x,m,seed,n_init=10,initial=None):
    best=None
    for restart in range(n_init if initial is None else 1):
        start,ids=kmeans_plusplus(x,m,random_state=public_seed(seed,restart)) if initial is None else (np.array(initial,copy=True),None)
        fit=KMeans(m,init=start,n_init=1,random_state=public_seed(seed,restart),tol=0,max_iter=1000).fit(x)
        if best is None or fit.inertia_<best['objective']:
            d=cdist(x,fit.cluster_centers_); order=np.argsort(d,axis=1,kind='stable')
            assignments=order[:,0]; sums,counts=hard_statistics(x,assignments,m)
            best=dict(centres=fit.cluster_centers_.copy(),initial=start.copy(),initial_ids=ids,
                      assignments=assignments,bounds=np.take_along_axis(d,order[:,:2],axis=1),sums=sums,counts=counts,
                      objective=float(fit.inertia_),iterations=fit.n_iter_,converged=fit.n_iter_<1000)
    return best

def public_anchors(public,m,seed,n_init):
    return [kmeans_fit(x,m,public_seed(seed,'public',v),n_init)['centres'] for v,x in enumerate(public)]

def public_initial(public,m,seed):
    return [kmeans_plusplus(x,m,random_state=public_seed(seed,'initial',v))[0] for v,x in enumerate(public)]

def dp_fit(views,initial,radii,rho,noise_seed_value):
    rng=np.random.default_rng(noise_seed_value); sigma_s,sigma_c=scales(radii,rho)
    centres=[a.copy() for a in initial]
    for _ in range(5):
        for v,x in enumerate(views):
            labels=cdist(x,centres[v],'sqeuclidean').argmin(1)
            sums,counts=hard_statistics(x,labels,len(centres[v]))
            noisy_sum,noisy_count=gaussian_statistics(sums,counts,sigma_s[v],sigma_c,rng)
            active=noisy_count>=5
            centres[v][active]=noisy_sum[active]/noisy_count[active,None]
            norm=np.linalg.norm(centres[v],axis=1)
            centres[v]*=np.minimum(1,radii[v]/np.maximum(norm,1e-300))[:,None]
    return centres,dict(iterations=5,converged=True,initial=[x.copy() for x in initial])

def q_fit(views,initial,radii,g_scale,seed,offsets=None):
    centres=[]; histories=[]; grids=[]; used_offsets=[]
    for v,(x,start) in enumerate(zip(views,initial)):
        g=g_scale*radii[v]/np.sqrt(x.shape[1]); grids.append(g)
        rng=np.random.default_rng(public_seed(seed,'grid',v))
        shifts=rng.uniform(0,g,size=(5,x.shape[1])) if offsets is None else offsets[v].copy()
        used_offsets.append(shifts); current=start.copy(); history=[]
        for t in range(5):
            labels=cdist(x,current,'sqeuclidean').argmin(1); sums,counts=hard_statistics(x,labels,len(current))
            mean=current.copy(); active=counts>0; mean[active]=sums[active]/counts[active,None]
            quantised=g*np.round((mean-shifts[t])/g)+shifts[t] if g>0 else mean
            history.append(dict(assignments=labels,sums=sums,counts=counts,before=current.copy(),after=quantised.copy()))
            current=quantised
        centres.append(current); histories.append(history)
    return centres,dict(initial=[x.copy() for x in initial],histories=histories,grids=grids,offsets=used_offsets,
                        iterations=5,converged=True)

def q_delete(state,views,deleted):
    deleted=np.asarray(deleted,int); keep=np.ones(len(views[0]),bool); keep[deleted]=False
    updated=deepcopy(state); all_centres=[]; trigger=False; changed_first=[]
    for v,x in enumerate(views):
        g=state['grids'][v]; shifts=state['offsets'][v]; history=[]; current=state['initial'][v].copy(); first=None
        for t,old in enumerate(state['histories'][v]):
            if first is None:
                labels=old['assignments'][keep].copy(); sums=old['sums'].copy(); counts=old['counts'].copy()
                old_deleted=old['assignments'][deleted]
                np.add.at(sums,old_deleted,-x[deleted]); np.add.at(counts,old_deleted,-1)
            else:
                labels=cdist(x[keep],current,'sqeuclidean').argmin(1)
                sums,counts=hard_statistics(x[keep],labels,len(current))
            mean=current.copy(); active=counts>0; mean[active]=sums[active]/counts[active,None]
            quantised=g*np.round((mean-shifts[t])/g)+shifts[t] if g>0 else mean
            if first is None and not np.array_equal(quantised,old['after']): first=t; trigger=True
            history.append(dict(assignments=labels,sums=sums,counts=counts,before=current.copy(),after=quantised.copy()))
            current=quantised
        updated['histories'][v]=history; all_centres.append(current); changed_first.append(-1 if first is None else first)
    updated['trigger']=trigger; updated['first_changed']=changed_first
    return all_centres,updated,trigger

def nonprivate_downdate(states,views,deleted,budget=1):
    deleted=np.asarray(deleted,int); keep=np.ones(len(views[0]),bool); keep[deleted]=False
    output=[]; new_states=[]; rechecked=np.zeros(keep.sum(),bool)
    for state,x in zip(states,views):
        sums=state['sums'].copy(); counts=state['counts'].copy(); labels=state['assignments'][deleted]
        np.add.at(sums,labels,-x[deleted]); np.add.at(counts,labels,-1)
        result=refine(x[keep],state['centres'],state['assignments'][keep],state['bounds'][keep],sums,counts,budget)
        centres,assignments,bounds,sums,counts,checked,checks,iterations,converged=result
        rechecked|=checked
        new=dict(state,centres=centres,assignments=assignments,bounds=bounds,sums=sums,counts=counts,iterations=iterations,converged=converged)
        output.append(centres); new_states.append(new)
    return output,new_states,int(rechecked.sum())
