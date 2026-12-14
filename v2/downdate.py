from copy import deepcopy
import numpy as np
from scipy.spatial.distance import cdist
from ..models.mvanchor import affinity, graph_statistics
from .anchor import MVAnchor, nearest_state, hard_statistics
from .references import retained

def enrich_graph_cache(model, views):
    if hasattr(model,'graph_bounds_'): return
    model.graph_bounds_=[]
    for v,(x,a) in enumerate(zip(views,model.anchors_)):
        _,_,neighbors,distances=nearest_state(x,a)
        model.neighbor_ids_[v]=neighbors
        ds=np.take_along_axis(distances,neighbors,axis=1)
        model.graph_bounds_.append(ds[:,6]-ds[:,5] if len(a)>6 else np.full(len(x),np.inf))

def _centres(sums,counts,old,x):
    result=old.copy(); nonempty=counts>0
    result[nonempty]=sums[nonempty]/counts[nonempty,None]
    empty=np.flatnonzero(~nonempty)
    if len(empty):
        distances=cdist(x,result[nonempty],'sqeuclidean').min(1)
        farthest=np.argsort(-distances,kind='stable')[:len(empty)]
        result[empty]=x[farthest]
    return result

def refine(x, old_centres, assignment, bounds, sums, counts, budget):
    centres=old_centres.copy(); assignment=assignment.copy(); bounds=bounds.copy()
    proposed=_centres(sums,counts,centres,x)
    checked=np.zeros(len(x),bool); evaluations=0; converged=False
    for iteration in range(budget):
        movement=float(np.linalg.norm(proposed-centres,axis=1).max())
        possible=(bounds[:,1]-bounds[:,0]) <= 2*movement+1e-12
        ids=np.flatnonzero(possible)
        checked[ids]=True; evaluations+=len(ids)
        centres=proposed
        bounds[:,0]+=movement; bounds[:,1]=np.maximum(bounds[:,1]-movement,0)
        if len(ids):
            d=cdist(x[ids],centres)
            order=np.argsort(d,axis=1,kind='stable')
            new=order[:,0]
            bounds[ids]=np.take_along_axis(d,order[:,:2],axis=1)
            changed_ids=ids[new!=assignment[ids]]
            new_labels=new[new!=assignment[ids]]
            if len(changed_ids):
                old_labels=assignment[changed_ids]
                np.add.at(sums,old_labels,-x[changed_ids]); np.add.at(counts,old_labels,-1)
                np.add.at(sums,new_labels,x[changed_ids]); np.add.at(counts,new_labels,1)
                assignment[changed_ids]=new_labels
            else:
                converged=True; break
        else:
            converged=True; break
        proposed=_centres(sums,counts,centres,x)
    if not converged:
        movement=float(np.linalg.norm(proposed-centres,axis=1).max())
        centres=proposed
        bounds[:,0]+=movement; bounds[:,1]=np.maximum(bounds[:,1]-movement,0)
    return centres,assignment,bounds,sums,counts,checked,evaluations,iteration+1,converged

def anchor_update(model, views, deleted=(), drop_view=-1, method='ANCHOR-DOWNDATE', budget=1):
    remaining,keep,active=retained(views,deleted,drop_view)
    if method=='NO-UNLEARN':
        updated=deepcopy(model); updated.u_=updated.u_[keep]; updated.labels_=updated.labels_[keep]
        updated.n_iter_=0; updated.n_rechecked_=0
        return updated
    if method=='WARM-START':
        return MVAnchor(model.n_clusters,model.seed,n_anchors=model.n_anchors).fit(
            remaining,init_centres=[model.anchors_[v] for v in active],align=False)
    if method not in ('GRAPH-DOWNDATE','ANCHOR-DOWNDATE'): raise ValueError(method)
    enrich_graph_cache(model,views)
    updated=deepcopy(model)
    attributes=['anchors_','initial_centres_','initial_ids_','assignments_','sums_','counts_',
                'distance_bounds_','neighbor_ids_','graph_bounds_','b_views_']
    for name in attributes:
        setattr(updated,name,[deepcopy(getattr(model,name)[v]) for v in active])
    for name in ['assignments_','distance_bounds_','neighbor_ids_','graph_bounds_','b_views_']:
        setattr(updated,name,[a[keep].copy() for a in getattr(updated,name)])
    checked_all=np.zeros(keep.sum(),bool); evaluations=0; graph_rows=np.zeros(keep.sum(),bool)
    iterations=[]; convergence=[]; assignment_losses=[]
    deleted=np.asarray(deleted,dtype=int)
    for j,(v,x) in enumerate(zip(active,remaining)):
        a=model.anchors_[v]
        if method=='ANCHOR-DOWNDATE' and len(deleted):
            labels=model.assignments_[v][deleted]
            sums=updated.sums_[j]; counts=updated.counts_[j]
            np.add.at(sums,labels,-views[v][deleted]); np.add.at(counts,labels,-1)
            result=refine(x,a,updated.assignments_[j],updated.distance_bounds_[j],sums,counts,budget)
            (centres,assignments,bounds,sums,counts,checked,checks,n_iter,converged)=result
            updated.anchors_[j]=centres; updated.assignments_[j]=assignments
            updated.distance_bounds_[j]=bounds; updated.sums_[j]=sums; updated.counts_[j]=counts
            checked_all|=checked; evaluations+=checks
            iterations.append(n_iter); convergence.append(converged)
            movement=np.linalg.norm(centres-a,axis=1)
            moved=movement>0
            # Adaptive neighbours depend on the sixth distance as well as the five edges.
            candidates=moved[updated.neighbor_ids_[j][:,:6]].any(1)
            if len(a)>6:
                candidates|=updated.graph_bounds_[j] <= 2*movement.max()+1e-12
            graph_rows|=candidates
            if candidates.any():
                updated.b_views_[j][candidates]=affinity(x[candidates],centres,model.neighbors)
            assignment_losses.append(float(np.sum((x-centres[assignments])**2)))
        else:
            iterations.append(0); convergence.append(True)
    old_b=model.b_[keep]
    updated.anchor_iterations_=iterations; updated.anchor_converged_=all(convergence)
    updated.anchor_objective_=float(sum(assignment_losses)) if assignment_losses else np.nan
    updated.n_rechecked_=int(checked_all.sum()); updated.n_recheck_evaluations_=evaluations
    updated.n_view_graph_rows_=int(graph_rows.sum())
    updated.fuse(build_graph=False)
    if drop_view>=0:
        updated.s0_,updated.degree_=graph_statistics(updated.b_)
        changed=np.ones(keep.sum(),bool)
    else:
        changed=np.any(updated.b_!=old_b,axis=1)
        removed,_=graph_statistics(model.b_[deleted])
        old_contribution,_=graph_statistics(old_b[changed])
        new_contribution,_=graph_statistics(updated.b_[changed])
        updated.s0_=model.s0_-removed-old_contribution+new_contribution
        updated.s0_=(updated.s0_+updated.s0_.T)/2
        updated.degree_=updated.s0_.sum(1)
    updated.n_graph_rows_=int(changed.sum())
    return updated.spectral()
