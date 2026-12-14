"""LMVSC simplex coding and whitened left-singular-vector clustering."""
from copy import copy
import time
import numpy as np
from scipy.linalg import eigh,solve
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from numba import njit
from .lsc_statistics import canonical_gram
from ..v4.lsc import subtract_gram,materialise
from ..v3.graph import PROFILE
from ..models.mvfcm import memberships
from .litekmeans import cluster

@njit(nogil=True,fastmath=False,parallel=False,cache=False)
def active_qp(q,p,unconstrained,max_support=0):
    output=unconstrained.copy();m=q.shape[0];failures=0
    for row in range(len(p)):
        if np.min(output[row])>=0:continue
        z=np.zeros(m);best=0;value=-np.inf
        for j in range(m):
            score=p[row,j]-.5*q[j,j]
            if score>value:value=score;best=j
        z[best]=1.;free=np.zeros(m,np.bool_);free[best]=True;converged=False
        for iteration in range(20*m):
            ids=np.where(free)[0]
            if max_support and len(ids)>max_support:break
            a=np.empty((len(ids),len(ids)));rhs=np.empty((len(ids),2))
            for i in range(len(ids)):
                rhs[i,0]=p[row,ids[i]];rhs[i,1]=1.
                for j in range(len(ids)):a[i,j]=q[ids[i],ids[j]]
            solved=np.linalg.solve(a,rhs);lam=(solved[:,0].sum()-1.)/solved[:,1].sum();u=solved[:,0]-lam*solved[:,1]
            if np.min(u)<-1e-13:
                step=1.
                for i in range(len(ids)):
                    j=ids[i]
                    if u[i]<0:step=min(step,z[j]/(z[j]-u[i]))
                for i in range(len(ids)):
                    j=ids[i];z[j]+=step*(u[i]-z[j])
                    if z[j]<=1e-13:z[j]=0.;free[j]=False
                continue
            z[:]=0.
            for i in range(len(ids)):z[ids[i]]=max(u[i],0.)
            worst=-1;violation=-1e-9
            for j in range(m):
                if free[j]:continue
                gradient=-p[row,j]+lam
                for k in ids:gradient+=q[j,k]*z[k]
                if gradient<violation:violation=gradient;worst=j
            if worst<0:converged=True;break
            free[worst]=True
        if not converged:failures+=1
        output[row]=z/z.sum()
    return output,failures

vertex_qp=active_qp

@njit(nogil=True,fastmath=False,parallel=False,cache=False)
def block_qp(q,p,unconstrained,projector=None,alpha=.001,initial_free=None):
    """Block principal-set solves, certified by the original KKT tolerance.

    Dense supports no longer require one growing factorisation per anchor.
    Any cycling/uncertified row falls back to the feasible vertex algorithm.
    """
    output=unconstrained.copy();m=q.shape[0];failures=0
    for row in range(len(p)):
        if np.min(output[row])>=0:continue
        free=output[row]>0 if initial_free is None else initial_free.copy();previous=np.zeros(m,np.bool_);older=np.zeros(m,np.bool_);certified=False
        for iteration in range(30):
            ids=np.where(free)[0]
            if len(ids)==0:break
            inactive=np.where(~free)[0];projected=False;u=np.empty(len(ids));lam=0.
            if projector is not None and 0<len(inactive)<len(ids):
                small=np.empty((len(inactive),len(inactive)));rhs_small=np.empty(len(inactive))
                for i in range(len(inactive)):
                    rhs_small[i]=unconstrained[row,inactive[i]]
                    for j in range(len(inactive)):small[i,j]=projector[inactive[i],inactive[j]]
                multiplier=np.linalg.solve(small,rhs_small)
                for i in range(len(ids)):
                    u[i]=unconstrained[row,ids[i]]
                    for j in range(len(inactive)):u[i]-=projector[ids[i],inactive[j]]*multiplier[j]
                residual=np.empty(len(ids))
                for i in range(len(ids)):
                    value=-p[row,ids[i]]
                    for j in range(len(ids)):value+=q[ids[i],ids[j]]*u[j]
                    residual[i]=value
                lam=-residual.mean();projected=abs(u.sum()-1.)<=1e-10 and np.max(np.abs(residual+lam))<=1e-9
            if not projected:
                a=np.empty((len(ids),len(ids)));rhs=np.empty((len(ids),2))
                for i in range(len(ids)):
                    rhs[i,0]=p[row,ids[i]];rhs[i,1]=1.
                    for j in range(len(ids)):a[i,j]=q[ids[i],ids[j]]
                solved=np.linalg.solve(a,rhs);lam=(solved[:,0].sum()-1.)/solved[:,1].sum();u=solved[:,0]-lam*solved[:,1]
            next_free=free.copy();z=np.zeros(m)
            if np.min(u)<-1e-13:
                for i in range(len(ids)):
                    if u[i]<0:next_free[ids[i]]=False
            else:
                for i in range(len(ids)):z[ids[i]]=max(u[i],0.)
                violation=False;ambiguous=np.min(u)<=1e-9/max(alpha,.001)
                for j in range(m):
                    if free[j]:continue
                    gradient=-p[row,j]+lam
                    for k in ids:gradient+=q[j,k]*z[k]
                    if abs(gradient)<1e-8:ambiguous=True
                    if gradient<-1e-9:next_free[j]=True;violation=True
                if not violation:
                    if not ambiguous:output[row]=z/z.sum();certified=True
                    break
            if np.array_equal(next_free,free) or np.array_equal(next_free,previous) or np.array_equal(next_free,older):break
            older=previous.copy();previous=free.copy();free=next_free
        if not certified:
            value,failed=vertex_qp(q,p[row:row+1],unconstrained[row:row+1]);output[row]=value[0];failures+=failed
    return output,failures

@njit(nogil=True,fastmath=False,parallel=False,cache=False)
def _low_rank_start(q,p,raw,anchors,alpha):
    """Identify a candidate face cheaply; the original solver certifies it."""
    m,d=anchors.shape;free=raw>0
    for iteration in range(6):
        ids=np.where(free)[0]
        if len(ids)==0:return raw>0
        a=anchors[ids];rhs=np.empty((len(ids),2));rhs[:,0]=p[ids];rhs[:,1]=1.
        small=a.T@a+alpha*np.eye(d)
        solved=(rhs-a@np.linalg.solve(small,a.T@rhs))/alpha
        denominator=solved[:,1].sum()
        if denominator<=0 or not np.isfinite(solved).all():return raw>0
        lam=(solved[:,0].sum()-1.)/denominator;u=solved[:,0]-lam*solved[:,1]
        following=free.copy()
        if np.min(u)<-1e-13:
            for i in range(len(ids)):
                if u[i]<0:following[ids[i]]=False
        else:
            z=np.zeros(m)
            for i in range(len(ids)):z[ids[i]]=max(u[i],0.)
            gradient=q@z-p+lam
            for i in range(m):
                if not free[i] and gradient[i]<-1e-9:following[i]=True
        if np.array_equal(following,free):break
        free=following
    return free

@njit(nogil=True,fastmath=False,parallel=False,cache=False)
def active_qp(q,p,unconstrained,projector=None,alpha=.001,anchors=None):
    # At the largest capacity and smallest alpha the optimum is sparse;
    # growing its tiny support avoids large, mostly discarded block solves.
    if q.shape[0]>=400 and alpha in (.001,.01,.1):
        output=unconstrained.copy();failures=0;m=q.shape[0]
        for row in range(len(p)):
            positive=np.count_nonzero(unconstrained[row]>0)
            if positive<=2*m//3:
                value,failed=vertex_qp(q,p[row:row+1],unconstrained[row:row+1],96)
                if failed==0:
                    output[row]=value[0];continue
            value,failed=block_qp(q,p[row:row+1],unconstrained[row:row+1],projector,alpha)
            output[row]=value[0];failures+=failed
        return output,failures
    if q.shape[0]>=400 and anchors is not None and alpha>=1. and anchors.shape[1]<q.shape[0]//4:
        output=unconstrained.copy();failures=0;m=q.shape[0]
        for row in range(len(p)):
            if np.min(unconstrained[row])>=0:continue
            initial=None
            if np.count_nonzero(unconstrained[row]>0)<=2*m//3:
                initial=_low_rank_start(q,p[row],unconstrained[row],anchors,alpha)
            value,failed=block_qp(q,p[row:row+1],unconstrained[row:row+1],projector,alpha,initial)
            output[row]=value[0];failures+=failed
        return output,failures
    return block_qp(q,p,unconstrained,projector,alpha)

def make_coder(a,alpha):
    q=a@a.T+alpha*np.eye(len(a));coder=solve(q,a,assume_a='pos');one=solve(q,np.ones(len(a)),assume_a='pos')
    projector=None
    if alpha>=.01:
        inverse=solve(q,np.eye(len(a)),assume_a='pos');projector=inverse-one[:,None]*one[None,:]/one.sum();projector=(projector+projector.T)/2
    return q,coder,one,projector

class LSCModel:
    def __init__(self,n_clusters,seed,anchors,alpha=1.):
        self.n_clusters,self.seed=n_clusters,int(seed);self.anchors_=[a.copy() for a in anchors];self.n_anchors=len(anchors[0]);self.alpha=alpha
        self.profile_={name:0. for name in PROFILE};self.profile_['fusion_iterations']=0;self.anchor_converged_=True;self.n_rechecked_=0
    def encode(self,views,statistics=False):
        codes=[];residuals=[];failures=0
        for x,a,(q,coder,one,projector) in zip(views,self.anchors_,self.coders_):
            p=np.einsum('nd,md->nm',x,a,optimize=False);raw=np.einsum('nd,md->nm',x,coder,optimize=False)
            lam=(raw.sum(1)-1)/one.sum();raw-=lam[:,None]*one[None,:]
            z,failed=active_qp(q,np.ascontiguousarray(p),np.ascontiguousarray(raw),projector,self.alpha,a);failures+=failed;codes.append(z)
            if statistics:
                reconstruction=np.einsum('nm,md->nd',z,a,optimize=False);residuals.append(np.log(np.maximum(np.linalg.norm(x-reconstruction,axis=1),1e-12)))
        if failures:raise ArithmeticError(f'{failures} simplex QPs failed to converge')
        return np.ascontiguousarray(np.concatenate(codes,axis=1)/np.sqrt(len(codes))),np.mean(residuals,axis=0) if statistics else None
    def fit(self,views):
        t=time.perf_counter();self.coders_=[];self.views_=views;self.n_original_=len(views[0]);self.deleted_=set();self.anchor_ids_=getattr(self,'anchor_ids_',None)
        for a in self.anchors_:self.coders_.append(make_coder(a,self.alpha))
        self.anchor_slots_={} if self.anchor_ids_ is None else {int(x):j for j,x in enumerate(self.anchor_ids_)};self.events_=[]
        self.z_,_=self.encode(views);self.gram_hi_,self.gram_lo_=canonical_gram(self.z_);self.profile_['row_seconds']+=time.perf_counter()-t;return self.downstream()
    def downstream(self):
        t=time.perf_counter();q=self.z_.shape[1];self.g_=materialise(self.gram_hi_,self.gram_lo_,q)
        vals,v=eigh((self.g_+self.g_.T)/2,subset_by_index=(q-self.n_clusters,q-1));order=np.argsort(vals)[::-1];vals=vals[order];v=v[:,order]
        keep=vals>max(float(vals[0]),1e-15)*1e-10;vals=vals[keep];v=v[:,keep]
        self.eigenvalues_=vals;self.projection_=v/np.sqrt(np.maximum(vals,1e-15))[None,:]
        self.profile_['eigen_seconds']+=time.perf_counter()-t;t=time.perf_counter();self.embedding_=self.z_@self.projection_
        # lmv uses U directly: no per-row normalisation, 10 sample-start restarts.
        km=cluster(self.embedding_,self.n_clusters,self.seed,getattr(self,'kmeans_starts_',None))
        self.centres_=km.cluster_centers_;self.labels_=km.labels_;self.u_=memberships(cdist(self.embedding_,self.centres_,'sqeuclidean'))
        self.profile_['spectral_kmeans_seconds']+=time.perf_counter()-t;self.n_iter_=km.n_iter_;self.converged_=km.n_iter_<100;self.objective_=float(km.inertia_);return self
    def label(self):return self.labels_
    def row_delete(self,deleted,rng=None,**kwargs):
        deleted=np.asarray(deleted,int);result=copy(self);result.profile_={k:0. for k in self.profile_};result.deleted_=self.deleted_|set(map(int,deleted));t=time.perf_counter()
        active=np.array([i for i in range(self.n_original_) if i not in self.deleted_]);drop=np.isin(active,deleted);keep=~drop
        if self.anchor_ids_ is not None and np.intersect1d(self.anchor_ids_,deleted).size:
            from .sampling import joint_replacements
            slots=np.flatnonzero(np.isin(self.anchor_ids_,deleted));ys=joint_replacements(self.n_original_,self.anchor_ids_,result.deleted_,len(slots),rng)
            result.anchor_ids_=self.anchor_ids_.copy();result.anchor_ids_[slots]=ys;result.anchors_=[x[result.anchor_ids_] for x in self.views_]
            if hasattr(result,'alpha_public_'):
                from .lsc_study import choose_alpha
                result.alpha,result.alpha_grid_=choose_alpha(result.alpha_public_,result.anchors_,result.n_clusters)
            saved=result.deleted_;ids=np.array([i for i in range(self.n_original_) if i not in saved]);result.fit([x[ids] for x in self.views_]);result.deleted_=saved;result.views_=self.views_;result.n_original_=self.n_original_;result.dispatcher_path_='coupled_rebuild';result.rows_recomputed_=len(ids)
            result.events_=[dict(record=int(x),anchor_hit=int(x) in self.anchor_slots_,rows_recomputed=len(ids) if j==0 else 0,view_rows_recomputed=len(ids)*len(self.views_) if j==0 else 0) for j,x in enumerate(deleted)];return result
        hi,lo=canonical_gram(self.z_[drop]);result.gram_hi_,result.gram_lo_=subtract_gram(self.gram_hi_,self.gram_lo_,hi,lo);result.z_=self.z_[keep]
        result.profile_['row_seconds']+=time.perf_counter()-t;result.dispatcher_path_='incremental';result.rows_recomputed_=0
        result.events_=[dict(record=int(x),anchor_hit=False,rows_recomputed=0,view_rows_recomputed=0) for x in deleted];return result.downstream()
    def full_features(self,views):
        z,residual=self.encode(views,True);d=np.sort(cdist(z@self.projection_,self.centres_),axis=1)[:,:2]
        return np.column_stack((residual,np.log(np.maximum(np.linalg.norm(z,axis=1),1e-12)),d[:,1]-d[:,0]))
    def predict_membership(self,views):
        z,_=self.encode(views);return memberships(cdist(z@self.projection_,self.centres_,'sqeuclidean'))
    def attack_features(self,views):
        z,r=self.encode(views,True)
        membership=memberships(cdist(z@self.projection_,self.centres_,'sqeuclidean'))
        return np.column_stack((membership.max(1),np.exp(r)))
