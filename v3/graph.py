"""Sparse anchor rows and cached cross-view matrices for exact deletion."""
from copy import copy,deepcopy
import time
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

PROFILE=['anchor_seconds','alignment_seconds','row_seconds','fusion_seconds','eigen_seconds','spectral_kmeans_seconds','label_seconds']
STATS_VERSION='integer_cross_v1'
PRODUCT_SCALE=10**13

def cross_statistics(left,right):
    """Canonical rank-one products: exact int64 addition/subtraction in any order.

    Per-row rounding error <=5e-14; even 10800 rows is far below 1e-8.
    The largest possible accumulator is 10800*1e13 < int64's limit.
    """
    result=np.zeros((left.shape[1],right.shape[1]),dtype=np.int64)
    n=left.shape[0]
    if not n:return result
    kl=int(np.diff(left.indptr)[0]); kr=int(np.diff(right.indptr)[0])
    li=left.indices.reshape(n,kl); ri=right.indices.reshape(n,kr)
    lv=left.data.reshape(n,kl); rv=right.data.reshape(n,kr)
    products=np.rint(lv[:,:,None]*rv[:,None,:]*PRODUCT_SCALE).astype(np.int64)
    a=np.broadcast_to(li[:,:,None],products.shape).ravel()
    b=np.broadcast_to(ri[:,None,:],products.shape).ravel()
    np.add.at(result,(a,b),products.ravel())
    return result

def rows(x,centres,k=5,statistics=False):
    d=cdist(x,centres,'sqeuclidean')
    order=np.argsort(d,axis=1,kind='stable')[:,:min(k+1,len(centres))]
    near=np.take_along_axis(d,order,axis=1)
    width=min(k,len(centres)-1)
    numer=np.maximum(near[:,[width]]-near[:,:width],0); den=numer.sum(1,keepdims=True)
    weights=np.divide(numer,den,out=np.full_like(numer,1/width),where=den>1e-24)
    b=sparse.csr_matrix((weights.ravel(),(np.repeat(np.arange(len(x)),width),order[:,:width].ravel())),shape=(len(x),len(centres)))
    info=np.column_stack((np.log(np.maximum(np.sqrt(near[:,0]),1e-12)),np.log(np.maximum(np.sqrt(near[:,width]),1e-12))))
    return b,order[:,0],info

def fusion(gram,initial=None,tol=1e-11):
    v=len(gram); w=np.full(v,1/v) if initial is None else np.array(initial,float,copy=True)
    w/=w.sum(); diagonal=np.diag(gram)
    smoothing=max(float(np.trace(gram)),1)*1e-10
    converged=False
    for iteration in range(10000):
        product=gram@w
        loss=np.maximum(diagonal-2*product+w@product,0)+smoothing
        new=1/np.sqrt(loss); new/=new.sum()
        if np.max(abs(new-w))<tol:
            w=new; converged=True; break
        w=new
    product=gram@w
    objective=float(np.sqrt(np.maximum(diagonal-2*product+w@product,0)+smoothing).sum())
    return w,iteration+1,converged,objective

class GraphModel:
    def __init__(self,n_clusters,spectral_seed,anchors,align=True):
        self.n_clusters,self.seed=n_clusters,int(spectral_seed)
        self.stats_version_=STATS_VERSION
        self.anchors_=[a.copy() for a in anchors]; self.n_anchors=len(anchors[0]); self.align=align
        self.profile_={name:0. for name in PROFILE}; self.profile_['fusion_iterations']=0
        self.n_iter_=0; self.anchor_converged_=True; self.n_rechecked_=0

    def fit(self,views,initial_weights=None):
        t=time.perf_counter(); self.b_raw_,self.assignments_,self.row_features_=[],[],[]
        for x,a in zip(views,self.anchors_):
            b,labels,features=rows(x,a); self.b_raw_.append(b); self.assignments_.append(labels); self.row_features_.append(features)
        self.cross_=[[None]*len(views) for _ in views]
        for v in range(len(views)):
            for u in range(v,len(views)):
                cross=cross_statistics(self.b_raw_[v],self.b_raw_[u])
                self.cross_[v][u]=cross; self.cross_[u][v]=cross.T
        self.overlap_=[]
        for labels in self.assignments_:
            counts=np.zeros((self.n_anchors,self.n_anchors),np.int64)
            np.add.at(counts,(self.assignments_[0],labels),1); self.overlap_.append(counts)
        self.profile_['row_seconds']+=time.perf_counter()-t
        return self.downstream(initial_weights)

    def downstream(self,initial_weights=None):
        t=time.perf_counter(); m=self.n_anchors; v=len(self.b_raw_)
        self.permutations_=[np.arange(m)]
        for j in range(1,v):
            if self.align:
                r,c=linear_sum_assignment(-self.overlap_[j]); self.permutations_.append(c[np.argsort(r)])
            else:self.permutations_.append(np.arange(m))
        self.profile_['alignment_seconds']+=time.perf_counter()-t
        t=time.perf_counter()
        gram=np.array([[self.cross_[i][j][self.permutations_[i],self.permutations_[j]].sum()/PRODUCT_SCALE for j in range(v)] for i in range(v)])
        self.weights_,iterations,converged,self.objective_=fusion(gram,initial_weights)
        # Warm solve plus a canonical small-V polish removes dependence on the old
        # solution's stopping point. The expensive n-by-m graph is never rescanned.
        if initial_weights is not None:
            self.weights_,polish,converged,self.objective_=fusion(gram)
            iterations+=polish
        self.profile_['fusion_iterations']=iterations
        self.s0_=np.zeros((m,m))
        for i in range(v):
            for j in range(v):
                self.s0_+=self.weights_[i]*self.weights_[j]*(self.cross_[i][j][np.ix_(self.permutations_[i],self.permutations_[j])]/PRODUCT_SCALE)
        self.s0_=(self.s0_+self.s0_.T)/2; self.degree_=self.s0_.sum(1)
        self.b_=sum(w*b[:,p] for w,b,p in zip(self.weights_,self.b_raw_,self.permutations_)).tocsr()
        self.profile_['fusion_seconds']+=time.perf_counter()-t
        t=time.perf_counter(); inv=1/np.sqrt(np.maximum(self.degree_,1e-15))
        normal=self.s0_*inv[:,None]*inv[None,:]
        _,vectors=eigh((normal+normal.T)/2,subset_by_index=(m-self.n_clusters,m-1))
        vectors/=np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-15)
        self.embedding_=vectors; self.profile_['eigen_seconds']+=time.perf_counter()-t
        t=time.perf_counter()
        km=KMeans(self.n_clusters,n_init=20,random_state=self.seed,max_iter=1000).fit(vectors)
        self.spectral_centres_=km.cluster_centers_; self.anchor_labels_=km.labels_
        self.profile_['spectral_kmeans_seconds']+=time.perf_counter()-t
        t=time.perf_counter(); self.u_=self.vote(self.b_); self.labels_=self.u_.argmax(1)
        self.sample_embedding_=self.embed(self.b_)
        self.profile_['label_seconds']+=time.perf_counter()-t
        self.n_iter_=int(getattr(self,'anchor_iterations_',0)+iterations+km.n_iter_)
        self.converged_=bool(converged and self.anchor_converged_ and km.n_iter_<1000)
        return self

    def vote(self,b):
        u=np.asarray(b@np.eye(self.n_clusters)[self.anchor_labels_]); return u/np.maximum(u.sum(1,keepdims=True),1e-300)
    def embed(self,b):
        z=np.asarray(b@self.embedding_); return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-15)
    def query(self,views):
        bs=[]; stats=[]
        for x,a,p in zip(views,self.anchors_,self.permutations_):
            b,_,features=rows(x,a); bs.append(b[:,p]); stats.append(features)
        b=sum(w*bv for w,bv in zip(self.weights_,bs)).tocsr()
        return b,np.stack(stats).mean(0)
    def predict_membership(self,views): return self.vote(self.query(views)[0])
    def full_features(self,views):
        b,first=self.query(views)
        largest=np.asarray(b.max(axis=1).toarray()).ravel()
        distances=np.sort(cdist(self.embed(b),self.spectral_centres_),axis=1)[:,:2]
        return np.column_stack((first,np.log(np.maximum(largest,1e-12)),distances[:,1]-distances[:,0]))
    def attack_features(self,views):
        b,first=self.query(views); return np.column_stack((self.vote(b).max(1),np.exp(first[:,0]),np.asarray(b.sum(1)).ravel()))

    def released(self):
        result=object.__new__(GraphModel)
        for name in ('n_clusters','n_anchors','seed','anchors_','permutations_','weights_','embedding_',
                     'spectral_centres_','anchor_labels_','s0_','degree_'):
            setattr(result,name,getattr(self,name))
        return result

    def row_delete(self,deleted):
        deleted=np.asarray(deleted,int)
        keep=np.ones(self.b_.shape[0],bool); keep[deleted]=False
        result=copy(self); result.profile_={name:0. for name in PROFILE}; result.profile_['fusion_iterations']=0
        result.anchor_iterations_=0; result.n_rechecked_=0
        t=time.perf_counter()
        removed=[b[deleted] for b in self.b_raw_]
        result.b_raw_=[b[keep] for b in self.b_raw_]
        result.assignments_=[a[keep] for a in self.assignments_]
        result.row_features_=[a[keep] for a in self.row_features_]
        v=len(removed); result.cross_=[[None]*v for _ in range(v)]
        for i in range(v):
            for j in range(i,v):
                value=self.cross_[i][j]-cross_statistics(removed[i],removed[j])
                result.cross_[i][j]=value; result.cross_[j][i]=value.T
        result.overlap_=[]
        for labels,counts in zip(self.assignments_,self.overlap_):
            counts=counts.copy(); np.add.at(counts,(self.assignments_[0][deleted],labels[deleted]),-1)
            result.overlap_.append(counts)
        result.profile_['row_seconds']+=time.perf_counter()-t
        result.n_graph_rows_=0
        return result.downstream(self.weights_)
