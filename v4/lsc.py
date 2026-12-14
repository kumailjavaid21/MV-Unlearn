"""Row-separable ridge anchor coding and exact canonical Gram deletion."""
from copy import copy
from functools import lru_cache
import time
import numpy as np
from scipy.linalg import solve,eigh
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from ..v3.graph import PROFILE,PRODUCT_SCALE
from ..models.mvfcm import memberships

BASE=2**32

@lru_cache(maxsize=16)
def triangle(q):return np.triu_indices(q)

def canonical_gram(z):
    """Sum rounded outer products using two int64 limbs to avoid overflow.

    Low limbs are nonnegative remainders modulo 2^32. Both sums remain int64;
    normalisation makes addition/subtraction independent of chunking/history.
    """
    n,q=z.shape;i,j=triangle(q);hi=np.zeros(len(i),np.int64);lo=np.zeros(len(i),np.int64)
    for start in range(0,n,32):
        block=z[start:start+32]
        values=np.rint(block[:,i]*block[:,j]*PRODUCT_SCALE)
        if len(values) and np.max(np.abs(values))>=2**62:raise OverflowError('Ridge-code row product exceeds canonical range')
        integer=values.astype(np.int64);upper=np.floor_divide(integer,BASE)
        hi+=upper.sum(0);lo+=(integer-upper*BASE).sum(0)
    hi+=np.floor_divide(lo,BASE);lo=np.mod(lo,BASE)
    return hi,lo

def subtract_gram(hi,lo,dhi,dlo):
    hi=hi-dhi;lo=lo-dlo;hi+=np.floor_divide(lo,BASE);lo=np.mod(lo,BASE)
    return hi,lo

def materialise(hi,lo,q):
    values=(hi.astype(float)*BASE+lo.astype(float))/PRODUCT_SCALE
    g=np.zeros((q,q));i,j=triangle(q);g[i,j]=values;g[j,i]=values
    return g

class LSCModel:
    def __init__(self,n_clusters,seed,anchors,alpha=1.):
        self.n_clusters,self.seed=n_clusters,int(seed);self.anchors_=[a.copy() for a in anchors]
        self.n_anchors=len(anchors[0]);self.alpha=alpha;self.anchor_converged_=True;self.n_rechecked_=0
        self.profile_={name:0. for name in PROFILE};self.profile_['fusion_iterations']=0

    def encode(self,views,statistics=False):
        codes=[];residuals=[]
        for x,a,coder in zip(views,self.anchors_,self.coders_):
            z=np.einsum('nd,md->nm',x,coder,optimize=False);codes.append(z)
            if statistics:
                reconstruction=np.einsum('nm,md->nd',z,a,optimize=False)
                residuals.append(np.log(np.maximum(np.linalg.norm(x-reconstruction,axis=1),1e-12)))
        return np.ascontiguousarray(np.concatenate(codes,axis=1)),np.mean(residuals,axis=0) if statistics else None

    def fit(self,views):
        t=time.perf_counter();self.coders_=[]
        for a in self.anchors_:
            self.coders_.append(solve(a@a.T+self.alpha*np.eye(len(a)),a,assume_a='pos',check_finite=True))
        self.z_,_=self.encode(views);self.gram_hi_,self.gram_lo_=canonical_gram(self.z_)
        self.profile_['row_seconds']+=time.perf_counter()-t
        return self.downstream()

    def downstream(self):
        q=self.z_.shape[1];t=time.perf_counter();self.g_=materialise(self.gram_hi_,self.gram_lo_,q)
        _,self.projection_=eigh((self.g_+self.g_.T)/2,subset_by_index=(q-self.n_clusters,q-1))
        self.profile_['eigen_seconds']+=time.perf_counter()-t
        t=time.perf_counter();self.embedding_=self.z_@self.projection_
        km=KMeans(self.n_clusters,n_init=3,random_state=self.seed,max_iter=1000).fit(self.embedding_)
        self.centres_=km.cluster_centers_;self.profile_['spectral_kmeans_seconds']+=time.perf_counter()-t
        t=time.perf_counter();self.labels_=km.labels_;self.u_=memberships(cdist(self.embedding_,self.centres_,'sqeuclidean'))
        self.profile_['label_seconds']+=time.perf_counter()-t
        self.n_iter_=getattr(self,'anchor_iterations_',0)+km.n_iter_;self.converged_=self.anchor_converged_ and km.n_iter_<1000
        self.objective_=float(km.inertia_)
        return self

    def row_delete(self,deleted):
        deleted=np.asarray(deleted,int);keep=np.ones(len(self.z_),bool);keep[deleted]=False
        result=copy(self);result.profile_={name:0. for name in PROFILE};result.profile_['fusion_iterations']=0;result.anchor_iterations_=0
        t=time.perf_counter();dhi,dlo=canonical_gram(self.z_[deleted]);result.gram_hi_,result.gram_lo_=subtract_gram(self.gram_hi_,self.gram_lo_,dhi,dlo)
        result.z_=self.z_[keep];result.profile_['row_seconds']+=time.perf_counter()-t
        return result.downstream()

    def full_features(self,views):
        z,residual=self.encode(views,True);embedding=z@self.projection_;d=np.sort(cdist(embedding,self.centres_),axis=1)[:,:2]
        return np.column_stack((residual,np.log(np.maximum(np.linalg.norm(z,axis=1),1e-12)),d[:,1]-d[:,0]))

    def predict_membership(self,views):
        z,_=self.encode(views);return memberships(cdist(z@self.projection_,self.centres_,'sqeuclidean'))

    def attack_features(self,views):
        z,residual=self.encode(views,True);d=cdist(z@self.projection_,self.centres_,'sqeuclidean')
        return np.column_stack((memberships(d).max(1),np.exp(residual)))
