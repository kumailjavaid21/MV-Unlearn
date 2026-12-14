from copy import copy
import time
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from ..v3.graph import GraphModel as Previous,fusion,PRODUCT_SCALE,PROFILE

class GraphModel(Previous):
    def __init__(self,n_clusters,spectral_seed,anchors,align=True,spectral_n_init=3):
        super().__init__(n_clusters,spectral_seed,anchors,align)
        self.spectral_n_init=spectral_n_init

    def downstream(self,initial_weights=None):
        t=time.perf_counter();m=self.n_anchors;v=len(self.b_raw_)
        self.permutations_=[np.arange(m)]
        for j in range(1,v):
            if self.align:
                r,c=linear_sum_assignment(-self.overlap_[j]);self.permutations_.append(c[np.argsort(r)])
            else:self.permutations_.append(np.arange(m))
        self.profile_['alignment_seconds']+=time.perf_counter()-t
        t=time.perf_counter()
        gram=np.array([[self.cross_[i][j][self.permutations_[i],self.permutations_[j]].sum()/PRODUCT_SCALE for j in range(v)] for i in range(v)])
        self.weights_,iterations,converged,self.objective_=fusion(gram,initial_weights)
        if initial_weights is not None:
            self.weights_,polish,converged,self.objective_=fusion(gram);iterations+=polish
        self.profile_['fusion_iterations']=iterations;self.s0_=np.zeros((m,m))
        for i in range(v):
            for j in range(v):
                self.s0_+=self.weights_[i]*self.weights_[j]*(self.cross_[i][j][np.ix_(self.permutations_[i],self.permutations_[j])]/PRODUCT_SCALE)
        self.s0_=(self.s0_+self.s0_.T)/2;self.degree_=self.s0_.sum(1)
        self.b_=sum(w*b[:,p] for w,b,p in zip(self.weights_,self.b_raw_,self.permutations_)).tocsr()
        self.profile_['fusion_seconds']+=time.perf_counter()-t
        t=time.perf_counter();inv=1/np.sqrt(np.maximum(self.degree_,1e-15));normal=self.s0_*inv[:,None]*inv[None,:]
        _,vectors=eigh((normal+normal.T)/2,subset_by_index=(m-self.n_clusters,m-1))
        vectors/=np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-15)
        self.embedding_=vectors;self.profile_['eigen_seconds']+=time.perf_counter()-t
        t=time.perf_counter();km=KMeans(self.n_clusters,n_init=self.spectral_n_init,random_state=self.seed,max_iter=1000).fit(vectors)
        self.spectral_centres_=km.cluster_centers_;self.anchor_labels_=km.labels_
        self.profile_['spectral_kmeans_seconds']+=time.perf_counter()-t
        t=time.perf_counter();self.u_=self.vote(self.b_);self.labels_=self.u_.argmax(1);self.sample_embedding_=self.embed(self.b_)
        self.profile_['label_seconds']+=time.perf_counter()-t
        self.n_iter_=int(getattr(self,'anchor_iterations_',0)+iterations+km.n_iter_)
        self.converged_=bool(converged and self.anchor_converged_ and km.n_iter_<1000)
        return self
