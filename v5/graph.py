"""Canonical anchor statistics with persistent row caches and explicit LABEL."""
from copy import copy
import time
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from ..v3.graph import cross_statistics,fusion,PRODUCT_SCALE,PROFILE
from .sampling import replacement

def nearest(x,anchors):
    distances=cdist(x,anchors,'sqeuclidean');order=np.argsort(distances,axis=1,kind='stable')[:,:min(6,len(anchors))]
    return order,np.take_along_axis(distances,order,axis=1)

def sparse_rows(order,distances,m):
    width=min(5,m-1);numer=np.maximum(distances[:,[width]]-distances[:,:width],0);den=numer.sum(1,keepdims=True)
    weights=np.divide(numer,den,out=np.full_like(numer,1/width),where=den>1e-24)
    return sparse.csr_matrix((weights.ravel(),(np.repeat(np.arange(len(order)),width),order[:,:width].ravel())),shape=(len(order),m))

class RowCache:
    def __init__(self,order=None,distances=None,parent=None):self.order,self.distances,self.parent=order,distances,parent;self.overrides={}
    def fork(self):return RowCache(parent=self)
    def gather(self,ids):
        ids=np.asarray(ids,int);node=self;width=self.width();out_i=np.empty((len(ids),width),int);out_d=np.empty((len(ids),width));remaining=list(range(len(ids)))
        while node.parent is not None:
            pending=[]
            for j in remaining:
                value=node.overrides.get(int(ids[j]))
                if value is None:pending.append(j)
                else:out_i[j],out_d[j]=value
            remaining=pending;node=node.parent
        if remaining:
            target=np.asarray(remaining);out_i[target]=node.order[ids[target]];out_d[target]=node.distances[ids[target]]
        return out_i,out_d
    def width(self):
        node=self
        while node.parent is not None:node=node.parent
        return node.order.shape[1]
    def put(self,ids,order,distances):
        self.overrides.update({int(i):(a.copy(),d.copy()) for i,a,d in zip(ids,order,distances)})

class GraphModel:
    def __init__(self,n_clusters,seed,anchors,permutations=None,dynamic_alignment=False,anchor_ids=None):
        self.n_clusters,self.seed=n_clusters,int(seed);self.anchors_=[a.copy() for a in anchors];self.n_anchors=len(anchors[0])
        self.dynamic_alignment=dynamic_alignment;self.permutations_=permutations
        self.anchor_ids_=None if anchor_ids is None else np.asarray(anchor_ids,int).copy()
        self.anchor_slots_={} if anchor_ids is None else {int(i):j for j,i in enumerate(anchor_ids)}
        self.deleted_=set();self.profile_={k:0. for k in PROFILE};self.profile_['fusion_iterations']=0
        self.retained_row_reads_=0;self.retained_feature_reads_=0;self.guard_=False;self.allowed_reads_=set()
        self.anchor_converged_=True;self.anchor_iterations_=0;self.events_=[];self.n_rechecked_=0

    def fit(self,views):
        self.views_=views;self.n_original_=len(views[0]);t=time.perf_counter();self.caches_=[];bs=[];assignments=[]
        for x,a in zip(views,self.anchors_):
            order,d=nearest(x,a);self.caches_.append(RowCache(order,d));bs.append(sparse_rows(order,d,self.n_anchors));assignments.append(order[:,0])
        v=len(views);self.cross_=[[None]*v for _ in views]
        for i in range(v):
            for j in range(i,v):value=cross_statistics(bs[i],bs[j]);self.cross_[i][j]=value;self.cross_[j][i]=value.T
        self.overlap_=[]
        if self.dynamic_alignment:
            for a in assignments:
                counts=np.zeros((self.n_anchors,self.n_anchors),np.int64);np.add.at(counts,(assignments[0],a),1);self.overlap_.append(counts)
        if self.permutations_ is None:self.permutations_=[np.arange(self.n_anchors) for _ in views]
        self.profile_['row_seconds']+=time.perf_counter()-t
        return self.downstream()

    def downstream(self):
        t=time.perf_counter();m=self.n_anchors;v=len(self.cross_)
        if self.dynamic_alignment:
            self.permutations_=[np.arange(m)]
            for counts in self.overlap_[1:]:
                r,c=linear_sum_assignment(-counts);self.permutations_.append(c[np.argsort(r)])
        self.profile_['alignment_seconds']+=time.perf_counter()-t;t=time.perf_counter()
        gram=np.array([[self.cross_[i][j][self.permutations_[i],self.permutations_[j]].sum()/PRODUCT_SCALE for j in range(v)] for i in range(v)])
        self.weights_,iterations,conv,self.objective_=fusion(gram)
        self.s0_=np.zeros((m,m))
        for i in range(v):
            for j in range(v):self.s0_+=self.weights_[i]*self.weights_[j]*(self.cross_[i][j][np.ix_(self.permutations_[i],self.permutations_[j])]/PRODUCT_SCALE)
        self.s0_=(self.s0_+self.s0_.T)/2;self.degree_=self.s0_.sum(1);self.profile_['fusion_iterations']=iterations
        self.profile_['fusion_seconds']+=time.perf_counter()-t;t=time.perf_counter()
        inv=1/np.sqrt(np.maximum(self.degree_,1e-15));normal=self.s0_*inv[:,None]*inv[None,:]
        _,vectors=eigh((normal+normal.T)/2,subset_by_index=(m-self.n_clusters,m-1));vectors/=np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-15)
        self.embedding_=vectors;self.profile_['eigen_seconds']+=time.perf_counter()-t;t=time.perf_counter()
        km=KMeans(self.n_clusters,n_init=3,random_state=self.seed,max_iter=1000).fit(vectors)
        self.anchor_labels_=km.labels_;self.spectral_centres_=km.cluster_centers_;self.profile_['spectral_kmeans_seconds']+=time.perf_counter()-t
        self.n_iter_=self.anchor_iterations_+iterations+km.n_iter_;self.converged_=bool(conv and self.anchor_converged_ and km.n_iter_<1000)
        self.labels_=None;self.u_=None;return self

    def _nearest(self,v,ids):
        extra=sum(int(i) not in self.allowed_reads_ for i in ids);self.retained_row_reads_+=extra
        if self.guard_ and extra:raise AssertionError('UPDATE attempted to read retained-row arrays')
        return self.caches_[v].gather(ids)
    def _rows(self,v,ids):return sparse_rows(*self._nearest(v,ids),self.n_anchors)
    def active_ids(self):return np.fromiter((i for i in range(self.n_original_) if i not in self.deleted_),dtype=int,count=self.n_original_-len(self.deleted_))
    def vote(self,b):
        u=np.asarray(b@np.eye(self.n_clusters)[self.anchor_labels_]);return u/np.maximum(u.sum(1,keepdims=True),1e-300)
    def label(self):
        t=time.perf_counter();ids=self.active_ids();b=sum(w*sparse_rows(*cache.gather(ids),self.n_anchors)[:,p] for w,cache,p in zip(self.weights_,self.caches_,self.permutations_)).tocsr()
        self.u_=self.vote(b);self.labels_=self.u_.argmax(1);self.label_ids_=ids;self.profile_['label_seconds']+=time.perf_counter()-t;return self.labels_
    def embed(self,b):
        z=np.asarray(b@self.embedding_);return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-15)
    def query(self,views):
        bs=[];features=[]
        for x,a,p in zip(views,self.anchors_,self.permutations_):
            order,d=nearest(x,a);bs.append(sparse_rows(order,d,self.n_anchors)[:,p]);features.append(np.log(np.maximum(np.sqrt(d[:,[0,-1]]),1e-12)))
        return sum(w*b for w,b in zip(self.weights_,bs)).tocsr(),np.mean(features,axis=0)
    def full_features(self,views):
        b,first=self.query(views);largest=np.asarray(b.max(axis=1).toarray()).ravel();d=np.sort(cdist(self.embed(b),self.spectral_centres_),axis=1)[:,:2]
        return np.column_stack((first,np.log(np.maximum(largest,1e-12)),d[:,1]-d[:,0]))
    def predict_membership(self,views):return self.vote(self.query(views)[0])
    def attack_features(self,views):
        b,first=self.query(views);return np.column_stack((self.vote(b).max(1),np.exp(first[:,0]),np.asarray(b.sum(1)).ravel()))

    def released(self):
        result=ReleasedGraph()
        for attr in ('n_clusters','n_anchors','seed','anchors_','permutations_','weights_','s0_','degree_','embedding_','anchor_labels_','spectral_centres_'):
            setattr(result,attr,getattr(self,attr))
        return result

    def fork(self):
        result=copy(self);result.anchors_=[a.copy() for a in self.anchors_];result.anchor_ids_=None if self.anchor_ids_ is None else self.anchor_ids_.copy()
        result.anchor_slots_=self.anchor_slots_.copy();result.deleted_=self.deleted_.copy();result.caches_=[c.fork() for c in self.caches_]
        v=len(self.cross_);result.cross_=[[None]*v for _ in range(v)]
        for i in range(v):
            for j in range(i,v):value=self.cross_[i][j].copy();result.cross_[i][j]=value;result.cross_[j][i]=value.T
        result.overlap_=[a.copy() for a in self.overlap_];result.profile_={k:0. for k in PROFILE};result.profile_['fusion_iterations']=0
        result.retained_row_reads_=0;result.retained_feature_reads_=0;result.events_=[];result.anchor_iterations_=0;result.labels_=None;result.u_=None
        return result

    def _statistics(self,bs,sign):
        for i in range(len(bs)):
            for j in range(i,len(bs)):
                self.cross_[i][j]+=sign*cross_statistics(bs[i],bs[j])

    def row_delete(self,requests,rng=None,guard=False):
        t=time.perf_counter();result=self.fork();result.allowed_reads_=set(map(int,requests));result.guard_=guard
        for x in requests:
            x=int(x)
            if x in result.deleted_:raise ValueError('Repeated deletion')
            old=[result._rows(v,[x]) for v in range(len(result.views_))];result._statistics(old,-1)
            if result.dynamic_alignment:
                assigned=[int(result._nearest(v,[x])[0][0,0]) for v in range(len(result.views_))]
                for a,counts in zip(assigned,result.overlap_):counts[assigned[0],a]-=1
            result.deleted_.add(x);hit=x in result.anchor_slots_;recomputed=0;view_rows=0
            if hit:
                if rng is None:raise ValueError('A private replacement stream is required')
                if guard:raise AssertionError('Anchor-hit update requires the explicitly permitted retained-data scan')
                slot=result.anchor_slots_.pop(x);y=replacement(result.n_original_,result.anchor_slots_,result.deleted_,rng)
                result.anchor_ids_[slot]=y;result.anchor_slots_[y]=slot
                active=result.active_ids();changed=[]
                for v,features in enumerate(result.views_):
                    result.anchors_[v][slot]=features[y];order,d=result._nearest(v,active)
                    result.retained_feature_reads_+=len(active)
                    new_distance=cdist(features[active],result.anchors_[v][[slot]],'sqeuclidean').ravel()
                    affected=np.any(order==slot,axis=1)|(new_distance<d[:,-1])|((new_distance==d[:,-1])&(slot<order[:,-1]))
                    changed.append(active[affected])
                union=np.unique(np.concatenate(changed));before=[result._rows(v,union) for v in range(len(result.views_))]
                for v,ids in enumerate(changed):
                    order,d=nearest(result.views_[v][ids],result.anchors_[v]);result.caches_[v].put(ids,order,d)
                after=[result._rows(v,union) for v in range(len(result.views_))];result._statistics(before,-1);result._statistics(after,1)
                recomputed=len(union);view_rows=sum(map(len,changed))
            result.events_.append(dict(deleted_index=x,anchor_hit=hit,rows_recomputed=recomputed,view_rows_recomputed=view_rows))
        result.profile_['row_seconds']+=time.perf_counter()-t
        return result.downstream()

class ReleasedGraph:
    """Prediction state only; excludes private indices and retained/deleted caches."""
    vote=GraphModel.vote
    embed=GraphModel.embed
    query=GraphModel.query
    full_features=GraphModel.full_features
    predict_membership=GraphModel.predict_membership
    attack_features=GraphModel.attack_features
