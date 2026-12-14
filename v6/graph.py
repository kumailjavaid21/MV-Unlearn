from copy import copy
import json,time
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from ..v5.graph import GraphModel as Previous,RowCache
from ..v3.graph import PROFILE
from .statistics import cross_statistics
from .sampling import joint_replacements
from .protocol import OUTPUT

def nearest(x,a,k=5):
    d=cdist(x,a,'sqeuclidean');order=np.argsort(d,axis=1,kind='stable')[:,:min(k+1,len(a))]
    return order,np.take_along_axis(d,order,axis=1)

def rows(order,d,m):
    from scipy import sparse
    k=order.shape[1]-1;numer=np.maximum(d[:,[k]]-d[:,:k],0);den=numer.sum(1,keepdims=True)
    w=np.divide(numer,den,out=np.full_like(numer,1/k),where=den>1e-24)
    return sparse.csr_matrix((w.ravel(),(np.repeat(np.arange(len(order)),k),order[:,:k].ravel())),shape=(len(order),m))

class GraphModel(Previous):
    def __init__(self,*args,k=5,**kwargs):super().__init__(*args,**kwargs);self.k=k
    def fit(self,views):
        self.views_=views;self.n_original_=len(views[0]);t=time.perf_counter();self.caches_=[];bs=[];assignments=[]
        for x,a in zip(views,self.anchors_):
            order,d=nearest(x,a,self.k);self.caches_.append(RowCache(order,d));bs.append(rows(order,d,self.n_anchors));assignments.append(order[:,0])
        v=len(views);self.cross_=[[None]*v for _ in views]
        for i in range(v):
            for j in range(i,v):value=cross_statistics(bs[i],bs[j]);self.cross_[i][j]=value;self.cross_[j][i]=value.T
        self.overlap_=[]
        if self.dynamic_alignment:
            for a in assignments:
                counts=np.zeros((self.n_anchors,self.n_anchors),np.int64);np.add.at(counts,(assignments[0],a),1);self.overlap_.append(counts)
        if self.permutations_ is None:self.permutations_=[np.arange(self.n_anchors) for _ in views]
        self.profile_['row_seconds']+=time.perf_counter()-t;return self.downstream()
    def _rows(self,v,ids):return rows(*self._nearest(v,ids),self.n_anchors)
    def label(self):
        t=time.perf_counter();ids=self.active_ids();b=sum(w*rows(*cache.gather(ids),self.n_anchors)[:,p] for w,cache,p in zip(self.weights_,self.caches_,self.permutations_)).tocsr()
        self.u_=self.vote(b);self.labels_=self.u_.argmax(1);self.label_ids_=ids;self.profile_['label_seconds']+=time.perf_counter()-t;return self.labels_
    def query(self,views):
        bs=[];features=[]
        for x,a,p in zip(views,self.anchors_,self.permutations_):
            order,d=nearest(x,a,self.k);bs.append(rows(order,d,self.n_anchors)[:,p]);features.append(np.log(np.maximum(np.sqrt(d[:,[0,-1]]),1e-12)))
        return sum(w*b for w,b in zip(self.weights_,bs)).tocsr(),np.mean(features,axis=0)
    def released(self):
        result=object.__new__(GraphModel)
        for attr in ('n_clusters','n_anchors','seed','k','anchors_','permutations_','weights_','s0_','degree_','embedding_','anchor_labels_','spectral_centres_'):setattr(result,attr,getattr(self,attr))
        return result
    def _statistics(self,bs,sign):
        for i in range(len(bs)):
            for j in range(i,len(bs)):self.cross_[i][j]+=sign*cross_statistics(bs[i],bs[j])
    def fork(self):
        result=super().fork()
        # Empty overlays can be bypassed without reading or copying retained rows.
        result.caches_=[RowCache(parent=c.parent if c.parent is not None and not c.overrides else c) for c in self.caches_]
        return result
    def cost_features(self,b):
        n=self.n_original_-len(self.deleted_)-b;m=self.n_anchors;v=len(self.views_);dims=sum(x.shape[1] for x in self.views_)
        h=b*m/max(n+b,1) if self.anchor_ids_ is not None else 0
        affected=1-(1-min((self.k+1)/m,1))**h
        shared=(m/200)**3
        return np.array([b*v*(v+1)/2*self.k**2,n*dims*h,n*dims*m*affected,shared,1.]),np.array([n*dims*m,n*v*(v+1)/2*self.k**2,shared,1.])
    def row_delete(self,requests,rng=None,guard=False,mode='auto',sequential=False):
        start=time.perf_counter();requests=np.asarray(requests,int)
        if len(np.unique(requests))!=len(requests) or any(int(i) in self.deleted_ or i<0 or i>=self.n_original_ for i in requests):raise ValueError('Invalid/repeated deletion')
        result=self.fork();result.allowed_reads_=set(map(int,requests));result.guard_=False
        slots=sorted(self.anchor_slots_[int(x)] for x in requests if int(x) in self.anchor_slots_)
        result.deleted_.update(map(int,requests))
        if slots:
            if rng is None:raise ValueError('Private replacement RNG required')
            ys=joint_replacements(self.n_original_,self.anchor_slots_,result.deleted_,len(slots),rng)
            for slot,y in zip(slots,ys):
                result.anchor_slots_.pop(int(result.anchor_ids_[slot]));result.anchor_ids_[slot]=y;result.anchor_slots_[int(y)]=slot
                for a,x in zip(result.anchors_,result.views_):a[slot]=x[y]
        inc,rebuild=self.cost_features(len(requests));result.estimated_incremental_=np.nan;result.estimated_rebuild_=np.nan
        if mode=='auto':
            costs=json.loads((OUTPUT/'dispatcher.json').read_text())
            result.estimated_incremental_=float(inc@costs['incremental']);result.estimated_rebuild_=float(rebuild@costs['rebuild'])
            mode='incremental' if result.estimated_incremental_<=result.estimated_rebuild_ else 'rebuild'
        if mode=='rebuild':result=coupled_rebuild(result)
        elif mode=='incremental':
            old=[result._rows(v,requests) for v in range(len(result.views_))];result._statistics(old,-1)
            if result.dynamic_alignment:
                assigned=[result._nearest(v,requests)[0][:,0] for v in range(len(result.views_))]
                for a,counts in zip(assigned,result.overlap_):np.add.at(counts,(assigned[0],a),-1)
            union=np.empty(0,int);view_rows=0
            if slots:
                active=result.active_ids();changed=[]
                for v,x in enumerate(result.views_):
                    order,d=result._nearest(v,active);result.retained_feature_reads_+=len(active)
                    nd=cdist(x[active],result.anchors_[v][slots],'sqeuclidean')
                    affected=np.any(np.isin(order,slots),axis=1)|np.any((nd<d[:,[-1]])|((nd==d[:,[-1]])&(np.asarray(slots)[None,:]<order[:,[-1]])),axis=1)
                    changed.append(active[affected])
                union=np.unique(np.concatenate(changed));before=[result._rows(v,union) for v in range(len(result.views_))]
                for v,ids in enumerate(changed):result.caches_[v].put(ids,*nearest(result.views_[v][ids],result.anchors_[v],result.k))
                after=[result._rows(v,union) for v in range(len(result.views_))];result._statistics(before,-1);result._statistics(after,1);view_rows=sum(map(len,changed))
            result.rows_recomputed_=len(union);result.view_rows_recomputed_=view_rows
            result.profile_['row_seconds']+=time.perf_counter()-start;result.downstream()
        else:raise ValueError(mode)
        result.dispatcher_path_=mode;result.anchor_hits_=len(slots)
        result.events_=[dict(record=int(x),anchor_hit=int(x) in self.anchor_slots_,rows_recomputed=result.rows_recomputed_ if j==0 else 0,view_rows_recomputed=result.view_rows_recomputed_ if j==0 else 0) for j,x in enumerate(requests)]
        return result

def coupled_rebuild(model):
    ids=model.active_ids();fresh=GraphModel(model.n_clusters,model.seed,model.anchors_,permutations=model.permutations_,dynamic_alignment=model.dynamic_alignment,anchor_ids=None,k=model.k).fit([x[ids] for x in model.views_])
    fresh.views_=model.views_;fresh.n_original_=model.n_original_;fresh.deleted_=model.deleted_.copy();fresh.anchor_ids_=None if model.anchor_ids_ is None else model.anchor_ids_.copy();fresh.anchor_slots_=model.anchor_slots_.copy()
    for cache in fresh.caches_:
        order=np.zeros((model.n_original_,cache.width()),int);d=np.zeros(order.shape);order[ids]=cache.order;d[ids]=cache.distances;cache.order=order;cache.distances=d
    for a in ('spec_','anchor_state_','fit_seed_','m_cap_reason_','estimated_incremental_','estimated_rebuild_'):
        if hasattr(model,a):setattr(fresh,a,getattr(model,a))
    fresh.rows_recomputed_=len(ids);fresh.view_rows_recomputed_=len(ids)*len(model.views_);fresh.retained_row_reads_=0;fresh.retained_feature_reads_=len(ids)*len(model.views_)
    return fresh
