"""Corrected Q/DC anchor services; upstream checkout is never modified.

See results/v7/ginart_corrections.md for paper references and executable
counterexamples. All random choices are domain-separated private streams.
"""
from copy import copy
import time
import numpy as np
from scipy.spatial.distance import cdist

from ..v3.anchors import public_seed
from ..v6.factory import Spec,anchor_count
from ..v6.graph import GraphModel
from .common import SPECS
from .private import rng,KeyBank
from .reservoir import lift_graph


def paper_epsilon(n,k,d):
    return float(2.**np.rint(-np.log10(n/(k*d**1.5))-3))


def paper_width(n):
    return max(1,int(2.**np.rint(.3*np.log2(n))))


def kpp(x,ids,k,scope,population):
    """Algorithm 7's categorical law, coupled using exponential races.

    Removing a nonselected point leaves each race winner unchanged. Priorities
    are regenerated transiently by the fit service, not retained or released.
    """
    if len(x)<k:raise ValueError('Fewer points than required centres')
    chosen=[];nearest=np.full(len(x),np.inf);ids=np.asarray(ids,int)
    for step in range(k):
        priorities=rng('ginart_kpp',scope,step).exponential(size=population)[ids]
        if step==0:scores=priorities
        elif np.any(nearest>0):scores=np.divide(priorities,nearest,out=np.full(len(x),np.inf),where=nearest>0)
        else:scores=priorities
        if chosen:scores[np.asarray(chosen,int)]=np.inf
        index=int(np.argmin(scores));chosen.append(index)
        delta=x-x[index];nearest=np.minimum(nearest,np.einsum('ij,ij->i',delta,delta))
    return x[chosen].copy(),np.asarray(chosen,int)


def partition(x,centres):
    distances=cdist(x,centres,'sqeuclidean');labels=distances.argmin(1)
    counts=np.bincount(labels,minlength=len(centres)).astype(np.int64)
    sums=np.zeros_like(centres);np.add.at(sums,labels,x)
    return sums,counts,float(distances[np.arange(len(x)),labels].sum())


def lloyd(x,ids,k,scope,population,iterations=10,initial=None):
    centres,_=kpp(x,ids,k,scope,population) if initial is None else (np.asarray(initial,float).copy(),None)
    for _ in range(iterations):
        sums,counts,_=partition(x,centres)
        centres=np.divide(sums,counts[:,None],out=centres.copy(),where=counts[:,None]>0)
    return centres


def quantize(analog,epsilon,phase):
    return epsilon*(np.rint(analog/epsilon-phase)+phase)


def balance(sums,counts,previous,n,k,gamma):
    denominator=np.maximum(counts,gamma*n/k)
    return (sums+(denominator-counts)[:,None]*previous)/denominator[:,None]


class QLearner:
    def __init__(self,x,ids,k,scope,population,epsilon_factor=1.,gamma=.2,iterations=10,initial=None,phases=None):
        self.x,self.ids,self.k=x,np.asarray(ids,int),int(k)
        self.scope,self.population=scope,int(population)
        self.epsilon_factor,self.gamma,self.iterations=float(epsilon_factor),float(gamma),int(iterations)
        self.initial_override,self.phase_override=initial,phases
        self.deleted=set();self.retrained_=False

    def fit(self):
        active=np.array([i for i in range(len(self.x)) if i not in self.deleted],int)
        x=self.x[active];ids=self.ids[active];self.n=len(x)
        self.epsilon=paper_epsilon(self.n,self.k,x.shape[1])*self.epsilon_factor
        if self.initial_override is None:
            centres,positions=kpp(x,ids,self.k,self.scope,self.population)
            self.initial_positions_=frozenset(map(int,active[positions]))
        else:
            centres=np.asarray(self.initial_override,float).copy();self.initial_positions_=frozenset()
        self.initial_centres_=centres.copy();sums,counts,loss=partition(x,centres);self.initial_sse_=loss;layers=[]
        for step in range(self.iterations):
            previous=centres.copy();analog=balance(sums,counts,previous,self.n,self.k,self.gamma)
            phase=rng('ginart_phase',self.scope,step).uniform(-.5,.5,x.shape[1]) if self.phase_override is None else np.asarray(self.phase_override[step])
            quantized=quantize(analog,self.epsilon,phase)
            new_sums,new_counts,new_loss=partition(x,quantized);accepted=bool(new_loss<loss)
            layers.append(dict(previous=previous,sums=sums.copy(),counts=counts.copy(),phase=phase,quantized=quantized,sse=new_loss,accepted=accepted))
            if not accepted:break
            centres,sums,counts,loss=quantized,new_sums,new_counts,new_loss
        self.centres_,self.layers_,self.loss_=centres,layers,loss/self.n
        return self

    def delete(self,requests):
        requests=np.asarray(requests,int)
        if any(int(i) in self.deleted for i in requests):raise ValueError('Repeated deletion')
        result=copy(self);result.deleted=self.deleted|set(map(int,requests));result.n=self.n-len(requests);result.retrained_=False
        def retrain():
            result.retrained_=True
            return result.fit()
        if self.initial_positions_.intersection(map(int,requests)) or paper_epsilon(result.n,self.k,self.x.shape[1])*self.epsilon_factor!=self.epsilon:
            return retrain()
        removed=self.x[requests];previous_loss=self.initial_sse_-cdist(removed,self.initial_centres_,'sqeuclidean').min(1).sum();updated=[]
        result.initial_sse_=float(previous_loss)
        for layer in self.layers_:
            assignments=cdist(removed,layer['previous'],'sqeuclidean').argmin(1)
            sums=layer['sums'].copy();counts=layer['counts'].copy()
            np.add.at(sums,assignments,-removed);np.add.at(counts,assignments,-1)
            analog=balance(sums,counts,layer['previous'],result.n,self.k,self.gamma)
            quantized=quantize(analog,self.epsilon,layer['phase'])
            coordinates=analog/self.epsilon-layer['phase']
            margin=np.min(np.abs(coordinates-(np.floor(coordinates)+.5)))
            if margin<1e-8 or not np.array_equal(quantized,layer['quantized']):return retrain()
            loss=layer['sse']-cdist(removed,layer['quantized'],'sqeuclidean').min(1).sum()
            if np.array_equal(layer['quantized'],layer['previous']):loss=previous_loss
            elif abs(loss-previous_loss)<=1e-10*max(1.,abs(loss),abs(previous_loss)):return retrain()
            accepted=bool(loss<previous_loss)
            if accepted!=layer['accepted']:return retrain()
            updated.append(dict(layer,sums=sums,counts=counts,sse=float(loss)))
            if accepted:previous_loss=loss
        result.layers_=updated;result.loss_=float(previous_loss/result.n)
        return result


class DCLearner:
    def __init__(self,x,ids,k,scope,population,width='default',iterations=10):
        self.x,self.ids,self.k=x,np.asarray(ids,int),int(k)
        self.scope,self.population,self.requested_width=scope,int(population),width
        self.iterations=int(iterations);self.deleted=set();self.retrained_=False
        self.bank=KeyBank(('ginart_dc_partition',scope),population)

    def nominal_width(self,n):
        return paper_width(n) if self.requested_width=='default' else int(self.requested_width)

    def _leaf(self,positions,leaf):
        positions=np.asarray(positions,int);positions=positions[np.argsort(self.ids[positions],kind='stable')]
        k=min(self.k,len(positions))
        if k==0:return np.empty((0,self.x.shape[1]))
        if k==len(positions):return self.x[positions].copy()
        return lloyd(self.x[positions],self.ids[positions],k,('DC_leaf',self.scope,self.width_,leaf),self.population,self.iterations)

    def _merge(self):
        points=np.concatenate(self.leaf_centres_,axis=0)
        self.root_padded_centres_=max(0,self.k-len(points))
        if len(points)<self.k:
            if not len(points):raise ValueError('Cannot learn centres from an empty dataset')
            self.centres_=np.resize(points,(self.k,points.shape[1])).copy();return
        self.centres_=lloyd(points,np.arange(len(points)),self.k,('DC_root',self.scope,self.width_),len(points),self.iterations)

    def fit(self):
        active=np.array([i for i in range(len(self.x)) if i not in self.deleted],int);self.n=len(active)
        if self.n==0:raise ValueError('Cannot learn centres from an empty dataset')
        width=self.nominal_width(self.n);values=self.bank.values(self.ids)
        while True:
            buckets=np.minimum((values*width).astype(int),width-1);counts=np.bincount(buckets[active],minlength=width)
            if counts.min()>=self.k or width==1:break
            width=max(1,width//2)
        self.width_,self.buckets_,self.counts_=width,buckets,counts
        self.members_=[active[buckets[active]==leaf] for leaf in range(width)]
        self.leaf_centres_=[self._leaf(positions,leaf) for leaf,positions in enumerate(self.members_)]
        self.leaf_cap_count_=int(np.sum(counts<self.k));self._merge();return self

    def delete(self,requests):
        requests=np.asarray(requests,int)
        if any(int(i) in self.deleted for i in requests):raise ValueError('Repeated deletion')
        result=copy(self);result.deleted=self.deleted|set(map(int,requests));result.n=self.n-len(requests);result.retrained_=True
        counts=self.counts_.copy();np.add.at(counts,self.buckets_[requests],-1)
        if self.width_>result.nominal_width(result.n) or np.any(counts<self.k):return result.fit()
        result.counts_=counts;result.members_=list(self.members_);result.leaf_centres_=list(self.leaf_centres_)
        for leaf in np.unique(self.buckets_[requests]):
            positions=np.array([i for i in self.members_[leaf] if int(i) not in result.deleted],int)
            result.members_[leaf]=positions;result.leaf_centres_[leaf]=result._leaf(positions,int(leaf))
        result._merge();return result


class GinartPipeline:
    def __init__(self,ctx,kind,parameter='default'):
        self.dataset,self.split_seed,self.prep=ctx['dataset'],ctx['seed'],'PUBLIC'
        self.views_,self.ids_=ctx['train'],np.asarray(ctx['train_ids'],int)
        self.m=anchor_count(ctx,Spec('NONPRIVATE','PUBLIC',20))[0]
        self.n_clusters=ctx['n_clusters'];self.seed=public_seed(ctx['seed'],'spectral')
        self.kind,self.parameter=kind,parameter;self.deleted_=set();self.learners_=[];self.requests_=0
        started=time.perf_counter()
        for view,x in enumerate(self.views_):
            scope=(kind,self.dataset,self.split_seed,view)
            learner=QLearner(x,self.ids_,self.m,scope,SPECS[self.dataset][0],epsilon_factor=.5 if parameter=='half' else 1.) if kind=='Q' else DCLearner(x,self.ids_,self.m,scope,SPECS[self.dataset][0],width=parameter)
            self.learners_.append(learner.fit())
        anchor_seconds=time.perf_counter()-started
        self._rebuild();self.graph_.profile_['anchor_seconds']=anchor_seconds;self.hit_=False;self.path_='initial'

    def _metadata(self,graph):
        graph.spec_=Spec(self.kind,'PUBLIC',20);graph.anchor_state_=None;graph.fit_seed_=self.split_seed;graph.m_cap_reason_='v7_fixed_capacity'

    def _rebuild(self):
        active=np.array([i for i in range(len(self.ids_)) if i not in self.deleted_],int)
        graph=GraphModel(self.n_clusters,self.seed,[learner.centres_ for learner in self.learners_],dynamic_alignment=True)
        self._metadata(graph);graph.anchor_iterations_=10;graph.fit([x[active] for x in self.views_])
        self.graph_=lift_graph(graph,self.views_,self.deleted_) if self.deleted_ else graph

    def delete(self,requests):
        requests=np.asarray(requests,int);result=copy(self);result.deleted_=self.deleted_|set(map(int,requests));result.requests_+=len(requests)
        started=time.perf_counter()
        result.learners_=[learner.delete(requests) for learner in self.learners_]
        anchor_seconds=time.perf_counter()-started
        result.hit_=any(learner.retrained_ for learner in result.learners_)
        result.anchors_changed_=any(not np.array_equal(old.centres_,new.centres_) for old,new in zip(self.learners_,result.learners_))
        if result.anchors_changed_:result._rebuild();result.path_='rebuild_anchor_changed'
        else:result.graph_=self.graph_.row_delete(requests,mode='auto');result.path_=result.graph_.dispatcher_path_
        result.graph_.profile_['anchor_seconds']=anchor_seconds
        return result

    def label(self):return self.graph_.label()
    def full_features(self,views):return self.graph_.full_features(views)
    def released(self):return self.graph_.released()

    def cold(self):
        result=copy(self);result.learners_=[]
        for learner in self.learners_:
            cloned=copy(learner);cloned.fit();result.learners_.append(cloned)
        result._rebuild();return result

    def __getstate__(self):
        state=self.__dict__.copy();learners=[]
        for learner in self.learners_:
            cloned=copy(learner);cloned.x=None;learners.append(cloned)
        state['learners_']=learners;return state
