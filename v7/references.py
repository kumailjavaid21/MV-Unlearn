from copy import copy
from types import SimpleNamespace
import pickle
import numpy as np

from ..v3.anchors import public_seed
from ..v6.factory import Spec,matched,build,update,label
from ..v6_1.common import model_for_capacity
from .common import prepare,ROOT
from .private import seed as private_seed


def frozen_graph(ctx,strategy,prep):
    from ..v6.experiment import target
    from ..v6.factory import anchor_count
    spec=Spec(strategy,prep,20)
    for version in ('v6','v6_1'):
        directory=ROOT/'results'/version/'jobs'/ctx['identifier']
        if (directory/f'target_{spec.key()}.pkl').exists():
            return target(dict(ctx,directory=str(directory)),spec),version+' target (read only)'
        if strategy=='PUBLIC' and (directory/f'public_{anchor_count(ctx,spec)[0]}.pkl').exists():
            from ..v6.graph import GraphModel
            with (directory/f'public_{anchor_count(ctx,spec)[0]}.pkl').open('rb') as f:anchors,permutations=pickle.load(f)
            graph=GraphModel(ctx['n_clusters'],public_seed(ctx['seed'],'spectral'),anchors,permutations=permutations,dynamic_alignment=False)
            graph.spec_=spec;graph.anchor_state_=None;graph.fit_seed_=ctx['seed'];graph.m_cap_reason_=anchor_count(ctx,spec)[1]
            graph.fit(ctx['train']);label(graph)
            return graph,version+' frozen PUBLIC cache (read only)'
    raise FileNotFoundError(f'Frozen reference absent: {ctx["identifier"]} {spec.key()}')


class Reference:
    def __init__(self,ctx,method,prep='PUBLIC'):
        strategy='NONPRIVATE' if method in ('MATCHED-RETRAIN','FRESH-RETRAIN') else 'PUBLIC' if method=='ROW-DELETE' else 'RANDOM'
        self.ctx_,self.method,self.prep=ctx,method,prep
        self.views_=ctx['train'];self.ids_=ctx['train_ids'];self.deleted_=set()
        self.graph_,self.source_=frozen_graph(ctx,strategy,prep)
        self.graph_.label();self.m=self.graph_.n_anchors;self.seed=self.graph_.seed
        self.origin_=SimpleNamespace(anchor_state_=self.graph_.anchor_state_,fit_seed_=self.graph_.fit_seed_,n_anchors=self.m,spec_=self.graph_.spec_)
        self.hit_=False;self.path_='initial';self.requests_=0

    def delete(self,requests):
        requests=np.asarray(requests,int);result=copy(self);result.deleted_=self.deleted_|set(map(int,requests));result.requests_+=len(requests)
        if self.method in ('MATCHED-RETRAIN','FRESH-RETRAIN'):
            deleted=np.array(sorted(result.deleted_),int)
            if self.method=='MATCHED-RETRAIN':
                result.graph_=matched(self.ctx_,self.origin_,self.views_,deleted,('v7_reference',result.requests_))
            else:
                keep=np.ones(len(self.ids_),bool);keep[deleted]=False
                result.graph_=build(self.ctx_,[x[keep] for x in self.views_],self.origin_.spec_,('v7_fresh',result.requests_),fit_seed=private_seed('reference_fresh',self.ctx_['dataset'],self.ctx_['seed'],result.requests_,tuple(deleted)),m=self.m)
            result.hit_=True;result.path_='matched_retrain' if self.method=='MATCHED-RETRAIN' else 'fresh_retrain'
        else:
            result.hit_=any(int(i) in self.graph_.anchor_slots_ for i in requests)
            result.graph_=update(self.ctx_,self.graph_,self.views_,requests,self.method,('v7_reference',result.requests_,tuple(map(int,requests))))
            result.path_=result.graph_.dispatcher_path_
        return result

    def label(self):return self.graph_.label()
    def released(self):return self.graph_.released()
    def full_features(self,views):return self.graph_.full_features(views)


def reference(name,seed,method,prep='PUBLIC'):
    return Reference(prepare(name,seed,prep),method,prep)
