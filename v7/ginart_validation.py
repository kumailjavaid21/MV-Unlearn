import importlib.util
import json
import sys
import time
from contextlib import contextmanager
import numpy as np
import pandas as pd

from ..eval.metrics import quality
from ..v6.graph import GraphModel
from ..v3.anchors import public_seed
from .common import ROOT,OUTPUT,prepare
from .private import seed
from .ginart_adapters import QLearner,lloyd,paper_epsilon,paper_width


def upstream():
    spec=importlib.util.spec_from_file_location('ginart_unmodified_v7',ROOT/'third_party/deletion-efficient-kmeans/del_eff_kmeans.py')
    module=importlib.util.module_from_spec(spec);saved=sys.dont_write_bytecode
    try:sys.dont_write_bytecode=True;spec.loader.exec_module(module)
    finally:sys.dont_write_bytecode=saved
    return module


@contextmanager
def original_randomness(scope):
    state=np.random.get_state();np.random.seed(seed('ginart_unmodified',scope))
    try:yield
    finally:np.random.set_state(state)


def toy_data():
    random=np.random.default_rng(20190705012)
    return np.concatenate([random.multivariate_normal(mean,np.eye(2)*.05,size=n) for mean,n in [([2,0],500),([0,2],500),([-1.5,-1.5],800)]])


def forward_validation():
    module=upstream();x=toy_data();rows=[]
    q=module.QKmeans(3,.05)
    with original_randomness('toy_Q'):q.run(x.copy())
    phases=.5-q.phase_record
    repeated=QLearner(x,np.arange(len(x)),3,('validation_Q',),len(x),epsilon_factor=.05/paper_epsilon(len(x),3,2),initial=q.analog_c_meta[0].copy(),phases=phases).fit()
    error=float(np.max(np.abs(q.model-repeated.centres_)))
    rows.append(dict(method='Q',case='notebook Gaussian toy, recorded initialization/phases',max_abs_centre_difference=error,passed=error<1e-12,unmodified_loss=q.minloss,adapter_loss=repeated.loss_))
    dc=module.DCKmeans([3,3],[1,16]);recorded={};saved=sys.getprofile()
    def profile(frame,event,arg):
        if event=='return' and frame.f_code.co_name=='_init_centroids' and frame.f_code.co_filename.endswith('del_eff_kmeans.py'):
            obj=frame.f_locals['self'];recorded[id(obj)]=obj.centroids.copy()
    try:
        sys.setprofile(profile)
        with original_randomness('toy_DC'):dc.run(x.copy())
    finally:sys.setprofile(saved)
    parent=np.zeros_like(dc.data[0]);errors=[]
    for leaf in dc.dc_tree[-1]:
        centres=lloyd(leaf.data,np.arange(len(leaf.data)),3,('validation_DC_leaf',),len(leaf.data),initial=recorded[id(leaf)])
        errors.append(float(np.max(np.abs(centres-leaf.centroids))))
        parent[list(leaf.data_prop)]=centres
    root=dc.dc_tree[0][0]
    merged=lloyd(parent,np.arange(len(parent)),3,('validation_DC_root',),len(parent),initial=recorded[id(root)])
    error=max(errors+[float(np.max(np.abs(merged-dc.centroids)))])
    rows.append(dict(method='DC',case='notebook Gaussian toy, recorded partition/node initializations',max_abs_centre_difference=error,passed=error<1e-12,unmodified_loss=np.nan,adapter_loss=np.nan))
    return pd.DataFrame(rows)


def run_appendix():
    destination=OUTPUT/'unmodified_prototype_appendix.csv'
    if destination.exists() and len(pd.read_csv(destination))==4:return
    validation=forward_validation();validation.to_csv(OUTPUT/'ginart_toy_validation.csv',index=False)
    if not validation.passed.all():raise AssertionError('Conditional toy forward comparison failed')
    module=upstream();rows=[]
    for kind in ('Q','DC'):
        started=time.perf_counter()
        try:
            x=toy_data();model=module.QKmeans(3,.05) if kind=='Q' else module.DCKmeans([3,3],[1,16])
            with original_randomness(('appendix_toy',kind)):
                result=model.run(x.copy());model.delete(0)
            rows.append(dict(label='unmodified prototype',dataset='notebook Gaussian toy',method=kind,status='completed one fit and deletion',seconds=time.perf_counter()-started,used_in_comparisons=False))
        except Exception as error:
            rows.append(dict(label='unmodified prototype',dataset='notebook Gaussian toy',method=kind,status='failed',error=type(error).__name__+': '+str(error),seconds=time.perf_counter()-started,used_in_comparisons=False))
    ctx=prepare('Handwritten',0,'PUBLIC');m=20*ctx['n_clusters']
    for kind in ('Q','DC'):
        started=time.perf_counter();models=[];centres=[];parameters=[]
        try:
            for view,x in enumerate(ctx['train']):
                epsilon=paper_epsilon(len(x),m,x.shape[1]);width=paper_width(len(x))
                model=module.QKmeans(m,epsilon) if kind=='Q' else module.DCKmeans([m,m],[1,width])
                with original_randomness(('appendix_Handwritten',kind,view)):
                    result=model.run(x.copy())
                centres.append(result[0] if kind=='Q' else result);models.append(model);parameters.append(epsilon if kind=='Q' else width)
            graph=GraphModel(ctx['n_clusters'],public_seed(0,'spectral'),centres,dynamic_alignment=True).fit(ctx['train']);labels=graph.label()
            metric=quality(labels,ctx['truth']);before=time.perf_counter()
            for view,model in enumerate(models):
                with original_randomness(('appendix_Handwritten_delete',kind,view)):model.delete(0)
            rows.append(dict(label='unmodified prototype',dataset='Handwritten',seed=0,method=kind,status='completed fit and one deletion (known correctness defects)',seconds=time.perf_counter()-started,delete_anchor_seconds=time.perf_counter()-before,**metric,parameters=json.dumps(parameters),used_in_comparisons=False))
        except Exception as error:
            rows.append(dict(label='unmodified prototype',dataset='Handwritten',seed=0,method=kind,status='failed',error=type(error).__name__+': '+str(error),seconds=time.perf_counter()-started,parameters=json.dumps(parameters),used_in_comparisons=False))
        pd.DataFrame(rows).to_csv(destination,index=False)
    pd.DataFrame(rows).to_csv(destination,index=False)
