import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import minimize
from mvunlearn.v6.graph import GraphModel,coupled_rebuild
from mvunlearn.v6.statistics import cross_statistics
from mvunlearn.v3.graph import cross_statistics as previous_cross
from mvunlearn.v6.lsc import LSCModel

def test_compiled_cross_is_identical_to_per_row_v5():
    rng=np.random.default_rng(2)
    a=sparse.csr_matrix(rng.dirichlet(np.ones(7),23));b=sparse.csr_matrix(rng.dirichlet(np.ones(7),23))
    expected=sum((previous_cross(a[[i]],b[[i]]) for i in range(23)),np.zeros((7,7),np.int64))
    np.testing.assert_array_equal(cross_statistics(a,b),expected)

def test_sparse_aware_lsc_gram_is_bit_identical_to_v5():
    from mvunlearn.v6.lsc_statistics import canonical_gram
    from mvunlearn.v5.lsc import canonical_gram as previous
    rng=np.random.default_rng(82)
    for density in (.05,.4,1.):
        z=rng.normal(size=(38,61));z[rng.random(z.shape)>density]=0
        for a,b in zip(canonical_gram(z),previous(z)):np.testing.assert_array_equal(a,b)

@pytest.mark.parametrize('alpha',[.001,.01,.1])
def test_large_sparse_qp_dispatch_preserves_block_solution_and_kkt(alpha):
    from mvunlearn.v6.lsc import active_qp,block_qp,make_coder
    rng=np.random.default_rng(1801);anchors=rng.normal(size=(400,12));x=3*rng.normal(size=(2,12))
    q,coder,one,projector=make_coder(anchors,alpha);p=x@anchors.T;raw=x@coder.T
    raw-=(raw.sum(1)-1)[:,None]/one.sum()*one[None,:]
    expected,failed=block_qp(q,p,raw,projector,alpha);actual,dispatched_failed=active_qp(q,p,raw,projector,alpha)
    assert failed==dispatched_failed==0
    np.testing.assert_array_equal(actual,expected)
    np.testing.assert_allclose(actual.sum(1),1.,atol=1e-13)
    assert actual.min()>=0
    for z,linear in zip(actual,p):
        gradient=q@z-linear;free=z>1e-10;level=gradient[free].mean()
        assert np.max(abs(gradient[free]-level))<1e-8
        assert np.min(gradient[~free]-level)>-1e-8

def test_sparse_qp_dispatch_falls_back_for_large_optimal_support():
    from mvunlearn.v6.lsc import active_qp,block_qp,vertex_qp,make_coder
    rng=np.random.default_rng(1208);q,_,one,projector=make_coder(rng.normal(size=(400,12)),.1)
    optimum=np.r_[0.,np.full(399,1/399)];p=(q@optimum)[None,:];p[0,0]-=10
    raw=np.linalg.solve(q,p.T).T;raw-=(raw.sum(1)-1)[:,None]/one.sum()*one[None,:]
    assert np.count_nonzero(raw>0)<=2*400//3
    _,capped=vertex_qp(q,p,raw,96);assert capped==1
    expected,failed=block_qp(q,p,raw,projector,.1);actual,dispatched_failed=active_qp(q,p,raw,projector,.1)
    assert failed==dispatched_failed==0
    np.testing.assert_array_equal(actual,expected)
    np.testing.assert_allclose(actual[0],optimum,atol=1e-9)

@pytest.mark.parametrize('alpha',[1.,10.,100.])
def test_low_rank_face_start_preserves_exact_solver_result(alpha):
    from mvunlearn.v6.lsc import active_qp,block_qp,make_coder
    rng=np.random.default_rng(7311);anchors=rng.normal(size=(400,12));x=3*rng.normal(size=(4,12))
    q,coder,one,projector=make_coder(anchors,alpha);p=x@anchors.T;raw=x@coder.T
    raw-=(raw.sum(1)-1)[:,None]/one.sum()*one[None,:]
    expected,f0=block_qp(q,p,raw,projector,alpha);actual,f1=active_qp(q,p,raw,projector,alpha,anchors)
    assert f0==f1==0
    np.testing.assert_array_equal(actual,expected)
    for i in range(len(p)):
        singleton,failed=active_qp(q,p[i:i+1],raw[i:i+1],projector,alpha,anchors)
        assert failed==0;np.testing.assert_array_equal(actual[i],singleton[0])

def test_joint_batch_and_forced_dispatcher_agree_with_cold_rebuild(toy):
    from mvunlearn.v6.private import private_rng
    ids=np.arange(12);model=GraphModel(3,4,[x[ids] for x in toy],anchor_ids=ids).fit(toy)
    request=[0,1,16,30]
    a=model.row_delete(request,private_rng('unit_joint',91),mode='incremental');b=model.row_delete(request,private_rng('unit_joint',91),mode='rebuild')
    np.testing.assert_array_equal(a.anchor_ids_,b.anchor_ids_)
    for left,right in zip(a.cross_,b.cross_):
        for l,r in zip(left,right):np.testing.assert_array_equal(l,r)
    np.testing.assert_array_equal(a.label(),b.label());np.testing.assert_array_equal(a.s0_,b.s0_)
    nonhit=next(i for i in range(72) if i not in a.deleted_ and i not in a.anchor_slots_)
    c=a.row_delete([int(a.anchor_ids_[0]),nonhit],private_rng('unit_joint',92),mode='incremental');cold=coupled_rebuild(c)
    np.testing.assert_array_equal(c.label(),cold.label());np.testing.assert_array_equal(c.s0_,cold.s0_)
    released=c.released()
    assert not hasattr(released,'views_') and not hasattr(released,'caches_') and not hasattr(released,'anchor_ids_')
    np.testing.assert_array_equal(c.full_features(toy),released.full_features(toy))

def test_public_batch_equals_rebuild(toy):
    m=GraphModel(3,4,[x[:12] for x in toy]).fit(toy)
    a=m.row_delete([0,10,19,51],mode='incremental');b=m.row_delete([0,10,19,51],mode='rebuild')
    assert a.retained_row_reads_==a.retained_feature_reads_==0 and a.labels_ is None
    np.testing.assert_array_equal(a.label(),b.label());np.testing.assert_array_equal(a.s0_,b.s0_)
    r=GraphModel(3,4,[x[:12] for x in toy],anchor_ids=np.arange(12)).fit(toy)
    changed=r.row_delete([20,40],mode='incremental')
    assert changed.retained_row_reads_==changed.retained_feature_reads_==0 and changed.labels_ is None

def test_simplex_codes_match_independent_constrained_solver():
    rng=np.random.default_rng(33);x=rng.normal(size=(8,4));a=rng.normal(size=(7,4));model=LSCModel(2,5489,[a],.1).fit([x]);z=model.z_
    for row,point in zip(z,x):
        fit=minimize(lambda w:np.sum((point-w@a)**2)+.1*(w@w),np.ones(7)/7,bounds=[(0,1)]*7,
            constraints=[{'type':'eq','fun':lambda w:w.sum()-1}],method='SLSQP',options={'ftol':1e-12,'maxiter':1000})
        assert fit.success
        np.testing.assert_allclose(row,fit.x,atol=2e-6)
    np.testing.assert_allclose(model.embedding_.T@model.embedding_,np.eye(2),atol=1e-9)
    changed=model.row_delete([0,3]);cold=LSCModel(2,5489,[a],.1).fit([np.delete(x,[0,3],axis=0)])
    np.testing.assert_array_equal(changed.g_,cold.g_);np.testing.assert_array_equal(changed.labels_,cold.labels_)

def test_main_cell_records_all_never_controls_and_private_scores(toy,tmp_path,monkeypatch):
    from mvunlearn.v6 import experiment
    from mvunlearn.v6.factory import Spec
    ctx=dict(dataset='unit',seed=0,prep='DI',dim=50,directory=str(tmp_path),identifier='v6_unit',train=toy,
        never=[x[:20]+.01 for x in toy],public=[x[:20] for x in toy],truth=np.repeat(np.arange(3),24),n_clusters=3,n_init=1,n_shadows=4)
    monkeypatch.setattr(experiment,'prepare',lambda *args:ctx)
    spec=Spec('RANDOM','DI',5)
    experiment.cell_job(('unit',0,spec,'main',[('random',.05)],True))
    with np.load(tmp_path/f'scores_main_{spec.key()}_random_0.05.npz') as data:
        assert int(data['n_positive'])==4
        assert len(data['FRESH-RETRAIN'])==24
        assert len(data['R-DELETE'])==24
    from mvunlearn.v6.factory import build
    restored=experiment.target(ctx,spec);rebuilt=build(ctx,toy,spec,'target');rebuilt.label()
    np.testing.assert_array_equal(restored.s0_,rebuilt.s0_);np.testing.assert_array_equal(restored.labels_,rebuilt.labels_)
    np.testing.assert_array_equal(restored.full_features(toy),rebuilt.full_features(toy))

def test_lsc_random_replacement_and_public_eigengap_remain_exact(toy,tmp_path):
    from mvunlearn.v6.factory import Spec,build,update,fixed_rebuild,label
    ctx=dict(dataset='lsc_unit',seed=1,prep='DI',dim=50,directory=str(tmp_path),identifier='v6_lsc_unit',train=toy,
        never=[x[:20]+.01 for x in toy],public=[x[::2] for x in toy],truth=np.repeat(np.arange(3),24),n_clusters=3,n_init=1,n_shadows=4)
    spec=Spec('RANDOM','DI',5,'LSC',alpha=0.)
    original=build(ctx,toy,spec,'unit');deleted=np.unique([original.anchor_ids_[0],original.anchor_ids_[1],40])
    changed=update(ctx,original,toy,deleted,'R-DELETE','unit_delete');remaining=[np.delete(x,deleted,axis=0) for x in toy]
    cold=fixed_rebuild(changed,remaining)
    np.testing.assert_array_equal(changed.g_,cold.g_);np.testing.assert_array_equal(changed.labels_,cold.labels_)
    assert changed.alpha in (.001,.01,.1,1,10,100,1000)
    from mvunlearn.v6.experiment import target
    first=target(ctx,spec);restored=target(ctx,spec)
    np.testing.assert_array_equal(first.g_,restored.g_);np.testing.assert_array_equal(first.z_,restored.z_)
    np.testing.assert_array_equal(first.full_features(toy),restored.full_features(toy))

@pytest.mark.parametrize('strategy,prep',[('NONPRIVATE','PUBLIC'),('PUBLIC','PUBLIC'),('RANDOM','DI')])
def test_lsc_cell_drops_only_unused_arrays_and_keeps_exact_outputs(toy,tmp_path,monkeypatch,strategy,prep):
    import pandas as pd
    from mvunlearn.v6 import experiment
    from mvunlearn.v6.factory import Spec
    ctx=dict(dataset='lsc_memory_'+strategy,seed=0,prep=prep,dim=50,directory=str(tmp_path),identifier='v6_lsc_memory_'+strategy,train=toy,
        never=[x[:20]+.01 for x in toy],public=[x[::2] for x in toy],truth=np.repeat(np.arange(3),24),n_clusters=3,n_init=1,n_shadows=4)
    monkeypatch.setattr(experiment,'prepare',lambda *args:ctx)
    spec=Spec(strategy,prep,5,'LSC',alpha=0.)
    experiment.cell_job((ctx['dataset'],0,spec,'lsc',[('random',.05),('random',.1)],True))
    audits=pd.read_csv(tmp_path/f'lsc_{spec.key()}_exact.csv')
    assert len(audits)==2 and audits.passed.all()
