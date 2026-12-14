import numpy as np
from scipy import sparse
from mvunlearn.v5.protocol import DIPrep
from mvunlearn.v5.graph import GraphModel
from mvunlearn.v5.private import private_rng,sample_indices

def test_di_sample_invariance_and_projection_reproducibility():
    rng=np.random.default_rng(15);x=rng.normal(size=(33,71))
    a=DIPrep('unit').fit([x]);b=DIPrep('unit').fit([x[:2]])
    np.testing.assert_array_equal(a.projections[0],b.projections[0])
    together=a.transform([x])[0];alone=b.transform([x[[2,5,9]]])[0]
    np.testing.assert_array_equal(alone,together[[2,5,9]])
    np.testing.assert_allclose(np.linalg.norm(together,axis=1),1,atol=1e-14)

def test_sparse_di_is_row_separable():
    x=sparse.csr_array(np.random.default_rng(16).poisson(.5,size=(20,80)));prep=DIPrep('text',True).fit([x])
    np.testing.assert_array_equal(prep.transform([x])[0][[3,7]],prep.transform([x[[3,7]]])[0])

def test_signed_sparse_reuters_uses_data_independent_numeric_extension():
    values=np.array([[0.,-8.44,2.],[-1.,0.,10.],[3.,-2.,0.]])
    prep=DIPrep('signed_text',True).fit([sparse.csr_matrix(values)])
    observed=prep.transform([sparse.csr_matrix(values)])[0]
    expected=np.sign(values)*np.log1p(abs(values));expected/=np.linalg.norm(expected,axis=1,keepdims=True)
    np.testing.assert_allclose(observed,expected,atol=1e-15)
    np.testing.assert_array_equal(observed[[0,2]],prep.transform([sparse.csr_matrix(values[[0,2]])])[0])

def test_random_delete_sequence_equals_cold_rebuild(toy):
    ids=sample_indices(72,12,private_rng('unit','selection'));model=GraphModel(3,17,[x[ids] for x in toy],anchor_ids=ids).fit(toy)
    requests=[int(ids[0]),0,int(ids[3]),19];requests=list(dict.fromkeys(requests))
    for j,x in enumerate(requests):model=model.row_delete([x],private_rng('unit','replacement',j))
    keep=model.active_ids();cold=GraphModel(3,17,model.anchors_).fit([x[keep] for x in toy])
    np.testing.assert_array_equal(model.label(),cold.label());assert np.max(abs(model.s0_-cold.s0_))<1e-8
    assert not set(model.anchor_ids_)&set(requests)

def test_public_and_random_nonhit_update_never_read_retained_rows(toy):
    ids=sample_indices(72,12,private_rng('guard','selection'))
    for random in (False,True):
        model=GraphModel(3,19,[x[ids] for x in toy],anchor_ids=ids if random else None).fit(toy)
        deleted=next(i for i in range(72) if i not in ids)
        result=model.row_delete([deleted],guard=True)
        assert result.retained_row_reads_==result.retained_feature_reads_==0
        assert result.labels_ is None
        cold=GraphModel(3,19,model.anchors_).fit([np.delete(x,deleted,axis=0) for x in toy])
        np.testing.assert_array_equal(result.label(),cold.label())

def test_batch_order_and_duplicate_feature_ties_remain_exact():
    rng=np.random.default_rng(9);x=np.round(rng.normal(size=(40,3)),0);views=[x,x[:,::-1]];ids=np.arange(8)
    model=GraphModel(2,20,[x[ids] for x in views],anchor_ids=ids).fit(views)
    result=model.row_delete([0,1,2,10,3],private_rng('unit','ties'))
    cold=GraphModel(2,20,result.anchors_).fit([x[result.active_ids()] for x in views])
    np.testing.assert_array_equal(result.label(),cold.label());assert np.max(abs(result.s0_-cold.s0_))<1e-8

def test_release_excludes_private_training_and_anchor_indices(toy):
    ids=sample_indices(72,12,private_rng('unit','release'))
    model=GraphModel(3,8,[x[ids] for x in toy],anchor_ids=ids).fit(toy);released=model.released()
    assert not hasattr(released,'views_') and not hasattr(released,'caches_') and not hasattr(released,'anchor_ids_')
    np.testing.assert_array_equal(released.full_features(toy),model.full_features(toy))

def test_public_factory_freezes_public_alignment_for_fresh_and_delete(toy,tmp_path):
    from mvunlearn.v5.factory import Spec,build,update,label,fixed_rebuild
    ctx=dict(directory=str(tmp_path),identifier='public_factory_test',seed=4,n_clusters=3,n_init=1,train=toy,public=[x[::2] for x in toy])
    spec=Spec('PUBLIC');original=build(ctx,toy,spec,'target');deleted=[2,9,18]
    changed=update(ctx,original,toy,deleted,'ROW-DELETE','delete')
    keep=np.ones(72,bool);keep[deleted]=False
    fresh=build(ctx,[x[keep] for x in toy],spec,'fresh',fit_seed=99)
    for a,b,c in zip(original.permutations_,changed.permutations_,fresh.permutations_):
        np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(a,c)
    label(changed);label(fresh)
    np.testing.assert_array_equal(changed.labels_,fresh.labels_)
    assert np.max(abs(changed.s0_-fresh.s0_))<1e-8
    assert changed.retained_row_reads_==changed.retained_feature_reads_==0

def test_prediction_module_imports_no_private_cache_service():
    import subprocess,sys
    from pathlib import Path
    subprocess.run([sys.executable,'-c',"import mvunlearn.v5.graph,sys; assert 'mvunlearn.v3.private_noise' not in sys.modules"],
        cwd=Path(__file__).resolve().parents[2],check=True)
