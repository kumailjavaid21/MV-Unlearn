"""Expected failures are minimal counterexamples in the unmodified checkout.

The paired adapter tests exercise the corrected behaviour. See the correction
ledger for algorithm/page references. No functions in the checkout are patched.
"""
import importlib.util
import sys
import numpy as np
import pytest

from mvunlearn.v7.common import ROOT
from mvunlearn.v7.private import seed
from mvunlearn.v7.ginart_adapters import QLearner,DCLearner,kpp,lloyd


def upstream():
    spec=importlib.util.spec_from_file_location('ginart_unmodified_unit',ROOT/'third_party/deletion-efficient-kmeans/del_eff_kmeans.py')
    module=importlib.util.module_from_spec(spec);saved=sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode=True;spec.loader.exec_module(module)
    finally:sys.dont_write_bytecode=saved
    np.random.seed(seed('upstream_bug_fixture'))
    return module


def qfixture(iterations=1):
    module=upstream();model=module.QKmeans(1,100.,iters=iterations)
    model._set_data(np.array([[2.],[4.],[8.]]));model._init_placeholders_q();model._init_metadata()
    model.kpp_inits={1};model.model=np.array([[0.]]);model.model_assignment=np.zeros(3,int);model.minloss=1.
    model.analog_c_meta[0]=0.;model.analog_c_meta[1:]=14/3
    model.q_c_meta[:]=0.;model.phase_record[:]=.5;model.clustersizes_record[:]=3
    return model


@pytest.mark.xfail(strict=True,reason='C1: first k-means++ point is not recorded by upstream')
def test_upstream_initial_point_is_tracked():
    model=upstream().Kmeans(1);model._set_data(np.arange(6,dtype=float)[:,None]);model._init_centroids()
    first=int(model.centroids[0]);assert first in model.kpp_inits


@pytest.mark.xfail(strict=True,reason='C2: deleting x from a mean requires renormalisation')
def test_upstream_deleted_mean_is_correct():
    model=qfixture();model.delete(0)
    assert model.analog_c_meta[1,0,0]==6.


@pytest.mark.xfail(strict=True,reason='C3: upstream writes iteration i-1, corrupting initial metadata')
def test_upstream_initial_metadata_stays_immutable():
    model=qfixture(2);initial=model.analog_c_meta[0].copy();model.delete(0)
    np.testing.assert_array_equal(model.analog_c_meta[0],initial)


@pytest.mark.xfail(strict=True,reason='C4: certified deletion leaves a zero placeholder and drops a live final row')
def test_upstream_retained_rows_are_real_rows():
    model=qfixture();model.delete(0)
    np.testing.assert_array_equal(model.data[:model.n],np.array([[4.],[8.]]))


@pytest.mark.xfail(strict=True,reason='C5: initial SSE is not used as the first quantization acceptance bound')
def test_upstream_never_accepts_worse_than_initial_loss():
    model=upstream().QKmeans(2,1000.,iters=1);_,_,loss=model.run(np.array([[0.],[0.],[1.],[1.]]))
    assert loss==0.


@pytest.mark.xfail(strict=True,reason='C6: DC propagation writes the child level rather than its parent')
def test_upstream_updates_parent_prototypes():
    model=upstream().DCKmeans([2,2],[1,2]);model.run(np.arange(40,dtype=float).reshape(20,2))
    leaf=model.dc_tree[-1][model.data_partition_table[0]];model.delete(0)
    np.testing.assert_array_equal(model.data[0][list(leaf.data_prop)],leaf.centroids)


@pytest.mark.xfail(strict=True,reason='C7: popping then assigning the final list index raises IndexError')
def test_upstream_deletes_last_index():
    model=upstream().DCKmeans([2,2],[1,2]);model.run(np.arange(40,dtype=float).reshape(20,2))
    model.delete(19);assert model.n==19


@pytest.mark.xfail(strict=True,reason='C8: empty/small leaves and zero D-squared probabilities are unhandled')
def test_upstream_handles_small_leaves():
    model=upstream().DCKmeans([3,3],[1,32]);model.run(np.arange(40,dtype=float).reshape(20,2))
    assert np.isfinite(model.centroids).all()


@pytest.mark.xfail(strict=True,reason='C9: certification assigns a removed point using updated means rather than the partition-defining previous centres')
def test_upstream_uses_partition_defining_centres():
    model=upstream().QKmeans(2,100.,iters=1)
    model._set_data(np.array([[-4.],[0.],[4.],[6.],[6.]]));model._init_placeholders_q();model._init_metadata()
    model.kpp_inits={0,3};model.model=np.zeros((2,1));model.model_assignment=np.zeros(5,int);model.minloss=1.
    model.analog_c_meta[1,:,0]=[0.,6.];model.q_c_meta[0,:,0]=[0.,10.]
    model.phase_record[:]=.5;model.clustersizes_record[0]=[3,2]
    model.delete(2)
    np.testing.assert_array_equal(model.clustersizes_record[0],np.array([2,2]))


def test_adapter_initial_and_zero_probability_cases():
    x=np.ones((6,2));centres,positions=kpp(x,np.arange(6),3,('correction_C1_C8',),6)
    assert len(set(positions))==3 and centres.shape==(3,2) and np.isfinite(centres).all()


def test_adapter_means_metadata_and_logical_rows():
    x=np.array([[2.],[4.],[8.]])
    model=QLearner(x,np.arange(3),1,('correction_C2_C3_C4',),3,epsilon_factor=800.,iterations=1,initial=np.array([[0.]]),phases=np.zeros((1,1))).fit()
    initial=model.initial_centres_.copy();changed=model.delete([0])
    np.testing.assert_array_equal(changed.initial_centres_,initial)
    assert changed.layers_[0]['sums'][0,0]/changed.layers_[0]['counts'][0]==6.
    np.testing.assert_array_equal(changed.x[[i for i in range(3) if i not in changed.deleted]],np.array([[4.],[8.]]))


def test_adapter_rejects_bad_first_quantization():
    model=QLearner(np.array([[0.],[0.],[1.],[1.]]),np.arange(4),2,('correction_C5',),4,epsilon_factor=8000.,iterations=1,initial=np.array([[0.],[1.]]),phases=np.array([[.25]])).fit()
    assert model.loss_==0.;np.testing.assert_array_equal(model.centres_,np.array([[0.],[1.]]))


def test_adapter_parent_propagation_last_index_and_leaf_cap():
    x=np.arange(40,dtype=float).reshape(20,2)
    model=DCLearner(x,np.arange(20),2,('correction_C6_C7',),20,width=2).fit();changed=model.delete([19])
    prototypes=np.concatenate(changed.leaf_centres_)
    expected=lloyd(prototypes,np.arange(len(prototypes)),2,('DC_root',changed.scope,changed.width_),len(prototypes),10)
    np.testing.assert_array_equal(changed.centres_,expected);assert changed.n==19
    tiny=DCLearner(x[:4],np.arange(4),6,('correction_C8',),4,width=32).fit()
    assert tiny.width_==1 and tiny.leaf_cap_count_==1 and tiny.root_padded_centres_==2 and tiny.centres_.shape==(6,2)


def test_adapter_uses_partition_defining_centres():
    x=np.array([[-4.],[0.],[4.],[6.],[6.]])
    model=QLearner(x,np.arange(5),2,('correction_C9',),5,epsilon_factor=800.,iterations=1,initial=np.array([[0.],[10.]]),phases=np.zeros((1,1))).fit()
    changed=model.delete([2])
    np.testing.assert_array_equal(changed.layers_[0]['counts'],np.array([2,2]))
