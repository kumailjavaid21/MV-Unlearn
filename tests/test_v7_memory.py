from types import SimpleNamespace
import numpy as np
from mvunlearn.v5.graph import RowCache
from mvunlearn.v7.memory import array_bytes,resident,logical_row_bytes


def test_memory_counts_shared_backing_and_persistent_overlays_once():
    a=np.zeros((10,6),dtype=np.int64);d=np.zeros((10,6))
    root=RowCache(a,d);child=RowCache(parent=root)
    child.put([1],a[[1]],d[[1]])
    assert array_bytes([child,root,a,a.T])==a.nbytes+d.nbytes+2*6*8
    full=np.zeros((10,20),dtype=np.int64);view=full[:,:6];distances=np.zeros((10,6))
    cache=RowCache(view,distances)
    assert array_bytes(cache)==full.nbytes+distances.nbytes
    assert logical_row_bytes([cache])==view.nbytes+distances.nbytes


def test_memory_counts_private_bank_by_metadata_without_key_read():
    class Bank:
        path='private-test';population=123
        def values(self,*args):raise AssertionError('Profiling must not read key values')
    a=np.zeros((3,2));released=SimpleNamespace(anchors_=[a])
    graph=SimpleNamespace(caches_=[],anchors_=[a],anchor_ids_=None)
    model=SimpleNamespace(graph_=graph,bank=Bank(),views_=[np.zeros((10,2))],released=lambda:released)
    parts=resident(model)
    assert parts['private_key_bytes']==123*8
    assert parts['released_array_bytes']==a.nbytes
    assert parts['feature_store_bytes']==10*2*8
    graph.views_=[model.views_[0].copy()]
    assert resident(model)['feature_store_bytes']==2*10*2*8
    graph.views_=model.views_
    assert resident(model)['feature_store_bytes']==10*2*8
