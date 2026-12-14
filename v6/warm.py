import numpy as np
from scipy import sparse

def warm_graph():
    from .statistics import compiled,cross_statistics
    if compiled is not None and not compiled.signatures:
        a=sparse.csr_matrix(np.array([[.25,.75],[.5,.5]]));cross_statistics(a,a)

def warm_lsc():
    from .lsc import active_qp
    from ..v5.lsc import canonical_gram
    warm_graph()
    if not active_qp.signatures:active_qp(np.eye(2),np.zeros((1,2)),np.full((1,2),.5))
    active_qp(np.eye(2),np.zeros((1,2)),np.full((1,2),.5),None,.001)
    active_qp(np.eye(2),np.zeros((1,2)),np.full((1,2),.5),np.eye(2)-.5,.1)
    active_qp(np.eye(2),np.zeros((1,2)),np.full((1,2),.5),np.eye(2)-.5,.1,np.eye(2))
    canonical_gram(np.full((1,2),.5))
    from .lsc_statistics import canonical_gram as sparse_aware
    z=np.random.default_rng(981).normal(size=(12,17));z[np.random.default_rng(982).random(z.shape)<.8]=0
    for a,b in zip(canonical_gram(z),sparse_aware(z)):np.testing.assert_array_equal(a,b)
    dense=np.random.default_rng(983).normal(size=(7,37))
    for a,b in zip(canonical_gram(dense),sparse_aware(dense)):np.testing.assert_array_equal(a,b)
