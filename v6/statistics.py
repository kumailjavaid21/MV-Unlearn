import numpy as np
from ..v3.graph import cross_statistics as numpy_cross,PRODUCT_SCALE
try:
    from numba import njit
except ImportError:njit=None

def _cross(li,lp,lv,ri,rp,rv,m):
    hi=np.zeros((m,m),np.int64);lo=np.zeros((m,m),np.int64)
    for row in range(len(lp)-1):
        for a in range(lp[row],lp[row+1]):
            for b in range(rp[row],rp[row+1]):
                val=np.int64(np.rint((lv[a]*rv[b])*1e13));i=li[a];j=ri[b]
                hi[i,j]+=val>>32;lo[i,j]+=val & 4294967295
    for i in range(m):
        for j in range(m):
            hi[i,j]+=lo[i,j]>>32;lo[i,j]&=4294967295
    return (hi<<32)+lo

compiled=njit(nogil=True,fastmath=False,parallel=False,cache=False)(_cross) if njit else None

def cross_statistics(left,right):
    if compiled is None:return numpy_cross(left,right)
    return compiled(left.indices,left.indptr,left.data,right.indices,right.indptr,right.data,left.shape[1])
