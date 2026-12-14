"""V4 LSC mathematics with an optional, bit-identical compiled Gram accumulator."""
from copy import copy
import time
import numpy as np
from scipy.linalg import solve
from ..v3.graph import PROFILE,PRODUCT_SCALE
from ..v4.lsc import LSCModel as Previous,canonical_gram as numpy_gram,subtract_gram

try:
    from numba import njit
except ImportError:
    njit=None

def _accumulate(z):
    q=z.shape[1];size=q*(q+1)//2;hi=np.zeros(size,np.int64);lo=np.zeros(size,np.int64)
    for row in range(z.shape[0]):
        pos=0
        for i in range(q):
            a=z[row,i]
            for j in range(i,q):
                value=np.int64(np.rint((a*z[row,j])*1e13))
                hi[pos]+=value>>32;lo[pos]+=value & 4294967295;pos+=1
    for pos in range(size):
        hi[pos]+=lo[pos]>>32;lo[pos]&=4294967295
    return hi,lo

compiled_gram=njit(nogil=True,fastmath=False,parallel=False,cache=False)(_accumulate) if njit else None
BACKEND='Numba exact int64 limbs (single thread, fastmath=False)' if njit else 'v4 NumPy canonical int64 limbs'

def canonical_gram(z):
    z=np.ascontiguousarray(z,dtype=np.float64)
    if compiled_gram is None:return numpy_gram(z)
    if z.size:
        maximum=max(float(z.max()),-float(z.min()))
        if not np.isfinite(maximum) or maximum*maximum*PRODUCT_SCALE>=2**62:raise OverflowError('Ridge-code row product exceeds canonical range')
    return compiled_gram(z)

class LSCModel(Previous):
    def fit(self,views):
        t=time.perf_counter();self.coders_=[]
        for a in self.anchors_:
            self.coders_.append(solve(a@a.T+self.alpha*np.eye(len(a)),a,assume_a='pos',check_finite=True))
        self.z_,_=self.encode(views);self.gram_hi_,self.gram_lo_=canonical_gram(self.z_)
        self.profile_['row_seconds']+=time.perf_counter()-t;self.stats_backend_=BACKEND
        return self.downstream()

    def row_delete(self,deleted):
        deleted=np.asarray(deleted,int);keep=np.ones(len(self.z_),bool);keep[deleted]=False
        result=copy(self);result.profile_={name:0. for name in PROFILE};result.profile_['fusion_iterations']=0;result.anchor_iterations_=0
        t=time.perf_counter();dhi,dlo=canonical_gram(self.z_[deleted]);result.gram_hi_,result.gram_lo_=subtract_gram(self.gram_hi_,self.gram_lo_,dhi,dlo)
        result.z_=self.z_[keep];result.profile_['row_seconds']+=time.perf_counter()-t;result.stats_backend_=BACKEND
        return result.downstream()
