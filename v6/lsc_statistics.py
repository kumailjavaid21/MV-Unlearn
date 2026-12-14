"""Bit-identical canonical Gram sums, skipping exact zero code products."""
import numpy as np
from scipy import sparse
from numba import njit
from ..v5.lsc import canonical_gram as dense_gram

@njit(nogil=True,fastmath=False,parallel=False,cache=False)
def _bounded_dense(z):
    # Simplex codes give a provable int64 bound. Work on small output tiles so
    # each row updates L1-resident accumulators instead of streaming two full
    # q-by-q limbs through memory. Split into the identical limbs at the end.
    n,q=z.shape;total=np.zeros(q*(q+1)//2,np.int64);width=32
    for i0 in range(0,q,width):
        for j0 in range(i0,q,width):
            block=np.zeros((width,width),np.int64);ni=min(width,q-i0);nj=min(width,q-j0)
            for row in range(n):
                for a in range(ni):
                    first=a if i0==j0 else 0;value=z[row,i0+a]
                    for b in range(first,nj):block[a,b]+=np.int64(np.rint((value*z[row,j0+b])*1e13))
            for a in range(ni):
                i=i0+a;base=i*q-i*(i-1)//2;first=a if i0==j0 else 0
                for b in range(first,nj):total[base+j0+b-i]=block[a,b]
    return total>>32,total & 4294967295

@njit(nogil=True,fastmath=False,parallel=False,cache=False)
def _sparse_gram(indices,indptr,data,q):
    size=q*(q+1)//2;hi=np.zeros(size,np.int64);lo=np.zeros(size,np.int64)
    for row in range(len(indptr)-1):
        for a in range(indptr[row],indptr[row+1]):
            i=indices[a];base=i*q-i*(i-1)//2
            for b in range(a,indptr[row+1]):
                pos=base+indices[b]-i;value=np.int64(np.rint((data[a]*data[b])*1e13))
                hi[pos]+=value>>32;lo[pos]+=value & 4294967295
    for pos in range(size):hi[pos]+=lo[pos]>>32;lo[pos]&=4294967295
    return hi,lo

def canonical_gram(z):
    z=np.ascontiguousarray(z,dtype=np.float64)
    if np.count_nonzero(z)>.5*z.size:
        maximum=float(np.max(np.abs(z))) if z.size else 0.
        if np.isfinite(maximum) and len(z)*maximum*maximum*1e13<2**62:return _bounded_dense(z)
        return dense_gram(z)
    if z.size:
        maximum=max(float(z.max()),-float(z.min()))
        if not np.isfinite(maximum) or maximum*maximum*1e13>=2**62:raise OverflowError('Code product exceeds canonical range')
    csr=sparse.csr_matrix(z);return _sparse_gram(csr.indices,csr.indptr,csr.data,z.shape[1])
