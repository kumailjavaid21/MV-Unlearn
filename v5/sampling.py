"""Pure uniform sampling primitives; no master cache, secret IO or seed creation."""
import numpy as np

def sample_indices(n,m,rng):return np.asarray(rng.choice(n,m,replace=False),int)

def replacement(n,anchors,deleted,rng):
    if n-len(deleted)-len(anchors)<=0:raise ValueError('No retained non-anchor available')
    while True:
        candidate=int(rng.integers(n))
        if candidate not in anchors and candidate not in deleted:return candidate

def delete_indices(n,ids,requests,rng):
    ids=list(map(int,ids));slots={value:j for j,value in enumerate(ids)};deleted=set()
    for x in requests:
        x=int(x);deleted.add(x)
        if x in slots:
            slot=slots.pop(x);y=replacement(n,slots,deleted,rng);ids[slot]=y;slots[y]=slot
    return np.asarray(ids,int)
