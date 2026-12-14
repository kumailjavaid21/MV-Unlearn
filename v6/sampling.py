"""Pure samplers; prediction and attack modules never import the seed cache."""
import numpy as np
from ..v5.sampling import sample_indices

def joint_replacements(n,anchors,deleted,count,rng):
    blocked=set(map(int,anchors))|set(map(int,deleted));chosen=[]
    if n-len(blocked)<count:raise ValueError('Not enough retained non-anchors')
    while len(chosen)<count:
        y=int(rng.integers(n))
        if y not in blocked:chosen.append(y);blocked.add(y)
    return np.asarray(chosen,int)
