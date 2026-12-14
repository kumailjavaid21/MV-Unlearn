"""Training service for shadows; does not expose private mechanism seeds."""
from pathlib import Path
import numpy as np
from ..v2.lira import shadow_membership
from .anchors import public_seed,key
from .factory import build
from .attacks import calibrations
from .graph import STATS_VERSION

def shadows(ctx,strategy,rho,g_scale,directory,m=None,n_shadows=None,record=None):
    n_shadows=n_shadows or ctx['n_shadows']; m=m or ctx['n_anchors']
    name=f'shadows_{key(strategy,rho,g_scale)}_m{m}_s{n_shadows}_{STATS_VERSION}.npz'; path=Path(directory)/name
    if path.exists():
        data=np.load(path); return calibrations(data['statistics'],data['membership'])
    pool=[np.concatenate((t,n)) for t,n in zip(ctx['train'],ctx['never'])]
    membership=shadow_membership(len(pool[0]),n_shadows,public_seed(ctx['seed'],'halves',m))
    stats=[]
    for j,inside in enumerate(membership):
        seed=public_seed(ctx['seed'],'shadow',m,j)
        model=build(ctx,[x[inside] for x in pool],strategy,rho,g_scale,seed,scope=('shadow',m,j),m=m)
        stats.append(model.full_features(pool))
        if record:record(model,'shadow',shadow_index=j)
    stats=np.stack(stats); np.savez_compressed(path,statistics=stats,membership=membership)
    return calibrations(stats,membership)
