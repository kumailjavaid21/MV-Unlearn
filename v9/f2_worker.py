"""F2 worker: one audit case in a fresh process from .npy inputs only (no pickles)."""
import json
import sys

sys.dont_write_bytecode = True

import numpy as np
from scipy import sparse

from . import core
from ..v3.anchors import public_seed


class ArrayBank(core.KeyBank):
    def __init__(self, ids, values):
        self.lookup = {int(i): j for j, i in enumerate(ids)}
        self.values_ = values

    def values(self, ids):
        return self.values_[[self.lookup[int(i)] for i in ids]]


def load(dataset, seed):
    d = core.PRIVATE / 'F2_inputs' / f'{dataset}_{seed}'
    n_clusters, n_init, _ = np.load(d / 'meta.npy')
    train_ids = np.load(d / 'train_ids.npy')
    views = lambda prefix: [np.load(p) for p in sorted(d.glob(f'{prefix}_train_v*.npy'), key=lambda p: int(p.stem.split('_v')[-1]))]
    V = len(list(d.glob('di_train_v*.npy')))
    raw = []
    for v in range(V):
        if (d / f'raw_v{v}.npy').is_file():
            raw.append(np.load(d / f'raw_v{v}.npy'))
        else:
            raw.append(sparse.csr_matrix((np.load(d / f'raw_v{v}_data.npy'), np.load(d / f'raw_v{v}_indices.npy'),
                                          np.load(d / f'raw_v{v}_indptr.npy')), shape=tuple(np.load(d / f'raw_v{v}_shape.npy'))))
    base = dict(dataset=dataset, seed=int(seed), n_clusters=int(n_clusters), n_init=int(n_init), train_ids=train_ids,
                never_ids=np.load(d / 'never_ids.npy'), truth=np.zeros(len(train_ids), int))
    pub = dict(base, prep='PUBLIC', identifier=f'{dataset}_PUBLIC_50_{seed}', train=views('public'))
    di = dict(base, prep='DI', identifier=f'{dataset}_DI_50_{seed}', train=views('di'))
    anchors = [np.load(d / f'public_anchor_v{v}.npy') for v in range(V)]
    perms = [np.load(d / f'public_perm_v{v}.npy') for v in range(V)]
    return pub, di, raw, anchors, perms, ArrayBank(train_ids, np.load(d / 'bank_values.npy')), (d / 'keyed_key.bin').read_bytes(), \
        json.loads((d / 'reservoir_seeds.json').read_text())


def components(model, kind):
    g = model.graph_
    out = {}
    cross = g.cross_
    if kind == 'KEYED-RANDOM+DI':
        p = g.phys_
        cross = [[matrix[np.ix_(p, p)] for matrix in row] for row in cross]
    for i in range(len(cross)):
        for j in range(i, len(cross)):
            out[f'T_v{i}_v{j}'] = np.ascontiguousarray(cross[i][j])
    out['S0'] = g.s0_
    out['weights'] = g.weights_
    out['anchor_labels'] = g.anchor_labels_
    ids, labels = model.labels_by_id()
    out['ids'] = ids
    out['labels'] = labels
    if kind == 'RESERVOIR+SELF':
        for name, value in model.prep_.params():
            out[name] = value
        out['reservoir'] = np.sort(model.ids_[model.reservoir_])
    if kind == 'KEYED-RANDOM+DI':
        out['anchor_ids'] = model.anchor_record_ids()
    return out


def main(dataset, method, seed, target):
    import pathlib
    from threadpoolctl import threadpool_info
    import scipy
    import sklearn
    target = pathlib.Path(target)
    seed = int(seed)
    core.warm_graph()
    pub, di, raw, anchors, perms, bank, key, reservoir_seeds = load(dataset, seed)
    # Reservoir k-means seeds come from the frozen private helper; pass the exported values through.
    core.v7_seed = lambda *scope: reservoir_seeds[scope[-1]]
    core.public_anchors = lambda ctx: (anchors, perms)
    n = len(di['train_ids'])
    deleted = np.random.default_rng(public_seed(seed, 'deletion')).permutation(n)[:max(1, round(n * .01))]
    if method == 'PUBLIC':
        model = core.PublicModel(pub)
    elif method == 'KEYED-RANDOM+DI':
        model = core.KeyedModel(di, key)
    else:
        model = core.ReservoirModel(di, 'SELF', 5, bank, raw=raw)
    changed = model.update(deleted)
    retained = changed.graph_.active_ids()
    ids = changed.ids_[retained]
    if method == 'PUBLIC':
        cold = core.cold_public(pub, [v[retained] for v in pub['train']], ids)
    elif method == 'KEYED-RANDOM+DI':
        cold = core.cold_keyed(di, [v[retained] for v in di['train']], ids, key)
    else:
        cold = core.cold_reservoir(di, 'SELF', 5, [x[retained] for x in raw], ids, bank)
    left, right = components(changed, method), components(cold, method)
    mismatches = []
    for name in left:
        a, b = left[name], right[name]
        if not (a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)):
            mismatches.append(name)
        np.save(target / f'unlearned__{name}.npy', a)
    info = dict(all_equal=not mismatches, n_components=len(left), n_equal=len(left) - len(mismatches), mismatches=mismatches,
                versions=f'numpy {np.__version__}; scipy {scipy.__version__}; sklearn {sklearn.__version__}; python {sys.version.split()[0]}',
                threadpools=[dict(api=t['internal_api'], threads=t['num_threads'], version=t.get('version')) for t in threadpool_info()])
    (target / 'done.json').write_text(json.dumps(info, indent=2))
    print(json.dumps(info))


if __name__ == '__main__':
    main(*sys.argv[1:5])
