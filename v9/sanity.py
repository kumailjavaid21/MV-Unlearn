"""Step-1 sanity check: reproduce four frozen MNIST-10k seed-0 accuracies exactly."""
import json

import numpy as np
import pandas as pd

from . import core
from ..eval.metrics import quality
from ..v6.factory import Spec, build


def main():
    core.warm_graph()
    frozen = pd.read_csv(core.ROOT / 'results/v6_1/utility_base_fits.csv', float_precision='round_trip')
    reservoir = pd.read_csv(core.ROOT / 'results/v7/reservoir_utility_seeds.csv', float_precision='round_trip')
    pick = lambda frame, **kw: frame.loc[np.logical_and.reduce([frame[k].eq(v) for k, v in kw.items()]), 'acc'].item()
    pub, di = core.context('MNIST-10k', 0, 'PUBLIC'), core.context('MNIST-10k', 0, 'DI')
    rows = []
    graph = build(pub, pub['train'], Spec('NONPRIVATE', 'PUBLIC', 20), 'target')
    rows.append(('NONPRIVATE+PUBLIC-PREP', quality(graph.label(), pub['truth'])['acc'],
                 pick(frozen, dataset='MNIST-10k', seed=0, strategy='NONPRIVATE', prep='PUBLIC', multiple=20), 'results/v6_1/utility_base_fits.csv'))
    rows.append(('PUBLIC', core.acc(core.PublicModel(pub), pub)['acc'],
                 pick(frozen, dataset='MNIST-10k', seed=0, strategy='PUBLIC', prep='PUBLIC', multiple=20), 'results/v6_1/utility_base_fits.csv'))
    graph = build(di, di['train'], Spec('RANDOM', 'DI', 20), 'target')
    rows.append(('RANDOM+DI', quality(graph.label(), di['truth'])['acc'],
                 pick(frozen, dataset='MNIST-10k', seed=0, strategy='RANDOM', prep='DI', multiple=20), 'results/v6_1/utility_base_fits.csv'))
    model = core.ReservoirModel(di, 'DI', 5, core.bank('MNIST-10k', 0))
    rows.append(('RESERVOIR+DI r=5m', core.acc(model, di)['acc'],
                 pick(reservoir, dataset='MNIST-10k', seed=0, prep='DI', r_multiple=5), 'results/v7/reservoir_utility_seeds.csv'))
    frame = pd.DataFrame(rows, columns=['method', 'acc_v9', 'acc_frozen', 'source'])
    frame['exact'] = frame.acc_v9.eq(frame.acc_frozen)
    frame.insert(0, 'seed', 0)
    frame.insert(0, 'dataset', 'MNIST-10k')
    frame.to_csv(core.OUTPUT / 'sanity.csv', index=False)
    print(frame.to_string(index=False))
    if not frame.exact.all():
        raise SystemExit('SANITY FAILED')


if __name__ == '__main__':
    main()
