"""1.4 Cost of the pin: 50 single deletions on NUS-WIDE-OBJ seed 0 with 8 threads, free vs pinned.

python -B -m mvunlearn.v9_1.cost <free|pinned>   (fresh process, 8 threads, nothing else running)
"""
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd

from ..v9 import core
from ..v9.common import make, singles, timed
from .pin import openmp_threads, pinned

OUT = Path(__file__).resolve().parents[1] / 'results' / 'v9_1'


def main(mode):
    core.warm_graph()
    rows = []
    with (pinned() if mode == 'pinned' else nullcontext()):
        for method in ('PUBLIC', 'RESERVOIR+SELF'):
            model = make(method, 'NUS-WIDE-OBJ', 0)
            for request, record in enumerate(singles(model.ctx), 1):
                changed, seconds = timed(lambda: model.update(np.array([int(record)])))
                rows.append(dict(dataset='NUS-WIDE-OBJ', seed=0, method=method, mode=mode, threads=openmp_threads(),
                                 request=request, hit=bool(changed.hit_), update_seconds=seconds))
    frame = pd.DataFrame(rows)
    path = OUT / 'cost_requests.csv'
    frame.to_csv(path, mode='a', header=not path.is_file(), index=False)
    print(frame.groupby('method').update_seconds.mean().mul(1e3).round(1).to_dict(), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
