from pathlib import Path
import gzip
import pickle

import numpy as np
import pandas as pd
import pytest

from mvunlearn.eval.metrics import quality
from mvunlearn.v6.factory import Spec, build, label
from mvunlearn.v6.warm import warm_graph
from mvunlearn.v6_1.common import OLD, prepare, old_model


@pytest.mark.parametrize('multiple', [5, 20])
@pytest.mark.parametrize('strategy,prep', [('NONPRIVATE', 'PUBLIC'), ('PUBLIC', 'PUBLIC'), ('RANDOM', 'DI'), ('RANDOM', 'PUBLIC')])
def test_v6_seed_exact_utility_reproduction(tmp_path, multiple, strategy, prep):
    ctx = dict(prepare('Handwritten', 0, prep))
    directory = tmp_path / ctx['identifier']
    directory.mkdir()
    ctx['directory'] = str(directory)
    spec = Spec(strategy, prep, multiple)
    warm_graph()
    reference = old_model(ctx, spec)
    repeated = build(ctx, ctx['train'], spec, 'target')
    label(repeated)
    np.testing.assert_array_equal(repeated.labels_, reference.labels_)
    assert quality(repeated.labels_, ctx['truth']) == quality(reference.labels_, ctx['truth'])
