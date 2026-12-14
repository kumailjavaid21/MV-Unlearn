"""Validation gate for the alternate Ginart priority generator."""
from contextlib import redirect_stderr, redirect_stdout

import numpy as np
import pandas as pd
from scipy.stats import chisquare

from ..v7 import ginart_adapters as original
from ..v7.ginart_validation import forward_validation
from .ginart_adapters_fast import adapter_scope, kpp
from .budget import check
from .protection import ROOT


def validate(destination, draws=100_000):
    import pytest

    paths = [ROOT / 'tests' / file for file in ('test_v7_ginart_upstream_bugs.py',
             'test_v7_ginart_adapters.py', 'test_v7_ginart_forward.py')]
    slow_kpp = original.kpp
    with (destination / 'E2a_corrections.log').open('w', encoding='utf-8') as stream:
        with redirect_stdout(stream), redirect_stderr(stream), adapter_scope():
            result = pytest.main(['-q', '-p', 'no:cacheprovider', *map(str, paths)])
    with adapter_scope():
        toy = forward_validation()
    toy.to_csv(destination / 'E2a_toy.csv', index=False)

    x = np.array([0., 1., 3., 6., 10.])[:, None]
    ids = np.array([1, 4, 9, 13, 22])
    distances = (x - x.T) ** 2
    probability = distances / distances.sum(axis=1, keepdims=True) / len(x)
    support = probability > 0
    records = []
    ok = result == pytest.ExitCode.OK and toy.passed.all()
    for label, sampler in [('v7', slow_kpp), ('v8_fast', kpp)]:
        counts = np.zeros_like(distances, dtype=int)
        coupled = 0
        for trial in range(draws):
            if trial % 1000 == 0:
                check()
            scope = ('v8_ginart_sampler_validation', trial)
            _, selected = sampler(x, ids, 2, scope, 25)
            counts[tuple(selected)] += 1
            if trial < 500:
                keep = np.ones(len(ids), dtype=bool)
                keep[next(index for index in range(len(ids)) if index not in selected)] = False
                _, after = sampler(x[keep], ids[keep], 2, scope, 25)
                coupled += int(np.array_equal(ids[selected], ids[keep][after]))
        test = chisquare(counts[support], draws * probability[support])
        ok = ok and test.pvalue > .01 and coupled == 500
        for i, j in zip(*np.where(support)):
            records.append(dict(adapter=label, first_id=ids[i], second_id=ids[j], count=counts[i, j],
                                expected_probability=probability[i, j], expected_count=draws * probability[i, j],
                                draws=draws, chi_square=test.statistic, p_value=test.pvalue,
                                coupling_passed=coupled, coupling_total=500))
    pd.DataFrame(records).to_csv(destination / 'E2a_sampling_validation.csv', index=False)
    return bool(ok)
