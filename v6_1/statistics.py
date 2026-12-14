"""Exhaustive paired signed-rank inference, including ties and zeros."""
from functools import lru_cache
import numpy as np
from scipy.stats import rankdata

SCALE = 10**12


@lru_cache(maxsize=4096)
def _sign_sums(ranks):
    sums = np.array([0], dtype=np.int64)
    for rank in ranks:
        sums = np.concatenate((sums, sums + rank))
    return np.sort(sums)


def _test_integer(difference):
    difference = np.asarray(difference, dtype=np.int64)
    nonzero = difference[difference != 0]
    if not len(nonzero):
        return dict(statistic=0., pvalue=1., n_nonzero=0)
    # Doubling average ranks makes every possible statistic exactly integral.
    ranks = np.rint(2 * rankdata(np.abs(nonzero), method='average')).astype(np.int64)
    positive = int(ranks[nonzero > 0].sum())
    sums = _sign_sums(tuple(sorted(map(int, ranks))))
    lower = np.searchsorted(sums, positive, side='right') / len(sums)
    upper = (len(sums) - np.searchsorted(sums, positive, side='left')) / len(sums)
    return dict(statistic=min(positive, int(ranks.sum()) - positive) / 2,
                pvalue=float(min(1., 2 * min(lower, upper))), n_nonzero=len(nonzero))


def exact_wilcoxon(difference):
    values = np.asarray(difference, float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Finite nonempty paired differences required')
    if len(values) > 20:
        raise ValueError('Exhaustive inference is intended for the ten-seed pilot')
    return _test_integer(np.rint(values * SCALE).astype(np.int64))


def hodges_lehmann(difference, confidence=.95):
    """Median Walsh average and conservative closed exact-test inversion CI.

    Integer coordinates avoid spurious floating-point rank ties at Walsh
    breakpoints. The interval is the hull of the full acceptance set, including
    any isolated accepted breakpoints. No asymptotic or bootstrap interval is used.
    """
    values = np.asarray(difference, float)
    exact_wilcoxon(values)  # shared input validation
    d = np.rint(values * SCALE).astype(np.int64)
    walsh = np.array([d[i] + d[j] for i in range(len(d)) for j in range(i, len(d))], np.int64)
    point = float(np.median(walsh) / (2 * SCALE))
    breaks = np.unique(walsh)
    alpha = 1 - confidence
    accepted = []
    for position in breaks:
        if _test_integer(2 * d - position)['pvalue'] > alpha:
            accepted.append((float(position), float(position)))
    for left, right in zip(breaks[:-1], breaks[1:]):
        if _test_integer(4 * d - (left + right))['pvalue'] > alpha:
            accepted.append((float(left), float(right)))
    span = max(int(breaks[-1] - breaks[0]), 2)
    if _test_integer(2 * d - (breaks[0] - span))['pvalue'] > alpha:
        accepted.append((-np.inf, float(breaks[0])))
    if _test_integer(2 * d - (breaks[-1] + span))['pvalue'] > alpha:
        accepted.append((float(breaks[-1]), np.inf))
    if not accepted:
        raise AssertionError('Empty signed-rank location confidence set')
    return dict(hl_difference=point,
                hl_ci_low=min(a for a, b in accepted) / (2 * SCALE),
                hl_ci_high=max(b for a, b in accepted) / (2 * SCALE),
                confidence=confidence)


def holm(pvalues):
    values = np.asarray(pvalues, float)
    order = np.argsort(values, kind='stable')
    result = np.empty_like(values)
    result[order] = np.minimum(1., np.maximum.accumulate(values[order] * (len(values) - np.arange(len(values)))))
    return result
