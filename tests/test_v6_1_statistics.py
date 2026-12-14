import numpy as np
import pytest
from scipy import stats

from mvunlearn.v6_1.statistics import exact_wilcoxon, hodges_lehmann, holm


@pytest.mark.parametrize('difference', [
    np.array([-7., -3., 1., 2., 5., 9., 12., 18., 25., 37.]),
    np.array([0., 0., 1., 1., -1., 2., -2., 3., 4., 5.]),
    np.arange(1., 11.),
])
def test_exact_signed_rank_matches_scipy_exhaustive(difference):
    expected = stats.wilcoxon(difference, zero_method='wilcox', alternative='two-sided',
                             method=stats.PermutationMethod(n_resamples=np.inf))
    actual = exact_wilcoxon(difference)
    assert actual['statistic'] == expected.statistic
    assert actual['pvalue'] == expected.pvalue


@pytest.mark.parametrize('d', [
    np.array([-7., -3., 1., 2., 5., 9., 12., 18., 25., 37.]),
    np.array([0., 0., 1., 1., -1., 2., -2., 3., 4., 5.]),
])
def test_hl_and_confidence_limits_against_scipy_toy(d):
    walsh = np.sort([.5 * (d[i] + d[j]) for i in range(len(d)) for j in range(i, len(d))])
    actual = hodges_lehmann(d)
    assert actual['hl_difference'] == stats.scoreatpercentile(walsh, 50)
    if len(np.unique(d)) == len(d):
        assert actual['hl_ci_low'] == walsh[8]
        assert actual['hl_ci_high'] == walsh[-9]
    # Independently invert SciPy's exhaustive paired test at each adjacent
    # interval and breakpoint, including ties and zero differences at endpoints.
    points = np.unique(walsh)
    accepted = []
    def pvalue(shift):
        return stats.wilcoxon(d - shift, zero_method='wilcox', alternative='two-sided',
                              method=stats.PermutationMethod(n_resamples=np.inf)).pvalue
    for point in points:
        if pvalue(point) > .05:
            accepted.append((point, point))
    for left, right in zip(points[:-1], points[1:]):
        if pvalue((left + right) / 2) > .05:
            accepted.append((left, right))
    assert actual['hl_ci_low'] == min(left for left, right in accepted)
    assert actual['hl_ci_high'] == max(right for left, right in accepted)


def test_zero_and_five_seed_resolution_and_holm():
    assert exact_wilcoxon(np.zeros(10))['pvalue'] == 1.
    assert exact_wilcoxon(np.arange(1., 6.))['pvalue'] == .0625
    interval = hodges_lehmann(np.arange(1., 6.))
    assert interval['hl_ci_low'] == -np.inf and interval['hl_ci_high'] == np.inf
    assert hodges_lehmann(np.zeros(10))['hl_ci_low'] == 0.
    np.testing.assert_allclose(holm([.01, .04, .03]), [.03, .06, .06])
