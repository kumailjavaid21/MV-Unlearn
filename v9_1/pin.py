"""Run every scikit-learn KMeans.fit on one OpenMP thread, patched at run time (frozen files untouched).

`pinned()` wraps KMeans.fit in threadpool_limits(1, user_api='openmp'). `Coverage` wraps the inner
Lloyd/Elkan solvers that KMeans.fit dispatches to and records the OpenMP thread count seen by each call,
so a test can show that no k-means solve ran outside the pin."""
from contextlib import contextmanager

from sklearn.cluster import KMeans
from sklearn.cluster import _kmeans
from threadpoolctl import threadpool_info, threadpool_limits

_ORIGINAL_FIT = KMeans.fit
STATE = {'fit_calls': 0}


def _pinned_fit(self, *args, **kwargs):
    STATE['fit_calls'] += 1
    with threadpool_limits(1, user_api='openmp'):
        return _ORIGINAL_FIT(self, *args, **kwargs)


@contextmanager
def pinned():
    KMeans.fit = _pinned_fit
    try:
        yield STATE
    finally:
        KMeans.fit = _ORIGINAL_FIT


def openmp_threads():
    values = [p['num_threads'] for p in threadpool_info() if p['user_api'] == 'openmp']
    return max(values) if values else None


class Coverage:
    """Counts inner k-means solves and the OpenMP threads active during each."""
    NAMES = ('_kmeans_single_lloyd', '_kmeans_single_elkan')

    def __init__(self):
        self.calls, self.threads = 0, []
        self._saved = {}

    def __enter__(self):
        for name in self.NAMES:
            original = getattr(_kmeans, name)
            self._saved[name] = original

            def wrapper(*args, _original=original, **kwargs):
                self.calls += 1
                self.threads.append(openmp_threads())
                return _original(*args, **kwargs)
            setattr(_kmeans, name, wrapper)
        return self

    def __exit__(self, *exc):
        for name, original in self._saved.items():
            setattr(_kmeans, name, original)

    @property
    def unpinned(self):
        return sum(1 for t in self.threads if t != 1)
