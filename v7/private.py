"""Only fit/deletion services use this module; scoring never accesses keys."""
from functools import lru_cache
from pathlib import Path
import hashlib
import numpy as np

from ..v3.private_noise import noise_seed
from ..v3.protocol import OUTPUT as MASTER_OUTPUT
from ..v4.cache import cache_lock
from .common import CACHE


def rng(*scope):
    return np.random.default_rng(noise_seed(('v7', *scope), output=MASTER_OUTPUT))


def seed(*scope):
    return int(rng(*scope).integers(0, 2**32-1))


@lru_cache(maxsize=16)
def _read_keys(path):
    return np.load(path, mmap_mode='r')


class KeyBank:
    def __init__(self, scope, population):
        self.scope, self.population = scope, int(population)
        directory = CACHE / 'private'
        directory.mkdir(parents=True, exist_ok=True)
        token = hashlib.sha256(repr((scope, population)).encode()).hexdigest()
        self.path = str(directory / (token + '.npy'))
        with cache_lock(Path(self.path)):
            if not Path(self.path).exists():
                values = rng('reservoir_keys', scope).random(self.population)
                with Path(self.path).open('xb') as f:
                    np.save(f, values)

    def values(self, ids):
        return _read_keys(self.path)[np.asarray(ids, int)]

    def top(self, ids, count):
        ids = np.asarray(ids, int)
        count = min(int(count), len(ids))
        values = self.values(ids)
        if count < len(ids):
            chosen = np.argpartition(values, len(ids)-count)[-count:]
            boundary = values[chosen].min()
            above = np.flatnonzero(values > boundary)
            ties = np.flatnonzero(values == boundary)
            chosen = np.r_[above, ties[np.argsort(ids[ties], kind='stable')[:count-len(above)]]]
        else:
            chosen = np.arange(len(ids))
        return chosen[np.argsort(ids[chosen], kind='stable')]
