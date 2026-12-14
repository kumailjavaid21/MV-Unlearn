"""Run the v7 corrections with record-indexed Philox exponential races."""
from contextlib import contextmanager
import hashlib

from numba import njit
import numpy as np

from ..v3.private_noise import noise_seed
from ..v3.protocol import OUTPUT as MASTER_OUTPUT
from ..v7 import ginart_adapters as original
from ..v7.common import CACHE
from ..v7.private import KeyBank, rng
from .protection import OUTPUT


@njit(cache=False, fastmath=False)
def _exponential_priorities(ids, key):
    """Philox4x32-10 with a 64-bit key and one counter per record."""
    output = np.empty(len(ids), dtype=np.float64)
    mask = np.uint64(0xFFFFFFFF)
    for index, record in enumerate(ids):
        counter = np.uint64(record)
        x0, x1 = counter & mask, counter >> np.uint64(32)
        x2, x3 = np.uint64(0), np.uint64(0)
        k0, k1 = key & mask, key >> np.uint64(32)
        for _ in range(10):
            first = x0 * np.uint64(0xD2511F53)
            second = x2 * np.uint64(0xCD9E8D57)
            x0, x1, x2, x3 = ((second >> np.uint64(32)) ^ x1 ^ k0, second & mask,
                              (first >> np.uint64(32)) ^ x3 ^ k1, first & mask)
            k0 = (k0 + np.uint64(0x9E3779B9)) & mask
            k1 = (k1 + np.uint64(0xBB67AE85)) & mask
        bits = ((x0 << np.uint64(32)) | x1) >> np.uint64(12)
        # Representable midpoints of the 52-bit uniform grid lie strictly
        # inside (0, 1), so the logarithm is finite and nonzero.
        uniform = (float(bits) + 0.5) * (2.0 ** -52)
        output[index] = -np.log(uniform)
    return output


def priorities(ids, scope, step):
    key = noise_seed(('v8', 'ginart_philox', scope, step), output=MASTER_OUTPUT)
    key = np.uint64(key & 0xFFFFFFFFFFFFFFFF)
    return _exponential_priorities(np.asarray(ids, dtype=np.int64), key)


def kpp(x, ids, k, scope, population):
    """Use the v7 D² race rule and generate only the supplied records' draws."""
    if len(x) < k:
        raise ValueError('Fewer points than required centres')
    chosen = []
    nearest = np.full(len(x), np.inf)
    for step in range(k):
        races = priorities(ids, scope, step)
        if step and np.any(nearest > 0):
            races = np.divide(races, nearest, out=np.full(len(x), np.inf), where=nearest > 0)
        races[chosen] = np.inf
        index = int(np.argmin(races))
        chosen.append(index)
        delta = x - x[index]
        nearest = np.minimum(nearest, np.einsum('ij,ij->i', delta, delta))
    return x[chosen].copy(), np.asarray(chosen, dtype=int)


@contextmanager
def adapter_scope(fast=True):
    """Bind the sampler for one local, single-process fit or update."""
    previous_sampler, previous_bank = original.kpp, original.KeyBank
    original.KeyBank = read_only_bank
    if fast:
        original.kpp = kpp
    try:
        yield
    finally:
        original.kpp = previous_sampler
        original.KeyBank = previous_bank


def read_only_bank(scope, population):
    """Resolve existing partition keys without taking a lock in v7."""
    population = int(population)
    filename = hashlib.sha256(repr((scope, population)).encode()).hexdigest() + '.npy'
    path = CACHE / 'private' / filename
    if not path.is_file():
        path = OUTPUT / 'private' / filename
        path.parent.mkdir(exist_ok=True)
        ignore = path.parent / '.gitignore'
        if not ignore.is_file():
            ignore.write_text('*\n!.gitignore\n', encoding='utf-8')
        if not path.is_file():
            with path.open('xb') as stream:
                np.save(stream, rng('reservoir_keys', scope).random(population))
    bank = object.__new__(KeyBank)
    bank.scope, bank.population, bank.path = scope, population, str(path)
    return bank
