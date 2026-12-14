import gzip
import json
import pickle
from functools import lru_cache
from pathlib import Path

from ..v6 import protocol as previous

ROOT = previous.ROOT
OUTPUT = ROOT / 'results/v6_1'
OLD = ROOT / 'results/v6'


def digest(path):
    return previous.digest(path)


def preservation():
    records = json.loads((OUTPUT / 'preservation.json').read_text())
    for name, expected in records.items():
        path = ROOT / name
        if not path.is_file() or digest(path) != expected:
            raise AssertionError('Protected file changed: ' + name)
    return len(records)


@lru_cache(maxsize=2)
def prepare(name, seed, prep='PUBLIC'):
    identifier = f'{name}_{prep}_50_{seed}'
    directory = OUTPUT / 'jobs' / identifier
    directory.mkdir(parents=True, exist_ok=True)
    old = OLD / 'jobs' / identifier / 'context.pkl'
    if old.exists():
        with old.open('rb') as f:
            compressed = f.read(2) == b'\x1f\x8b'
        with (gzip.open(old, 'rb') if compressed else old.open('rb')) as f:
            ctx = pickle.load(f)
        ctx = dict(ctx, directory=str(directory), context_source='unchanged v6 context')
    else:
        # Only the output destination changes. The v6 preprocessing function,
        # identifier, seed derivations and fitting hyperparameters are untouched.
        saved = previous.OUTPUT
        try:
            previous.OUTPUT = OUTPUT
            ctx = previous.prepare(name, seed, prep)
        finally:
            previous.OUTPUT = saved
        ctx['context_source'] = 'v6 prepare, new seed'
    assert ctx['identifier'] == identifier
    return ctx


def old_model(ctx, spec):
    from ..v6.experiment import target
    directory = OLD / 'jobs' / ctx['identifier']
    path = directory / f'target_{spec.key()}.pkl'
    if not path.exists():
        raise FileNotFoundError(path)
    # target's existing-cache branch only reads this file. Never call its fit
    # branch with a v6 directory.
    return target(dict(ctx, directory=str(directory)), spec)


def model_for_capacity(ctx, spec):
    from ..v6.factory import build, label
    from ..v6.experiment import target
    old = OLD / 'jobs' / ctx['identifier'] / f'target_{spec.key()}.pkl'
    cached = Path(ctx['directory']) / f'target_{spec.key()}.pkl'
    if old.exists():
        return old_model(ctx, spec), 'v6 target (read only)'
    if cached.exists():
        return target(ctx, spec), 'v6.1 Task A target'
    model = build(ctx, ctx['train'], spec, 'target')
    label(model)
    return model, 'v6 build, scope=target'
