import gzip
import hashlib
import json
import pickle
from functools import lru_cache
from pathlib import Path

from ..v6.protocol import ROOT, MAIN, SPECS, LARGE

OUTPUT = ROOT / 'results/v7'
CACHE = OUTPUT / 'cache'
DATASETS = ['Handwritten', 'OutdoorScene', 'MNIST-10k', 'Reuters']


def elapsed_accounting(manifest,now=None):
    import time
    now=time.time() if now is None else now
    start=manifest['budget_started_epoch'];span=max(0.,now-start)
    excluded=sum(max(0.,min(now,item['resumed_epoch'])-max(start,item['last_checkpoint_epoch'])) for item in manifest.get('interruptions',[]))
    return dict(calendar_span_seconds=span,unobserved_window_seconds=excluded,accounted_execution_seconds_lower_bound=max(0.,span-excluded))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def preservation():
    records = json.loads((OUTPUT / 'preservation.json').read_text())
    for name, value in records.items():
        if not (ROOT/name).is_file() or digest(ROOT/name) != value:
            raise AssertionError('Protected file changed: ' + name)
    return len(records)


@lru_cache(maxsize=2)
def prepare(name, seed, prep='PUBLIC'):
    identifier = f'{name}_{prep}_50_{seed}'
    for version in ('v6', 'v6_1'):
        path = ROOT / 'results' / version / 'jobs' / identifier / 'context.pkl'
        if path.exists():
            with path.open('rb') as f:
                compressed = f.read(2) == b'\x1f\x8b'
            with (gzip.open(path, 'rb') if compressed else path.open('rb')) as f:
                ctx = pickle.load(f)
            directory = CACHE / 'jobs' / identifier
            directory.mkdir(parents=True, exist_ok=True)
            return dict(ctx, directory=str(directory), context_source=str(path.relative_to(ROOT)))
    raise FileNotFoundError(f'Frozen context not found for {identifier}')


def dump_model(path, model):
    # Keys remain in private/*.npy: KeyBank objects serialize only their scope.
    from copy import copy
    cached = copy(model)
    graph = copy(model.graph_)
    graph.views_ = None
    graph.cross_ = [[graph.cross_[i][j] if j >= i else None for j in range(len(graph.cross_))] for i in range(len(graph.cross_))]
    cached.graph_ = graph
    cached.views_ = None
    with gzip.open(path, 'wb', compresslevel=2) as f:
        pickle.dump(cached, f, protocol=5)


def load_model(path, views):
    with gzip.open(path, 'rb') as f:
        model = pickle.load(f)
    model.views_ = views
    model.graph_.views_ = views
    for i in range(len(model.graph_.cross_)):
        for j in range(i+1, len(model.graph_.cross_)):
            model.graph_.cross_[j][i] = model.graph_.cross_[i][j].T
    if hasattr(model,'_metadata'):model._metadata(model.graph_)
    if hasattr(model,'learners_'):
        for learner,view in zip(model.learners_,views):learner.x=view
    return model
