"""Complete only the unfinished v8.1 YouTubeFace measurements."""
import os
from pathlib import Path
import sys
import time

from run import THREADS

for variable in THREADS:
    os.environ[variable] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import csv
import json
import shutil
from unittest.mock import patch

import numpy as np
import pandas as pd

from mvunlearn.v3.anchors import public_seed
from mvunlearn.v8 import budget, large_scale as large
from mvunlearn.v8.audit import write_json
from mvunlearn.v8.efficiency import timed
from mvunlearn.v8.memory import run_profiles
from mvunlearn.v8.protection import OUTPUT, ROOT


STAGE = ROOT / 'results/v8_1'
E4 = STAGE / 'E4'
METHODS = ('PUBLIC', 'RANDOM', 'RESERVOIR', 'NONPRIVATE-MATCHED')
KEYS = ('seed', 'method', 'prep', 'n_train', 'request')
LIMIT = 4 * 3600
EXPORT_RESERVE = 180


def request_key(row):
    return int(row['seed']), row['method'], row['prep'], int(row['n_train']), int(row['request'])


def resume_scaling():
    original = OUTPUT / 'E4/scaling.csv'
    remainder = E4 / 'scaling_remainder.csv'
    metadata = json.loads((OUTPUT/'E4/data_validation.json').read_text(encoding='utf-8'))
    n = metadata['n_train']
    sizes = (7500, 15000, 30000, n)
    m = int(pd.read_csv(OUTPUT/'E4/utility_seeds.csv', nrows=1)['n_anchors'].iloc[0])
    with original.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        prior = [request_key(row) for row in reader]
    with remainder.open('a+', newline='', encoding='utf-8') as stream:
        stream.seek(0)
        new = set(request_key(row) for row in csv.DictReader(stream))
        before = set(prior)
        expected = {(s, name, prep, size, i) for s in range(3) for name, prep in large.PROPOSED
                    for size in sizes for i in range(50)}
        if len(prior) != 2644 or len(before) != len(prior) or before & new or not (before | new) <= expected:
            raise AssertionError('Invalid scaling checkpoint keys')
        pending = expected - before - new
        print(f'Scaling checkpoints {len(before)}, previously resumed {len(new)}, pending {len(pending)}', flush=True)
        writer = csv.DictWriter(stream, fields, lineterminator='\n')
        if stream.tell() == 0:
            writer.writeheader()
        if pending:
            features, truth, info = large.validated_data(ROOT/metadata['path'])
            if info['sha256'] != metadata['sha256']:
                raise AssertionError('YouTubeFace input changed')
            contexts = {}
            for seed, name, prep, size in sorted({key[:-1] for key in pending}):
                if (seed, prep) not in contexts:
                    contexts[seed, prep] = large.context_for(features, truth, seed, prep)
                context = contexts[seed, prep]
                order = np.random.default_rng(public_seed(seed, 'v5_scaling_nested')).permutation(n)
                indices = order[:size]
                sub = dict(context, train=[view[indices] for view in context['train']],
                           train_ids=context['train_ids'][indices], truth=context['truth'][indices])
                with patch.object(large.reservoir, 'GraphModel', large.CompactGraph):
                    fit, _ = timed(lambda: large.initial(sub, name, m, 'scaling'))
                selected = np.random.default_rng(public_seed(seed, 'v5_scaling_single', size)).choice(size, 50, replace=False)
                for request, index in enumerate(selected):
                    key = seed, name, prep, size, request
                    if key not in pending:
                        continue
                    trial = large.StreamModel(fit, name, sub)
                    changed, seconds = timed(lambda: trial.delete([int(index)]))
                    writer.writerow(dict(dataset=large.NAME, seed=seed, prep=prep, method=name, n_train=size,
                                         n_anchors=fit.m, request=request, request_type='single', update_seconds=seconds,
                                         hit=changed.hit_, r_fraction=5*fit.m/size))
                    stream.flush()
                    new.add(key)
                print(f'Scaling {seed} {name}+{prep} TRAIN={size}: {len(new)}/356 resumed', flush=True)
    combined = E4/'scaling.csv'
    with combined.open('wb') as out, original.open('rb') as initial, remainder.open('rb') as tail:
        shutil.copyfileobj(initial, out)
        tail.readline()
        shutil.copyfileobj(tail, out)
    frame = pd.read_csv(combined)
    frame.groupby(['dataset','method','prep','n_train','n_anchors'], as_index=False).agg(
        mean_update_seconds=('update_seconds','mean'), hit_fraction=('hit','mean'), r_fraction=('r_fraction','first'),
        n_seeds=('seed','nunique'), n_requests=('request','size')).to_csv(E4/'scaling_summary.csv', index=False)
    keys = sorted({key[:-1] for key in expected-before})
    pd.DataFrame([dict(seed=s, method=name, prep=prep, n_train=size,
                       reused=sum((s,name,prep,size,i) in before for i in range(50)),
                       resumed=sum((s,name,prep,size,i) in new for i in range(50)))
                  for s,name,prep,size in keys]).to_csv(E4/'scaling_resume_coverage.csv', index=False)
    if before | new != expected:
        raise AssertionError('Scaling request grid is incomplete')


def main():
    E4.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    budget.DEADLINE = start + LIMIT - EXPORT_RESERVE
    write_json(E4/'ginart_status.json', dict(status='skipped', reason='Omitted as directed in v8.1.'))
    try:
        resume_scaling()
        complete = run_profiles(budget.deadline(), E4, (large.NAME,), METHODS, range(1), 'large')
        return 0 if complete else 2
    finally:
        write_json(STAGE/'compute_status.json', dict(elapsed_seconds=time.monotonic()-start, limit_seconds=LIMIT))


if __name__ == '__main__':
    sys.exit(main())
