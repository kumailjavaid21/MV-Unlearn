"""Export zero-based PUBLIC, TRAIN, and NEVER split indices after verification."""

import argparse
import csv
import gzip
import importlib.util
from pathlib import Path
import pickle
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True


def split_function():
    package = importlib.util.spec_from_file_location(
        'mvunlearn', ROOT / '__init__.py', submodule_search_locations=[str(ROOT)]
    )
    module = importlib.util.module_from_spec(package)
    sys.modules[package.name] = module
    package.loader.exec_module(module)
    from mvunlearn.v4.protocol import split
    return split


def stored_train(path):
    with path.open('rb') as stream:
        compressed = stream.read(2) == b'\x1f\x8b'
    with (gzip.open(path, 'rb') if compressed else path.open('rb')) as stream:
        return pickle.load(stream)['train_ids']


def reference_path(source, name):
    for version in ('v6', 'v6_1'):
        for prep in ('PUBLIC', 'DI'):
            candidate = source / 'results' / version / 'jobs' / f'{name}_{prep}_50_0' / 'context.pkl'
            if candidate.is_file():
                return candidate
    return None


def main():
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen-source', type=Path, required=True, help='Trusted frozen workspace containing the original context pickles')
    parser.add_argument('--youtube-context', type=Path, help='Original YouTubeFace seed-0 context with complete ordered TRAIN IDs')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    split = split_function()
    with (ROOT / 'results/final/T01_datasets.csv').open(newline='', encoding='utf-8') as stream:
        datasets = list(csv.DictReader(stream))
    if len(datasets) != 9:
        raise SystemExit('Expected nine datasets')

    missing = []
    for row in datasets:
        name, n = row['dataset'], int(row['n'])
        path = args.youtube_context if name == 'YouTubeFace_sel_fea' else reference_path(args.frozen_source, name)
        if path is None or not path.is_file():
            missing.append(name)
            continue
        # The default split uses the input length and a seeded permutation.
        public, train, never, _ = split(np.empty(n, dtype=np.uint8), 0)
        if not np.array_equal(train, stored_train(path)):
            raise SystemExit(f'{name}: ordered TRAIN indices differ from the frozen reference')
        print(f'{name}: verified {len(train)} ordered seed-0 TRAIN indices')

    if missing:
        raise SystemExit(f'Missing complete frozen TRAIN IDs for {", ".join(missing)}. No split bundle was exported.')
    if args.verify_only:
        return

    dest = ROOT / 'splits'
    dest.mkdir(exist_ok=False)
    for row in datasets:
        name, n = row['dataset'], int(row['n'])
        population = np.empty(n, dtype=np.uint8)
        for seed in range(5 if name == 'YouTubeFace_sel_fea' else 10):
            public, train, never, _ = split(population, seed)
            with (dest / f'{name}_{seed}.csv').open('x', newline='', encoding='utf-8') as stream:
                writer = csv.writer(stream)
                writer.writerow(['index', 'part'])
                for part, records in [('PUBLIC', public), ('TRAIN', train), ('NEVER', never)]:
                    writer.writerows((int(index), part) for index in records)


if __name__ == '__main__':
    main()
