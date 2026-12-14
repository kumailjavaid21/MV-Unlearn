"""Read-only inventories of earlier outputs and source files."""
import argparse
import csv
from hashlib import file_digest
import json
import os
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results/v8_2'
SOURCE_DIRS = ('eval', 'experiments', 'matlab', 'models', 'tests', 'third_party',
               'unlearn', 'v2', 'v3', 'v4', 'v5', 'v6', 'v6_1', 'v7', 'v8')


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def protected_paths():
    results = ROOT / 'results'
    paths = [path for path in ROOT.iterdir() if path.is_file()]
    paths.extend(path for path in results.iterdir() if path.is_file())
    bases = [ROOT / name for name in SOURCE_DIRS]
    bases.extend(path for path in results.iterdir() if path.is_dir() and path != OUTPUT)
    for base in bases:
        for directory, _, filenames in os.walk(base, followlinks=True):
            paths.extend(Path(directory) / name for name in filenames)
    return sorted(paths)


def snapshot(filename, deadline=None):
    paths = protected_paths()
    with (OUTPUT / filename).open('x', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('path', 'bytes', 'sha256'))
        for index, path in enumerate(paths, 1):
            if deadline is not None and time.time() >= deadline:
                raise TimeoutError('v8.2 deadline reached during protection verification')
            writer.writerow((path.relative_to(ROOT).as_posix(), path.stat().st_size, digest(path)))
            if index % 2500 == 0:
                print(f'Protected file hashes {index:,}/{len(paths):,}', flush=True)
    print(f'Hashed {len(paths):,} protected files', flush=True)


def inventory(filename):
    with (OUTPUT / filename).open(newline='', encoding='utf-8') as stream:
        return {r['path']: (r['bytes'], r['sha256']) for r in csv.DictReader(stream)}


def finish(deadline=None):
    snapshot('protected_after.csv', deadline)
    before, after = inventory('protected_before.csv'), inventory('protected_after.csv')
    check = dict(before_files=len(before), after_files=len(after),
                 modified=sorted(p for p in before.keys() & after.keys() if before[p] != after[p]),
                 missing=sorted(before.keys() - after.keys()), added=sorted(after.keys() - before.keys()))
    check['passed'] = not any(check[key] for key in ('modified', 'missing', 'added'))
    (OUTPUT / 'protected_check.json').write_text(json.dumps(check, indent=2) + '\n', encoding='utf-8')
    if not check['passed']:
        raise AssertionError('Protected inventory changed; see protected_check.json')


def manifest():
    paths = [path for path in OUTPUT.rglob('*') if path.is_file() and path.name != 'MANIFEST.csv']
    paths.extend((ROOT / 'v8_2').glob('*.py'))
    with (OUTPUT / 'MANIFEST.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('path', 'bytes', 'sha256'))
        for path in sorted(paths):
            writer.writerow((path.relative_to(ROOT).as_posix(), path.stat().st_size, digest(path)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('before', 'after', 'manifest'))
    command = parser.parse_args().stage
    if command == 'before':
        snapshot('protected_before.csv')
    elif command == 'after':
        finish()
    else:
        manifest()
