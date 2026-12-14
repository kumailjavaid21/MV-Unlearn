"""Hash protected files, including the contents of the v7 cache junction."""
import csv
import json
import os
from pathlib import Path
from datetime import datetime, timezone

from ..v7.common import ROOT, digest


OUTPUT = ROOT / 'results/v8'
SNAPSHOT = OUTPUT / 'protected_before.csv'


def protected_paths():
    paths = set()
    for version in ('v6', 'v6_1', 'v7'):
        for base in (ROOT / version, ROOT / 'results' / version):
            for directory, _, files in os.walk(base, followlinks=True):
                paths.update(Path(directory) / filename for filename in files)
    for directory, _, files in os.walk(ROOT / 'third_party/deletion-efficient-kmeans'):
        paths.update(Path(directory) / filename for filename in files)
    for directory in ('experiments', 'tests', 'tests/__pycache__', 'experiments/__pycache__'):
        paths.update(path for path in (ROOT / directory).glob('*') if path.is_file() and any(
            version in path.name for version in ('v6', 'v7')
        ))
    return sorted(paths)


def snapshot(destination):
    paths = protected_paths()
    total_bytes = 0
    with destination.open('x', newline='', encoding='utf-8') as stream:
        out = csv.writer(stream)
        out.writerow(['path', 'bytes', 'sha256'])
        for index, path in enumerate(paths, 1):
            size = path.stat().st_size
            total_bytes += size
            out.writerow([path.relative_to(ROOT).as_posix(), size, digest(path)])
            if index % 2500 == 0:
                print(f'Protected file hashes {index:,}/{len(paths):,}', flush=True)
    print(f'Hashed {len(paths):,} protected files ({total_bytes:,} bytes)', flush=True)
    if destination == SNAPSHOT:
        marker = OUTPUT / 'protected_snapshot.json'
        marker.write_text(json.dumps(dict(files=len(paths), bytes=total_bytes,
            completed_utc=datetime.now(timezone.utc).isoformat()), indent=2), encoding='utf-8')


def verify():
    after = OUTPUT / 'protected_after.csv'
    if after.is_file():
        timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        after.rename(after.with_name(f'protected_after_{timestamp}.csv'))
    snapshot(after)
    with SNAPSHOT.open(newline='', encoding='utf-8') as stream:
        before = {row['path']: row['sha256'] for row in csv.DictReader(stream)}
    with after.open(newline='', encoding='utf-8') as stream:
        current = {row['path']: row['sha256'] for row in csv.DictReader(stream)}
    changes = {
        'modified': sorted(name for name in current.keys() & before.keys() if current[name] != before[name]),
        'added': sorted(current.keys() - before.keys()),
        'missing': sorted(before.keys() - current.keys()),
    }
    payload = {'before_files': len(before), 'after_files': len(current), **changes}
    (OUTPUT / 'protected_check.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
    finish_manifest(payload)
    if any(changes.values()):
        raise AssertionError('Protected files changed. See protected_check.json.')
    return len(before)


def finish_manifest(preservation):
    final = ROOT / 'results/final'
    manifest = final / 'MANIFEST.csv'
    if not manifest.is_file():
        return

    readme = final / 'README.md'
    existing = readme.read_text(encoding='utf-8').split('\n## Closing verification\n', 1)[0]
    unchanged = preservation['before_files'] - len(preservation['missing']) - len(preservation['modified'])
    lines = ['## Closing verification', '',
             f'{unchanged:,} of {preservation["before_files"]:,} protected files matched the opening snapshot.',
             f'The closing check found {len(preservation["modified"])} modified, {len(preservation["missing"])} missing and {len(preservation["added"])} added files.',
             'The complete before and after inventories and check details are in `../v8/`.']
    accounting = OUTPUT / 'compute_accounting.json'
    if accounting.is_file():
        records = json.loads(accounting.read_text(encoding='utf-8'))
        report = next((item for item in reversed(records) if item['phase'] == 'F'), None)
        if report is not None:
            lines += [f'F took {report["elapsed_seconds"]:.3f} seconds. Outcome {report["outcome"]}.']
        lines += [f'Total accounted experiment and packaging time was {sum(item["elapsed_seconds"] for item in records):.1f} seconds.']
    readme.write_text(existing.rstrip() + '\n\n' + '\n'.join(lines) + '\n', encoding='utf-8')

    with manifest.open(newline='', encoding='utf-8') as stream:
        entries = list(csv.DictReader(stream))
    entries = [item for item in entries if item['path'] not in
               ('results/v8/protected_check.json', 'results/v8/protected_after.csv', 'results/v8/compute_accounting.json')]
    for item in entries:
        if item['path'] == 'results/final/README.md':
            item['sha256'] = digest(readme)
    for path in (OUTPUT/'protected_check.json', OUTPUT/'protected_after.csv', accounting):
        if path.is_file():
            entries.append(dict(kind='source', path=path.relative_to(ROOT).as_posix(), sha256=digest(path)))
    with manifest.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['kind','path','sha256'])
        writer.writeheader()
        writer.writerows(entries)
    (OUTPUT/'final_manifest_sha256.json').write_text(json.dumps(
        dict(path=manifest.relative_to(ROOT).as_posix(), sha256=digest(manifest)), indent=2), encoding='utf-8')
