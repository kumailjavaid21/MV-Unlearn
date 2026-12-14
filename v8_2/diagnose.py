"""Summarize recorded E3c timings and locate frozen E3a state evidence."""
import csv
import statistics as stats

from protection import OUTPUT, ROOT


STREAM = ROOT / 'results/v8/E3/E3c_stream.csv'
E3A = ROOT / 'results/v8/E3/E3a_equivalence.csv'
DATASETS = ('Reuters', 'NUS-WIDE-OBJ')
METHODS = ('PUBLIC', 'RANDOM')
VERSIONS = ('v7', 'v8')
WINDOWS = ((1, 500), (1501, 2000))


def read(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def write(name, rows):
    with (OUTPUT / name).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def hash_availability():
    audited = read(E3A)
    rows = []
    for dataset in DATASETS:
        for method in METHODS:
            for version in VERSIONS:
                for position in (50, 100, 200, 1000, 2000):
                    components = [r for r in audited if r['dataset'] == dataset and r['method'] == method
                                  and r['seed'] == '0' and r['case'] == f'stream_{position}']
                    hashed = sum(bool(r['hash_cold' if version == 'v7' else 'hash_unlearned']) for r in components)
                    rows.append(dict(dataset=dataset, method=method, implementation=version, seed=0,
                                     position=position, frozen_component_hashes=hashed,
                                     source_file=E3A.relative_to(ROOT).as_posix() if hashed else '',
                                     status='available' if hashed else 'unavailable'))
    return rows


def estimate(row):
    key = 'estimated_incremental' if row['path'] == 'incremental' else 'estimated_rebuild' if row['path'] == 'rebuild' else None
    if key is not None and row[key]:
        return 1000 * float(row[key])
    return None


def random_hits(stream, anchors):
    rows = []
    for row in stream:
        if row['method'] != 'RANDOM' or row['hit'] != 'True':
            continue
        n_retained, position = int(row['n_retained']), int(row['position'])
        n = n_retained + position
        m = anchors[row['dataset']]
        selected_ms = estimate(row)
        actual_ms = float(row['update_ms'])
        rows.append(dict(dataset=row['dataset'], seed=row['seed'], implementation=row['implementation'],
                         position=position, n_retained=n_retained, n_anchors=m, path=row['path'],
                         affected_rows=row.get('affected_rows', ''), sampler_draws=row.get('sampler_draws', ''),
                         sampler_expected_draws=n/(n_retained-m+1),
                         estimated_incremental_ms=1000*float(row['estimated_incremental']),
                         estimated_rebuild_ms=1000*float(row['estimated_rebuild']),
                         estimated_selected_ms=selected_ms, actual_ms=actual_ms,
                         actual_to_estimated=actual_ms/selected_ms if selected_ms else None,
                         compaction_ms=1000*float(row['compaction_seconds'])))
    return rows


def quartiles(stream):
    groups = {}
    for row in stream:
        key = (row['dataset'], row['method'], row['implementation'], row['hit'])
        groups.setdefault(key, []).append(row)
    summaries = []
    for (dataset, method, implementation, hit), group in sorted(groups.items()):
        early, late = ([r for r in group if lo <= int(r['position']) <= hi] for lo, hi in WINDOWS)
        mean_early, mean_late = (stats.mean(float(r['update_ms']) for r in window) for window in (early, late))
        seeds = sorted({r['seed'] for r in group})
        seed_ratios = []
        for seed in seeds:
            seed_windows = [[float(r['update_ms']) for r in window if r['seed'] == seed] for window in (early, late)]
            if all(seed_windows):
                seed_ratios.append(stats.mean(seed_windows[1])/stats.mean(seed_windows[0]))
        summaries.append(dict(dataset=dataset, method=method, implementation=implementation, hit=hit,
                              n_seeds=len(seeds), n_requests=len(group),
                              n_first=len(early), n_last=len(late), first_ms=mean_early, last_ms=mean_late,
                              drift_pct=100*(mean_late/mean_early-1),
                              drift_pct_mean_of_seed_ratios=100*(stats.mean(seed_ratios)-1),
                              n_estimated=sum(estimate(r) is not None for r in group),
                              n_incremental=sum(r['path']=='incremental' for r in group),
                              n_rebuild=sum(r['path']=='rebuild' for r in group),
                              n_mandatory_rebuild=sum(r['path']=='rebuild_reservoir_hit' for r in group),
                              n_compaction=sum(float(r['compaction_seconds'])>0 for r in group),
                              first_mean_retained=stats.mean(int(r['n_retained']) for r in early),
                              last_mean_retained=stats.mean(int(r['n_retained']) for r in late)))
    return summaries


def compaction_windows(stream):
    random = [r for r in stream if r['method']=='RANDOM']
    hit_pairs = {}
    for r in random:
        if r['hit']=='True':
            key = (r['dataset'], r['seed'], int(r['position']))
            hit_pairs.setdefault(key, {})[r['implementation']] = float(r['update_ms'])
    rows = []
    for event in random:
        elapsed = float(event['compaction_seconds'])
        if not elapsed:
            continue
        position = int(event['position'])
        series = sorted((i, pair) for (dataset, seed, i), pair in hit_pairs.items()
                        if (dataset, seed)==(event['dataset'], event['seed']))
        before = [(i, p) for i, p in series if i < position][-10:]
        after = [(i, p) for i, p in series if i > position][:10]
        for label, window in [('before', before), ('after', after)]:
            rows.append(dict(dataset=event['dataset'], seed=event['seed'], compaction_position=position,
                             compaction_ms=elapsed*1000, window=label, n_pairs=len(window),
                             first_position=window[0][0], last_position=window[-1][0],
                             v7_mean_ms=stats.mean(p['v7'] for _,p in window),
                             v8_mean_ms=stats.mean(p['v8'] for _,p in window),
                             mean_paired_v8_minus_v7_ms=stats.mean(p['v8']-p['v7'] for _,p in window)))
    return rows


def report(summaries, hits, hashes, compactions):
    n_affected = sum(bool(row['affected_rows']) for row in hits)
    n_draws = sum(bool(row['sampler_draws']) for row in hits)
    lines = ['# v8.2 stream-drift diagnosis', '', '## Frozen E3c timings', '',
             'Pooled over seeds 0–2. First quartile is stream positions 1–500 and last is 1,501–2,000.', '',
             '| Dataset | Method | Implementation | Hit | First n | Last n | First ms | Last ms | Pooled drift | Mean seed drift |',
             '|---|---|---|---|---:|---:|---:|---:|---:|---:|']
    lines.extend(f'| {r["dataset"]} | {r["method"]} | {r["implementation"]} | {r["hit"]} | {r["n_first"]} | '
                 f'{r["n_last"]} | {r["first_ms"]:.3f} | {r["last_ms"]:.3f} | {r["drift_pct"]:+.2f}% | '
                 f'{r["drift_pct_mean_of_seed_ratios"]:+.2f}% |'
                 for r in summaries)
    lines.extend(['', '## RANDOM hit evidence', '',
                  f'`frozen_random_hits.csv` contains {len(hits)} rows with position, retained count and the selected path.',
                  f'{sum(r["path"]=="incremental" for r in hits)}/{len(hits)} hits took the incremental path.',
                  f'Affected-row counts are recorded for {n_affected}/{len(hits)} hits. The trend test is unevaluated.',
                  f'Sampler draw counts are recorded for {n_draws}/{len(hits)} hits. The expected draws column is analytical.',
                  'The v6 stream logs use a different private replacement scope and cannot supply E3c affected-row counts.', '',
                  '| Dataset | Implementation | Actual median ms | Predicted median ms | Median actual/predicted | '
                  'First expected draws | Last expected draws | Compactions on hits |', '|---|---|---:|---:|---:|---:|---:|---:|'])
    for dataset in DATASETS:
        for version in VERSIONS:
            group = [r for r in hits if r['dataset'] == dataset and r['implementation'] == version]
            early, late = ([r for r in group if low <= r['position'] <= high] for low, high in WINDOWS)
            lines.append(f'| {dataset} | {version} | {stats.median(r["actual_ms"] for r in group):.3f} | '
                         f'{stats.median(r["estimated_selected_ms"] for r in group):.3f} | '
                         f'{stats.median(r["actual_to_estimated"] for r in group):.2f} | '
                         f'{stats.mean(r["sampler_expected_draws"] for r in early):.4f} | '
                         f'{stats.mean(r["sampler_expected_draws"] for r in late):.4f} | '
                         f'{sum(r["compaction_ms"]>0 for r in group)} |')
    lines.extend(['', 'Both samplers draw uniformly from the original n indices. After one anchor deletion, '
                  'the eligible count is n′ − m + 1, since the occupied set includes the deleted anchor. '
                  'The expected draws per replacement are n/(n′ − m + 1).', '',
                  '## Logged compactions', '',
                  'Both compactions occurred on NUS-WIDE-OBJ RANDOM v8 misses. The table pairs the surrounding hits '
                  'with v7 at the same seed and position.', '',
                  '| Seed | Compaction position | Compaction ms | Window | Hit pairs | v7 mean ms | v8 mean ms | v8−v7 ms |',
                  '|---:|---:|---:|---|---:|---:|---:|---:|'])
    lines.extend(f'| {r["seed"]} | {r["compaction_position"]} | {r["compaction_ms"]:.3f} | {r["window"]} | '
                 f'{r["n_pairs"]} | {r["v7_mean_ms"]:.3f} | {r["v8_mean_ms"]:.3f} | '
                 f'{r["mean_paired_v8_minus_v7_ms"]:+.3f} |' for r in compactions)
    lines.extend(['',
                  '## Code paths', '',
                  '- RANDOM hits scan retained rows through `RowCache.gather`. Each unresolved row is looked up in '
                  'each successive overlay until a match or the base array. Work can grow with the number of overlays '
                  'even as n′ falls. v7 leaves the overlays linked. v8 materializes them after depth exceeds 64. '
                  'The compaction windows identify a bookkeeping contribution on NUS-WIDE-OBJ. '
                  'The other contributions and their magnitudes are unresolved.',
                  '- PUBLIC has fixed anchors. Its empty overlays are bypassed on the next fork, so there is no '
                  'accumulating cache chain. The E3c PUBLIC rows record zero compaction events. The remaining PUBLIC '
                  'drift mechanism is unresolved.', '',
                  '## Replay gate', '',
                  'The frozen E3c timings contain no released-state hashes. E3a provides per-component hashes at '
                  'positions 50, 100 and 200 for all requested dataset, method and implementation combinations. '
                  f'`frozen_hash_availability.csv` records {sum(r["frozen_component_hashes"]>0 for r in hashes)} '
                  f'available rows and {sum(r["frozen_component_hashes"]==0 for r in hashes)} missing rows. '
                  'The positions 1,000 and 2,000 are absent. No profiling or implementation change was performed.'])
    preflight = OUTPUT / 'short_replay_hash_checks.csv'
    if preflight.is_file():
        checks = read(preflight)
        passed = sum(int(r['components_passed']) for r in checks)
        total = sum(int(r['components_total']) for r in checks)
        lines.append(f'The unprofiled preflight matched {passed}/{total} frozen component hashes '
                     f'across {len(checks)} checkpoint comparisons. See `short_replay_hash_checks.csv`.')
    lines.append('')
    (OUTPUT / 'diagnosis.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    stream = read(STREAM)
    anchors = {r['dataset']: int(r['m']) for r in read(ROOT/'results/final/T01_datasets.csv') if r['dataset'] in DATASETS}
    summaries = quartiles(stream)
    hits = random_hits(stream, anchors)
    hashes = hash_availability()
    compactions = compaction_windows(stream)
    write('frozen_drift.csv', summaries)
    write('frozen_random_hits.csv', hits)
    write('frozen_hash_availability.csv', hashes)
    write('frozen_compaction_windows.csv', compactions)
    report(summaries, hits, hashes, compactions)


if __name__ == '__main__':
    main()
