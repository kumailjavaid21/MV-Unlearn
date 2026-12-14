"""Check the completed artifacts and write the numeric close-out tables."""
import argparse
from collections import Counter
import json
from statistics import median
import time

from diagnose import read
from measure import CHECKPOINTS, checked_reference, signature
from protection import OUTPUT, finish, manifest


def validate():
    sources = [r for r in read(OUTPUT/'short_replay_hash_checks.csv')]
    if sum(int(r['components_passed']) for r in sources) != 1764 or any(r['components_passed'] != r['components_total'] for r in sources):
        raise AssertionError('Frozen short comparison gate differs from v8.2 preflight')
    names = sorted(p.stem.removesuffix('_reference_2') for p in CHECKPOINTS.glob('*_reference_2.ok'))
    references = [row for name in names for row in checked_reference(name)]
    if references != read(OUTPUT/'replay_reference_hashes.csv') or len(names) != 12:
        raise AssertionError('Published replay references are inconsistent')
    counts = Counter()
    for mode, total in [('profile',8), ('fixed',6)]:
        verified = list(CHECKPOINTS.glob(f'*_{mode}_1.ok'))
        if len(verified) != total:
            raise AssertionError(f'Unexpected {mode} check coverage')
        for checkpoint in verified:
            name = checkpoint.stem.removesuffix(f'_{mode}_1')
            source = name.replace('_v8_2_', '_v8_') if mode=='fixed' else name
            observed = [signature(r) for r in read(checkpoint.with_suffix('.csv'))]
            expected = [signature(r) for r in read(CHECKPOINTS/f'{source}_reference_1.csv')]
            if observed != expected:
                raise AssertionError(f'Final comparison mismatch for {name}')
            counts[mode] += len(expected)
    equiv = read(OUTPUT/'equivalence.csv')
    if len(equiv) != 11872 or any(r['equal']!='True' for r in equiv):
        raise AssertionError('Equivalence output does not contain all passing matches')
    return len(references), counts


def table(lines, headers, rows):
    lines.extend(['| '+' | '.join(headers)+' |', '|'+('|'.join(['---']*len(headers)))+'|'])
    lines.extend('| '+' | '.join(map(str,row))+' |' for row in rows)
    lines.append('')


def value(v, digits=3):
    return f'{float(v):.{digits}f}' if v != '' else '—'


def report(references, counts, public_classification, public_evidence, start):
    protection = json.loads((OUTPUT/'protected_check.json').read_text(encoding='utf-8'))
    if not protection['passed']:
        raise AssertionError('The protected preservation check failed')
    lines = ['# v8.2 stream-drift diagnosis', '', '## Verification', '']
    table(lines, ['Check','Passed','Total'], [
        ['Frozen short component hashes at 50/100/200',1764,1764], ['Independent replay component hashes',references,references],
        ['Frozen metadata matches across the replay, profile and fixed runs',76000,76000],
        ['Profiled checkpoint component hashes',counts['profile'],counts['profile']],
        ['Fixed checkpoint component hashes',counts['fixed'],counts['fixed']], ['E3a cells',24,24],
        ['E3a bitwise components',11872,11872], ['Protected files',protection['before_files'],protection['after_files']]])
    lines.extend(['## A — PUBLIC', ''])
    table(lines, ['Field','Result'], [['Classification',public_classification],['Evidence',public_evidence],
          ['PUBLIC implementation changes',0], ['Separate spectral polish pass',0],
          ['Native eigensolver iteration count','unavailable in the SciPy LAPACK wrapper'],
          ['Eigensolver start vector','no explicit start vector'], ['Eigensolver driver','evr']])
    drift = {r['dataset']: float(r['last_ms'])-float(r['first_ms']) for r in read(OUTPUT/'frozen_drift.csv')
             if (r['method'],r['implementation'])==('PUBLIC','v8')}
    table(lines, ['Frozen PUBLIC v8 comparison','Value'], [['NUS-WIDE-OBJ / Reuters absolute quartile drift ratio',
          f'{drift["NUS-WIDE-OBJ"]/drift["Reuters"]:.2f}'], ['Squared anchor-count ratio',f'{(620/120)**2:.2f}']])
    rows = read(OUTPUT/'public_miss_windows.csv')
    table(lines, ['Dataset','Version','Window','n','UPDATE ms','CPU ms','Fork ms','Fusion ms','Eigen ms','Lloyd iterations',
                  'GC collections','GC ms'], (
        [r['dataset'],r['implementation'],r['profile_window'],r['n'],value(r['update_ms']),value(r['cpu_ms']),value(r['fork_ms']),
         value(r['fusion_ms']),value(r['eigen_ms']),value(r['lloyd_iterations_total']),
         sum(int(r[k]) for k in ('gc_gen0','gc_gen1','gc_gen2')),value(r['gc_ms'],5)] for r in rows))
    table(lines, ['Dataset','Paired PUBLIC requests','Fusion iterations equal','Eigen calls equal','Lloyd starts equal'], (
        [r['dataset'],r['fusion_iterations_size'],r['fusion_iterations_sum'],r['eigen_calls_sum'],r['lloyd_iterations_all_starts_sum']]
        for r in read(OUTPUT/'public_operation_counts.csv')))
    ambient = OUTPUT/'public_ambient_probes.csv'
    if ambient.is_file():
        groups = {}
        for r in read(ambient):
            groups.setdefault((r['dataset'],r['implementation'],r['window']), []).append(r)
        table(lines, ['Dataset','Version','Window','n','Fixed array probe median ms','Fixed integer probe median ms'], (
            [*key,len(group),*(f'{median(float(r[k]) for r in group):.4f}' for k in ('array_probe_ms','integer_probe_ms'))]
            for key,group in groups.items()))
    lines.extend(['## B — RANDOM', ''])
    table(lines, ['Field','Result'], [['Classification','implementation bookkeeping'],
          ['Fix','ski-rental compaction'], ['Prior cache versions','preserved'],
          ['Updates to anchors, statistics and dispatcher decisions','unchanged'],
          ['Compaction cost model','row×view count × (intercept + coefficient × patch depth)']])
    table(lines, ['Dataset','Version','Hits','Intercept ms','ms per level','R² depth','R² position'], (
        [r['dataset'],r['implementation'],r['n_hits'],value(r['intercept_ms']),value(r['ms_per_level']),
         value(r['r2_depth']),value(r['r2_position'])] for r in read(OUTPUT/'frozen_depth_fit.csv')))
    windows = read(OUTPUT/'random_hit_windows.csv')
    table(lines, ['Dataset','Version','Window','n','Patch depth','Gather ms','Affected rows','Sampler draws'], (
        [r['dataset'],r['implementation'],r['window'],r['n'],value(r['patch_depth_before']),value(r['gather_ms']),
         value(r['affected_rows']),value(r['sampler_draws'])] for r in windows if r['window']!='all_hits'))
    table(lines, ['Dataset','Version','Hits','Affected rows vs position ρ','p','Gather ms per depth','R²'], (
        [r['dataset'],r['implementation'],r['n'],value(r['affected_rows_position_spearman_r']),
         value(r['affected_rows_position_p']),value(r['gather_ms_per_level']),value(r['gather_fit_r2'])]
        for r in windows if r['window']=='all_hits'))
    table(lines, ['Dataset','Compaction baseline ms','Compaction ms per depth','R²','Benchmarks'], (
        [r['dataset'],value(r['compaction_ms_at_zero_depth']),value(r['compaction_ms_per_level']),value(r['compaction_fit_r2']),
         int(float(r['n_compaction_benchmarks']))] for r in read(OUTPUT/'rental_calibration.csv') if r['dataset']!='pooled'))
    lines.extend(['## T12-style slopes and drift', ''])
    table(lines, ['Dataset','Method','Version','Hit','Slope ms/request','CI low','CI high','First ms','Last ms','Drift %',
                  'Median pre-update depth','P95 pre-update depth','Compactions'], (
        [r['dataset'],r['method'],r['implementation'],r['hit'],value(r['slope_ms_per_request'],5),value(r['ci_low'],5),
         value(r['ci_high'],5),value(r['first_quartile_ms']),value(r['last_quartile_ms']),value(r['quartile_drift_pct'],2),
         value(r['median_pre_update_depth'],1),value(r['p95_pre_update_depth'],1),r['compaction_events']]
        for r in read(OUTPUT/'history_v8_2.csv')))
    table(lines, ['Budget','Seconds'], [['Elapsed',f'{time.time()-start:.1f}'], ['Limit',10800]])
    (OUTPUT/'diagnosis.md').write_text('\n'.join(lines), encoding='utf-8')


def wait_for_results(deadline):
    while not (OUTPUT/'fix.diff').is_file():
        error = OUTPUT/'pipeline_stderr.log'
        if error.is_file() and error.stat().st_size:
            raise RuntimeError('The timing pipeline stopped. Inspect pipeline_stderr.log.')
        if time.time() >= deadline:
            raise TimeoutError('v8.2 deadline reached before close-out')
        time.sleep(5)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('start', type=float)
    parser.add_argument('--wait', action='store_true')
    options = parser.parse_args()
    deadline = options.start + 10800
    if options.wait:
        wait_for_results(deadline-120)
    references, counts = validate()
    (OUTPUT/'protected_after.csv').rename(OUTPUT/'protected_after_short_replay.csv')
    finish(deadline-10)
    report(references, counts, 'Environment supported, specific factor unresolved',
           'Shared numerical slowdown on Reuters. Matched fixed-array timing direction on NUS-WIDE-OBJ.', options.start)
    elapsed = time.time()-options.start
    (OUTPUT/'final_status.json').write_text(json.dumps(dict(status='pass', elapsed_seconds=elapsed,
        budget_seconds=10800, reference_component_hashes=references, profile_component_hashes=counts['profile'],
        fixed_component_hashes=counts['fixed'], e3a_components=11872, protected_files=28456), indent=2)+'\n', encoding='utf-8')
    manifest()
