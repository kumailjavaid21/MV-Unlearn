"""Read existing audit evidence and re-hash the protected inputs for v8.1."""
import csv
import json
from pathlib import Path
import re

import pandas as pd

from . import reporting
from .audit import write_json
from .protection import OUTPUT, ROOT, SNAPSHOT, digest, snapshot


def hashes_in(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return {row['path']: row['sha256'] for row in csv.DictReader(stream)}


def verify_protection(stage, prior_final):
    after = stage / 'protected_after.csv'
    snapshot(after)
    prior, current = hashes_in(SNAPSHOT), hashes_in(after)
    changed = sorted(name for name in prior.keys() & current.keys() if current[name] != prior[name])
    protection = dict(before_files=len(prior), after_files=len(current), modified=changed,
                      missing=sorted(prior.keys()-current.keys()), added=sorted(current.keys()-prior.keys()))
    write_json(stage/'protected_check.json', protection)
    with (prior_final/'MANIFEST.csv').open(newline='', encoding='utf-8') as stream:
        original = list(csv.DictReader(stream))
    rows = [r for r in original if r['kind']=='deliverable' or
            r['kind']=='source' and r['path'].startswith('results/v8/')]
    errors = []
    for row in rows:
        name = row['path']
        path = prior_final/Path(name).name if row['kind']=='deliverable' else ROOT/name
        if not path.is_file() or digest(path) != row['sha256']:
            errors.append(name)
    v8 = dict(files=len(rows), modified=errors)
    write_json(stage/'completed_v8_hash_check.json', v8)
    return protection, v8


def summary(recomputations, protection, v8):
    rows = []

    def check(name, passed, total, criterion, filename):
        rows.append(dict(check=name, passed=passed, total=total, criterion=criterion, source_file=filename))

    def raw(filename):
        return reporting.read(filename)

    def bitwise(name, filename, group_keys, expected):
        path = ROOT/'results'/filename
        if not path.is_file():
            check(name, 'not evaluated', expected, 'Value, dtype, shape and SHA-256 equality', f'results/{filename}')
            return
        frame = raw(filename)
        frame['verified'] = (frame.equal.eq(True) & frame.values_equal.eq(True)
             & frame.hash_unlearned.notna() & frame.hash_unlearned.eq(frame.hash_cold)
             & frame.dtype_unlearned.eq(frame.dtype_cold) & frame.shape_unlearned.eq(frame.shape_cold))
        groups = frame.groupby(group_keys, dropna=False).verified.all()
        check(name, int(groups.sum()), expected, f'All components bitwise equal in each group. {len(groups)} groups observed.',
              f'results/{filename}')
        check(f'{name} component comparisons', int(frame.verified.sum()), len(frame),
              'Value, dtype, shape and SHA-256 equality', f'results/{filename}')
        for component, result in frame.groupby('component').verified:
            check(f'{name} | {component}', int(result.sum()), len(result),
                  'Value, dtype, shape and SHA-256 equality', f'results/{filename}')

    case_keys = ['dataset','method','prep','seed','case','checkpoint']
    bitwise('E1 released-state cases','v8/E1/audit_cases.csv',case_keys,420)

    log = 'results/v8/E2/E2a_corrections.log'
    text = (ROOT/log).read_text(encoding='utf-8') if (ROOT/log).is_file() else ''
    aggregate = re.search(r'\b(\d+) passed, (\d+) xfailed\b', text)
    corrections = None if not aggregate else int(aggregate[1]) == 11 and int(aggregate[2]) == 9
    criteria = (
        'Selected initial point recorded', 'Removed point updates normalised mean',
        'Initial metadata remains immutable', 'Only live logical rows remain',
        'First quantisation obeys initial loss bound', 'Leaf changes propagate to DC parent',
        'Final valid index deletes correctly', 'Small leaves and zero mass handled',
        'Removed row uses partition-defining centres')
    for number, criterion in enumerate(criteria,1):
        check(f'E2a correction C{number}', 'not evaluated' if corrections is None else int(corrections), 1,
              f'{criterion}. Strict upstream xfail and corresponding adapter pass in recorded suite.', log)
    check('E2a nine corrections', 'not evaluated' if corrections is None else 9*int(corrections), 9,
          'Recorded suite contains 11 passing tests and nine strict expected upstream failures', log)
    toy_name = 'v8/E2/E2a_toy.csv'
    toy = raw(toy_name)
    check('E2a A2 forward validation', int(toy.passed.eq(True).sum()), 2,
          'Recorded Q and DC toy checks passed under matched initial choices', f'results/{toy_name}')
    for row in toy.itertuples():
        check(f'E2a A2 {row.method}', int(row.passed is True or row.passed == True), 1,
              f'Maximum absolute centre difference {row.max_abs_centre_difference:g}', f'results/{toy_name}')
    sampling_name = 'v8/E2/E2a_sampling_validation.csv'
    sampling = raw(sampling_name)
    for sampler in ('v7','v8_fast'):
        fields = ['draws','p_value','coupling_passed','coupling_total']
        tests = sampling.loc[sampling.adapter.eq(sampler),fields].drop_duplicates()
        if len(tests) != 1:
            check(f'E2a chi-square {sampler}', 'not evaluated', 1, 'One recorded sampler test required', f'results/{sampling_name}')
            check(f'E2a removal invariance {sampler}', 'not evaluated', 500, 'One recorded sampler test required', f'results/{sampling_name}')
            continue
        trial = tests.iloc[0]
        check(f'E2a chi-square {sampler}', int(trial.draws >= 100_000 and trial.p_value > .01), 1,
              f'p > 0.01 with at least 100,000 draws. Recorded p = {trial.p_value:.12g}.', f'results/{sampling_name}')
        check(f'E2a removal invariance {sampler}', int(trial.coupling_passed), 500,
              f'Same two selected IDs after removing a nonwinner. {int(trial.coupling_total)} trials.', f'results/{sampling_name}')

    oracle_name = 'v8/E2/E2b_oracle.csv'
    oracle = raw(oracle_name)
    evaluated = oracle.loc[oracle.cold_s0_equal.notna() | oracle.cold_labels_equal.notna()].copy()
    evaluated['verified'] = evaluated.cold_s0_equal.eq(True) & evaluated.cold_labels_equal.eq(True)
    distinct = evaluated.groupby(['dataset','seed','method','request']).verified.all()
    for dataset in sorted(oracle.dataset.unique()):
        results = distinct.loc[distinct.index.get_level_values('dataset')==dataset]
        checks = evaluated.loc[evaluated.dataset.eq(dataset),'verified']
        check(f'E2b unique requests | {dataset}', int(results.sum()) if len(results) else 'not evaluated', 20,
              f'Both S0 and labels equal across every tested variant. {len(results)} distinct requests and {len(checks)} variant checks.',
              f'results/{oracle_name}')
        check(f'E2b variant checks | {dataset}', int(checks.sum()) if len(checks) else 'not evaluated', 60,
              'Bitwise equality of S0 and labels', f'results/{oracle_name}')
    check('E2b variant checks overall', int(evaluated.verified.sum()), 240,
          'Both S0 and labels are bitwise equal', f'results/{oracle_name}')
    oracle_failures = 'v8/E2/E2b_oracle_failures.csv'
    recorded = raw(oracle_failures)
    check('E2b failure ledger', int(recorded.empty), 1,
          f'Zero failed rows expected. Recorded rows: {len(recorded)}.', f'results/{oracle_failures}')
    bad = evaluated.loc[~evaluated.verified].drop(columns='verified')
    failure_rows = pd.concat([recorded,bad], ignore_index=True).drop_duplicates(subset=[
        'dataset','seed','method','prep','adapter','request_type','request'])
    if not failure_rows.empty:
        failure_rows['reason'] = failure_rows.apply(
            lambda r: ', '.join(name for name, field in [('S0','cold_s0_equal'),('labels','cold_labels_equal')]
                                if pd.isna(r[field]) or r[field] != True), axis=1)

    bitwise('E3a equivalence cells','v8/E3/E3a_equivalence.csv',['dataset','method','prep','seed'],24)
    bitwise('E4 exactness cases','v8/E4/exactness.csv',case_keys,15)
    protected_count = protection['before_files']
    check('Protected SHA-256 hashes', protected_count-len(protection['modified'])-len(protection['missing']),
          protected_count, f'Original hashes and path set preserved. Added {len(protection["added"])}.',
          'results/v8_1/protected_check.json')
    check('Protected path set', int(not protection['missing'] and not protection['added']), 1,
          'No missing or added protected paths', 'results/v8_1/protected_check.json')
    check('Completed v8 input and package hashes', v8['files']-len(v8['modified']), v8['files'],
          'SHA-256 agrees with the v8 final manifest', 'results/v8_1/completed_v8_hash_check.json')
    key_name = 'results/v8/key_diagnostics_final.json'
    keys = json.loads((ROOT/key_name).read_text(encoding='utf-8'))
    count = sum(keys[field] for field in ('n_v7_persisted_keys','n_v7_transient_distribution_keys','n_v8_new_keys'))
    check('Key-tie scan', count-keys['global_duplicate_values'], count,
          f'All scanned keys are distinct. Recorded exact tie pairs: {keys["global_exact_tie_pairs"]}.', key_name)
    check('Raw-input recomputations', int(recomputations.passed.sum()), 130,
          'Five values for each of the original 26 table and figure CSVs agree to four significant figures',
          'results/final/recomputed_values.csv')
    return pd.DataFrame(rows), failure_rows
