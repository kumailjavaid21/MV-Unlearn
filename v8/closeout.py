"""Regenerate and verify the v8.1 data package after the E4 close-out."""
import csv
import json
import os
from pathlib import Path
import shutil
import sys
import time
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

from run import THREADS

for variable in THREADS:
    os.environ[variable] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

if __name__ == '__main__' and '--wait' in sys.argv:
    compute_status = Path(__file__).resolve().parents[1]/'results/v8_1/compute_status.json'
    started = time.monotonic()
    while not compute_status.is_file():
        if time.monotonic()-started >= 4*3600:
            raise TimeoutError('The E4 close-out has no terminal status')
        time.sleep(5)

import numpy as np
import pandas as pd

from mvunlearn.v8 import closeout_checks, closeout_dispatch as costs, reporting
from mvunlearn.v8.audit import write_json
from mvunlearn.v8.protection import OUTPUT, ROOT, digest


STAGE = ROOT/'results/v8_1'
FINAL = ROOT/'results/final'
STAGING = STAGE/'final_staging'
ARCHIVE = STAGE/'final_v8_original'
NEW_E4 = 'v8_1/E4/'
ZIP = ROOT/'results/MV_Unlearn_final_package_v8_1.zip'
RESOLUTION = ('The v8 brief named 32 cells without a source. The packager selected the v6 dispatcher table. '
              'The expected values describe the v7 Theorem-5 reservoir model.')
IMAGE_SUFFIXES = {'.png','.pdf','.svg','.jpg','.jpeg','.webp','.gif'}


def write_frame(name, frame):
    frame.to_csv(STAGING/name, index=False)


def frames_from_inputs():
    frames = reporting.outputs(NEW_E4+'scaling.csv', NEW_E4+'large_memory.csv')
    theorem = costs.theorem5()
    dispatcher = costs.dispatcher(frames['T09_cost_model.csv'])
    fields = ['measured_seconds','predicted_seconds','relative_error','measured_incremental','measured_rebuild',
              'predicted_incremental','predicted_rebuild']
    frozen = pd.read_csv(FINAL/'T09_cost_model.csv', float_precision='round_trip')
    if not np.array_equal(frozen[fields].to_numpy(), dispatcher[fields].to_numpy(), equal_nan=True):
        raise AssertionError('The v6 dispatcher numbers differ from the archived v8 table')
    frames['F08_cost_model.csv'] = theorem
    frames['T09_cost_model.csv'] = theorem.copy()
    return frames, dispatcher


def cost_checks(frames, dispatcher_summary):
    known = reporting.known_value_checks(frames)
    known.loc[known.metric.str.startswith('cost_'),'model'] = 'theorem5_reservoir'
    known['status'] = np.where(known.passed, 'pass', 'packaging/known-value failure')
    overall = dispatcher_summary.loc[dispatcher_summary.scope.eq('overall')].iloc[0]
    metrics = {'dispatcher_decision_accuracy': overall.decision_accuracy,
               'dispatcher_mean_regret': overall.mean_regret, 'dispatcher_median_regret': overall.median_regret,
               'dispatcher_p95_regret': overall.p95_regret, 'dispatcher_max_regret': overall.max_regret,
               'dispatcher_total_time_lost_ms': overall.total_time_lost_ms,
               'dispatcher_prediction_error_median_pct': overall.median_prediction_error_pct,
               'dispatcher_prediction_error_max_pct': overall.max_prediction_error_pct}
    descriptive = pd.DataFrame([dict(metric=metric, observed=value, model='v6_dispatcher', status='descriptive')
                                for metric,value in metrics.items()])
    return pd.concat([known, descriptive], ignore_index=True)


def preserve_trace(known, prior):
    shutil.copyfile(OUTPUT/'F_run.log', STAGING/'F_first_attempt_traceback.txt')
    original = pd.read_csv(prior/'known_value_checks.csv', float_precision='round_trip')
    history = original.loc[~original.passed].assign(model='v6_dispatcher', resolution=RESOLUTION)
    write_frame('known_value_checks_history.csv', history)
    inputs = history[['metric','observed','expected','decimals','passed']].to_dict('records')
    previous = pd.read_csv(prior/'recomputed_values.csv')
    write_json(STAGING/'F_first_attempt_diagnosis.json', dict(
        classification='packaging/known-value failure', assertion="raise AssertionError('An expected-value check failed. The measured values and check records were retained.')",
        return_condition='bool(not len(mismatches) and all(row["passed"] for row in checks))',
        mismatches=inputs, recomputations_passed=int(previous.passed.sum()), recomputations_total=len(previous),
        incomplete_E4_used_by_assertion=False, cause=RESOLUTION,
        corrected_theorem5_checks=known.loc[known.model.eq('theorem5_reservoir'),
                                           ['metric','observed','expected','decimals','passed']].to_dict('records')))


def closeout_coverage():
    coverage = reporting.package_coverage()
    scaling = reporting.read(NEW_E4+'scaling.csv')
    memory = json.loads((STAGE/'E4/large_status.json').read_text(encoding='utf-8'))
    for package, artifact, count, total in (
            ('E4 scaling','scaling.csv',len(scaling),3000),
            ('E4 memory','large_memory_runs.csv',memory['rows'],16)):
        coverage.loc[coverage.package.eq(package),['artifact','observed','expected','complete']] = [
            f'results/{NEW_E4}{artifact}',count,total,count==total]
    return coverage


def recompute(frames):
    independent, _ = frames_from_inputs()
    generator = np.random.default_rng(808)
    with patch.object(reporting, 'FINAL', STAGING):
        checks = [row for filename, frame in independent.items() if filename in frames
                  for row in reporting.sample_check(filename, frame, generator)]
    return pd.DataFrame(checks)


def write_ledger(frames):
    columns = ['key','value','unit','source_file','source_table_or_column','row_selector','run']
    with (STAGING/'paper_numbers.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for filename, frame in frames.items():
            writer.writerows(reporting.number_rows(filename, frame))


def write_report(verification, known, coverage, compute, verifier_seconds, deviations):
    evaluations = pd.to_numeric(verification.passed, errors='coerce')
    totals = pd.to_numeric(verification.total)
    measured = evaluations.notna()
    failures = verification.loc[measured & evaluations.ne(totals)]
    observed = coverage.set_index('package').observed
    lines = ['# v8.1 close-out', '', '| Change | Count |','|---|---:|',
             '| Theorem-5 reservoir cells | 32 |', '| v6 dispatcher cells preserved | 32 |',
             '| New dispatcher CSVs | 5 |', '| Historical failed rows preserved | 2 |',
             '| E4 completed requests reused | 2,644 |', f'| E4 scaling requests resumed | {observed["E4 scaling"]-2644} |',
             f'| E4 scaling request records packaged | {observed["E4 scaling"]} |',
             f'| E4 memory profiles | {observed["E4 memory"]} |', '', '| Check | Passed | Total |',
             '|---|---:|---:|']
    concise_checks = verification.loc[~verification.check.str.contains(r' \| ')]
    lines.extend(f'| {r.check} | {r.passed} | {r.total} |' for r in concise_checks.itertuples())
    lines.extend(['', '| Final status | Count |','|---|---:|',
                  f'| Evaluated checks | {measured.sum()} |',
                  f'| Failed evaluated checks | {len(failures)} |',
                  f'| Unevaluated checks | {(~measured).sum()} |',
                  f'| Failed expected-value checks | {known.passed.eq(False).sum()} |',
                  f'| Incomplete required coverage rows | {(~coverage.complete).sum()} |',
                  f'| Documented deviations | {len(deviations)} |', '| Optional Ginart requests omitted | 60 |',
                  '', '| Extra compute | Seconds |', '|---|---:|',
                  f'| E4 resumed compute | {compute:.3f} |', f'| Final verifier through report generation | {verifier_seconds:.3f} |',
                  f'| Accounted total | {compute+verifier_seconds:.3f} |', '| Approved budget | 14,400 |', ''])
    (STAGING/'CLOSEOUT.md').write_text('\n'.join(lines), encoding='utf-8')


def archive_inputs(frames, verification):
    originals = pd.read_csv(FINAL/'MANIFEST.csv')
    sources = {row.path: (ROOT/row.path, row.sha256) for row in originals.itertuples() if row.kind=='source'}
    for frame in [*frames.values(),verification]:
        for name in frame.source_file.dropna().unique():
            path = ROOT / name
            if path.is_file() and not name.startswith('results/final/'):
                sources.setdefault(name,(path,None))
    for path in (STAGE/'compute_status.json', STAGE/'protected_check.json', STAGE/'completed_v8_hash_check.json',
                 STAGE/'E4/large_status.json',STAGE/'E4/ginart_status.json',STAGE/'E4/scaling_remainder.csv',
                 OUTPUT/'F_run.log',OUTPUT/'E2/E2a_validation.json',OUTPUT/'E1/audit_component_summary.csv'):
        sources[path.relative_to(ROOT).as_posix()] = (path,None)
    for name in ('MANIFEST.csv','known_value_checks.csv','T09_cost_model.csv','recomputed_values.csv'):
        sources[(ARCHIVE/name).relative_to(ROOT).as_posix()] = (FINAL/name,None)
    paths = [dict(kind='deliverable',path=f'results/final/{p.name}',sha256=digest(p))
             for p in sorted(STAGING.iterdir()) if p.is_file() and p.name!='MANIFEST.csv']
    paths.extend(dict(kind='source',path=name,sha256=known or digest(path))
                 for name,(path,known) in sorted(sources.items()) if path.is_file())
    for path in sorted((ROOT/'v8').glob('*.py')):
        paths.append(dict(kind='code',path=path.relative_to(ROOT).as_posix(),sha256=digest(path)))
    pd.DataFrame(paths).to_csv(STAGING/'MANIFEST.csv', index=False)


def zip_results():
    inputs = sorted(FINAL.rglob('*'))
    inputs.extend(OUTPUT/path for path in ('README.md','environment.json','key_diagnostics_final.json','protected_check.json',
        'E1/audit_component_summary.csv','E2/E2a_validation.json','E2/E2b_oracle_failures.csv'))
    for base in (OUTPUT, STAGE):
        inputs.extend(path for path in base.rglob('*.json') if 'status' in path.stem
                      and not {'private','checkpoints','memory_checkpoints','final_v8_original'}.intersection(path.relative_to(base).parts))
    inputs.extend([STAGE/'protected_check.json',STAGE/'completed_v8_hash_check.json'])
    with ZipFile(ZIP, 'x', compression=ZIP_DEFLATED, compresslevel=1) as result:
        for path in sorted(set(inputs)):
            if path.is_file():
                if path.suffix.lower() in IMAGE_SUFFIXES | {'.mat','.npy','.npz','.pkl','.pickle'}:
                    raise AssertionError(f'Excluded file in package: {path.name}')
                result.write(path, path.relative_to(ROOT).as_posix())
    with ZipFile(ZIP) as result:
        bad = result.testzip()
        if bad:
            raise AssertionError(f'ZIP integrity check failed: {bad}')


def main():
    start = time.monotonic()
    STAGING.mkdir(exist_ok=False)
    compute = json.loads((STAGE/'compute_status.json').read_text(encoding='utf-8'))['elapsed_seconds']
    frames, dispatcher = frames_from_inputs()
    dispatch_summary = costs.summarize_dispatcher(dispatcher)
    extras = {'F08b_dispatcher.csv':dispatcher, 'T09b_dispatcher.csv':dispatcher.copy(),
              'dispatcher_summary.csv':dispatch_summary, 'dispatcher_E3b_paired.csv':costs.latency_pairs(),
              'dispatcher_E3c_stream.csv':costs.stream_decisions()}
    for filename, frame in {**frames,**extras}.items():
        write_frame(filename, frame)
    shutil.copyfile(FINAL/'F02_spearman.json', STAGING/'F02_spearman.json')
    shutil.copyfile(STAGE/'E4/scaling.csv', STAGING/'E4_scaling_requests.csv')
    shutil.copyfile(STAGE/'E4/large_memory_runs.csv', STAGING/'E4_memory_profiles.csv')
    shutil.copyfile(STAGE/'E4/scaling_resume_coverage.csv', STAGING/'E4_scaling_resume_coverage.csv')
    known = cost_checks(frames, dispatch_summary)
    write_frame('known_value_checks.csv', known)
    preserve_trace(known, FINAL)
    checks = recompute(frames)
    write_frame('recomputed_values.csv', checks)
    coverage = closeout_coverage()
    write_frame('package_coverage.csv', coverage)
    protection, v8 = closeout_checks.verify_protection(STAGE, FINAL)
    verification, failures = closeout_checks.summary(checks, protection, v8)
    write_frame('verification_summary.csv', verification)
    if not failures.empty:
        write_frame('E2b_oracle_failure_details.csv', failures)
    values = pd.to_numeric(verification.passed, errors='coerce')
    evaluated_failures = verification.loc[values.notna() & values.ne(verification.total), 'check'].tolist()
    if evaluated_failures:
        raise AssertionError(f'Scientific check failed: {evaluated_failures}')
    if values.isna().any():
        raise AssertionError('Required checks lack recorded evaluations')
    if not coverage.complete.all() and compute < 4*3600-360:
        raise AssertionError('An incomplete required measurement grid has no recorded budget justification')
    deviations = ['Omitted 60 optional large-scale Ginart comparisons as directed in v8.1.']
    deviations.extend(f'Coverage {r.package} {r.observed}/{r.expected} after the v8.1 compute cutoff.'
                      for r in coverage.loc[~coverage.complete].itertuples())
    deviations.extend(f'Expected-value difference {r.metric}. Observed {r.observed:g}. Expected {r.expected:g}.'
                      for r in known.loc[known.passed.eq(False)].itertuples())
    write_ledger({**frames,**extras})
    notes = ['# MV-Unlearn final data package v8.1','',
             'The Theorem-5 reservoir model uses 32 cells from the v7 timing summary. The 5% deletion latency supplies the refit term. PUBLIC single-deletion latency supplies the row term.',
             'The original v6 dispatcher prediction errors are preserved in F08b and T09b. Dispatcher regret uses the two observed path latencies. Equal path times select incremental for the comparison.',
             'E3b reports a mean paired difference and the difference between p99s on identical request pairs. It also reports p99 of the individual paired differences. Mandatory reservoir rebuilds are counted separately.',
             'E3c compares recorded path estimates with the executed path on requests that logged both estimates. It reports the executed time for those requests.',
             'The original failure was classified as a packaging/known-value failure. Its inputs and unchanged traceback are included.',
             '', '## Deviations','', *[f'- {item}' for item in deviations],
             '', '## Evidence','',
             'Verification counts, actual coverage, numeric recomputations and source hashes are in the accompanying CSVs.',
             'E4_scaling_requests.csv and E4_memory_profiles.csv contain the individual measurement rows.',
             'Timings are in seconds or milliseconds as identified by their field names. Memory measures are in bytes.',
             'The original v8 source and column documentation is preserved in the archived final README.']
    (STAGING/'README.md').write_text('\n'.join(notes)+'\n', encoding='utf-8')
    elapsed = time.monotonic()-start
    write_report(verification, known, coverage, compute, elapsed, deviations)
    result = dict(status='pass_with_documented_deviation', scientific_failures=0,
                  passed_recomputations=int(checks.passed.sum()), recomputations=len(checks),
                  protected_files=protection['before_files'], deviations=deviations,
                  extra_e4_seconds=compute, verifier_seconds=elapsed, accounted_seconds=compute+elapsed)
    write_json(STAGING/'F_verifier_status.json', result)
    (STAGING/'F_final_verifier.log').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    archive_inputs({**frames,**extras}, verification)
    FINAL.rename(ARCHIVE)
    STAGING.rename(FINAL)
    zip_results()
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
