"""Check the completed paper run and record hashes of its deliverables."""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .protocol import OUTPUT, ROOT, MAIN, LSC_DATA, seeds, preservation, digest


TABLES = (
    'T1_datasets', 'T2_utility_20c', 'T2b_utility_5c', 'T3_efficiency',
    'T4_privacy', 'T4_adversarial', 'T5_lsc_generality',
    'T5_lsc_validation_all_alpha', 'T5_lsc_validation_all_seeds',
    'T5_lsc_unlearning', 'T5_lsc_label_tuned_oracle', 'T6_sota_context', 'T7_calibration', 'decisions',
)
FIGURES = (
    'F1_audit_teaser', 'F2_capacity_law', 'F3_scaling',
    'F4_streams', 'F5_sensitivity', 'F6_locality',
)


def verify():
    manifest = json.loads((OUTPUT / 'run_manifest.json').read_text())
    assert manifest['status'] == 'Complete', 'Run has not completed'
    frames = {}
    for name, count in (
        ('pilot_results', 22050), ('base_health', 585), ('exactness', 990),
        ('scaling_v6', 35775), ('stream_privacy', 6),
        ('lsc_validation_all_seeds', 245), ('lsc_validation_summary', 35),
    ):
        frames[name] = pd.read_csv(OUTPUT / (name + '.csv'), low_memory=False)
        assert len(frames[name]) == count, (name, len(frames[name]), count)
    assert frames['exactness'].passed.all()
    distribution = pd.read_csv(OUTPUT / 'distributional_test.csv')
    assert len(distribution) == 2 and distribution.passed.all()
    assert distribution.p_value.gt(.01).all()
    for name in ('privacy', 'stream_privacy'):
        frame = pd.read_csv(OUTPUT / (name + '.csv'))
        for column in frame:
            if column.endswith('_ci_low'):
                upper = column[:-7] + '_ci_high'
                assert upper in frame, (name, upper)
                values = frame[[column, upper]].to_numpy(float)
                assert np.isfinite(values).all(), (name, column)
                assert (values[:, 0] <= values[:, 1]).all(), (name, column)
                assert (values >= -1 - 1e-12).all() and (values <= 1 + 1e-12).all()
    length = 200 if manifest.get('reduce_stream') else 500
    stream = pd.read_csv(OUTPUT / 'stream_v6.csv')
    assert len(stream) == 6 * (2 * length + length // manifest['matched_stream_stride'])
    for _, group in stream.groupby(['dataset', 'seed', 'method']):
        stride = manifest['matched_stream_stride'] if group.method.iloc[0] == 'MATCHED-RETRAIN' else 1
        assert np.array_equal(np.sort(group.request.to_numpy()), np.arange(stride, length + 1, stride))
    stream_audits = pd.concat([pd.read_csv(p) for p in (OUTPUT / 'jobs').glob('*/stream_exact.csv')])
    assert len(stream_audits) == 6 * 3 * (length // 100) and stream_audits.passed.all()
    sensitivity = pd.read_csv(OUTPUT / 'sensitivity.csv')
    sensitivity_names = ['Handwritten', 'MNIST-10k'] if manifest.get('reduce_sensitivity') else ['Handwritten', 'OutdoorScene', 'MNIST-10k', 'NUS-WIDE-OBJ']
    assert set(sensitivity.dataset) == set(sensitivity_names)
    assert len(sensitivity) == 14 * sum(len(seeds(name)) for name in sensitivity_names)
    timed = sensitivity[sensitivity.k.eq(5) & sensitivity.dim.eq(50)]
    assert timed.n_single_requests.eq(50).all()
    status = pd.read_csv(OUTPUT / 'context_status.csv')
    assert len(status) == 2 * sum(len(seeds(name)) for name in MAIN)
    assert not status.duplicated(['dataset', 'seed', 'kind']).any()
    assert status[status.kind.eq('lmvsc')].status.eq('complete').all()
    assert status.status.isin(['complete', 'timeout', 'budget_skip']).all()
    grid = pd.read_csv(OUTPUT / 'sota_grid.csv')
    for row in status[status.status.eq('complete')].itertuples():
        group = grid[grid.dataset.eq(row.dataset) & grid.seed.eq(row.seed) & grid.method.eq(row.kind.upper())]
        assert len(group) == (7 if row.kind == 'lmvsc' else 12), (row.dataset, row.seed, row.kind)
    validation = frames['lsc_validation_all_seeds']
    assert not validation.duplicated(['dataset', 'seed', 'alpha']).any()
    for name in LSC_DATA:
        group = validation[validation.dataset.eq(name)]
        assert len(group) == 7 * len(seeds(name))
        assert set(group.seed) == set(seeds(name))
    paper = OUTPUT / 'paper'
    for name in TABLES:
        assert not pd.read_csv(paper / (name + '.csv')).empty, name
        latex = (paper / (name + '.tex')).read_text(encoding='utf-8')
        assert all(command in latex for command in (r'\toprule', r'\midrule', r'\bottomrule', r'\end{tabular}')), name
    for name in FIGURES:
        assert (paper / (name + '.png')).read_bytes().startswith(b'\x89PNG\r\n\x1a\n'), name
        assert (paper / (name + '.pdf')).read_bytes().startswith(b'%PDF-'), name
    assert len(pd.read_csv(paper / 'T5_lsc_unlearning.csv')) == 90
    for name in ('T2_utility_20c', 'T2b_utility_5c', 'T3_efficiency', 'T5_lsc_generality', 'T5_lsc_unlearning', 'T6_sota_context'):
        assert r'\textbf{' in (paper / (name + '.tex')).read_text(encoding='utf-8'), name
    decision = pd.read_csv(OUTPUT / 'decision.csv')
    assert list(decision.criterion) == ['F1', 'F2', 'F3', 'F4', 'F5', 'F6']
    protected = preservation()
    source_paths = sorted(p for p in (ROOT / 'v6').rglob('*') if p.is_file() and p.suffix in ('.py', '.m'))
    source_paths += sorted((ROOT / 'tests').glob('test_v6*.py'))
    source_paths += [ROOT / 'experiments/run_pilot_v6.py']
    artifact_paths = sorted(p for p in paper.iterdir() if p.is_file())
    artifact_paths += sorted(OUTPUT.glob('*.csv'))
    artifact_paths += [OUTPUT / 'README.md', OUTPUT / 'run_manifest.json', OUTPUT / 'lmvsc_provenance.json', OUTPUT / 'hardware.json']
    for name, paths in [('source_sha256.json', source_paths), ('artifact_sha256.json', artifact_paths)]:
        (OUTPUT / name).write_text(json.dumps({p.relative_to(ROOT).as_posix(): digest(p) for p in paths}, indent=2), encoding='utf-8')
    report = dict(checked_utc=datetime.now(timezone.utc).isoformat(), passed=True,
                  protected_files=protected, tests_passed=manifest['tests_passed'],
                  row_counts={name: len(frame) for name, frame in frames.items()},
                  stream_rows=len(stream), stream_audits=len(stream_audits),
                  sensitivity_rows=len(sensitivity), context_statuses=status.status.value_counts().to_dict(),
                  context_grid_rows=len(grid), tables=len(TABLES), figures=len(FIGURES),
                  decisions=decision[['criterion', 'passed']].to_dict('records'))
    (OUTPUT / 'output_verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    return report
