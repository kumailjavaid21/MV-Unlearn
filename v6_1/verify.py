import json
from datetime import datetime, timezone
import numpy as np
import pandas as pd

from .common import OUTPUT, ROOT, OLD, digest


def verify():
    manifest = json.loads((OUTPUT / 'run_manifest.json').read_text())
    assert manifest['status'] == 'Complete'
    utility = pd.read_csv(OUTPUT / 'utility_base_fits.csv', float_precision='round_trip')
    assert len(utility) == 640
    keys = ['dataset', 'seed', 'strategy', 'prep', 'multiple']
    assert not utility.duplicated(keys).any()
    assert utility.groupby(['dataset', 'strategy', 'prep', 'multiple']).seed.nunique().eq(10).all()
    assert utility.source.eq('v6.1 new seed').sum() == 160
    inference = pd.read_csv(OUTPUT / 'utility_10seeds.csv')
    assert len(inference) == 144 and inference.n_pairs.eq(10).all()
    assert inference.holm_p.ge(inference.wilcoxon_p).all()
    assert ((inference.hl_ci_low <= inference.hl_difference) & (inference.hl_difference <= inference.hl_ci_high)).all()
    assert inference.groupby(['multiple', 'strategy', 'prep', 'metric']).dataset.nunique().eq(8).all()
    validation = json.loads((OUTPUT / 'inference_validation.json').read_text())
    assert validation['paired_contrasts_checked'] == 144 and validation['scipy_exhaustive_pvalues_identical']
    capacity = pd.read_csv(OUTPUT / 'random_capacity.csv', float_precision='round_trip')
    multiples = [20, 40, 80] if manifest['include_80c'] else [20, 40]
    assert len(capacity) == 90 * len(multiples)
    assert set(capacity.multiple) == set(multiples)
    assert capacity.n_requests.eq(50).all() and not capacity.duplicated(keys).any()
    assert capacity.groupby(['dataset', 'strategy', 'prep', 'multiple']).seed.nunique().eq(10).all()
    assert capacity.groupby(['dataset', 'seed', 'multiple']).n_anchors.nunique().eq(1).all()
    assert capacity.update_mean_seconds.gt(0).all()
    assert capacity.anchor_hit_fraction.between(0, 1).all()
    twenty = capacity[capacity.multiple.eq(20)].merge(utility, on=keys, suffixes=('_B', '_A'), validate='one_to_one')
    assert len(twenty) == 90
    for metric in ('acc', 'nmi', 'ari'):
        np.testing.assert_allclose(twenty[metric + '_B'], twenty[metric + '_A'], rtol=0, atol=1e-14)
    expected_requests = 0
    for row in capacity.itertuples():
        key = f'MVAG_{row.strategy}_{row.prep}_{row.multiple}c_k5_a1'
        requests = pd.read_csv(OUTPUT / 'jobs' / f'{row.dataset}_{row.prep}_50_{row.seed}' / f'capacity_requests_{key}.csv')
        assert len(requests) == 50 and set(requests.request) == set(range(50))
        assert requests.update_seconds.gt(0).all()
        np.testing.assert_allclose(requests.update_seconds.mean(), row.update_mean_seconds, rtol=1e-12)
        expected_requests += len(requests)
    for name in ['T2_utility_20c', 'T2b_utility_5c', 'utility_inference', 'random_capacity_summary']:
        latex = (OUTPUT / (name + '.tex')).read_text(encoding='utf-8')
        assert all(command in latex for command in (r'\toprule', r'\midrule', r'\bottomrule', r'\end{tabular}'))
    assert r'\dagger' in (OUTPUT / 'T2_utility_20c.tex').read_text(encoding='utf-8')
    assert (OUTPUT / 'random_capacity.png').read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
    assert (OUTPUT / 'random_capacity.pdf').read_bytes().startswith(b'%PDF-')
    assert not list((OUTPUT / 'jobs').glob('*/shadow*'))
    assert not list((OUTPUT / 'jobs').glob('*/scores_*'))
    protected = json.loads((OUTPUT / 'preservation.json').read_text())
    unexpected_old_results = [p.relative_to(ROOT).as_posix() for p in (ROOT / 'results').rglob('*')
                              if p.is_file() and p.relative_to(ROOT).parts[:2] != ('results', 'v6_1')
                              and '__pycache__' not in p.parts and p.relative_to(ROOT).as_posix() not in protected]
    assert not unexpected_old_results, unexpected_old_results
    checkpoints = pd.read_csv(OUTPUT / 'taskC_stream_checkpoints.csv')
    assert len(checkpoints) == 12 and checkpoints.n_audits.eq(3).all()
    assert checkpoints.passed.eq(checkpoints.n_audits).all() and checkpoints.max_abs_diff.eq(0).all()
    old_correlation = pd.read_csv(OLD / 'capacity_law_correlation.csv')
    pd.testing.assert_frame_equal(old_correlation, pd.read_csv(OUTPUT / 'taskC_capacity_law.csv'))
    sources = sorted((ROOT / 'v6_1').glob('*.py')) + sorted((ROOT / 'tests').glob('test_v6_1*.py')) + [ROOT / 'experiments/run_pilot_v6_1.py']
    artifacts = [p for p in OUTPUT.iterdir() if p.is_file() and p.suffix in ('.csv', '.tex', '.pdf', '.png', '.md', '.txt')]
    artifacts += [OUTPUT / 'run_manifest.json', OUTPUT / 'inference_validation.json']
    for name, paths in [('source_sha256.json', sources), ('artifact_sha256.json', artifacts)]:
        (OUTPUT / name).write_text(json.dumps({p.relative_to(ROOT).as_posix(): digest(p) for p in paths}, indent=2), encoding='utf-8')
    result = dict(checked_utc=datetime.now(timezone.utc).isoformat(), passed=True,
                  protected_files=manifest['protected_files'], tests_passed=manifest['tests_passed'],
                  utility_rows=640, added_fits=160, exact_contrasts=144,
                  capacity_cells=len(capacity), timed_requests=expected_requests,
                  include_80c=manifest['include_80c'], taskC_checkpoint_groups=12,
                  budget_elapsed_seconds=manifest['budget_elapsed_seconds'])
    (OUTPUT / 'output_verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
    return result
