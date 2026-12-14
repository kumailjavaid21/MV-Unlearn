"""Check the complete experiment grid and cross-row invariants, without refitting."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from mvunlearn.data.loaders import EXPECTED
from mvunlearn.experiments.reporting import GROUPS

def validate_results(output):
    frame = pd.read_csv(Path(output) / 'pilot_results.csv')
    keys = GROUPS + ['seed']
    assert not frame.duplicated(keys).any(), 'Duplicate experiment rows'
    expected_total = 0
    for dataset, (n, dims, _) in EXPECTED.items():
        if dataset == 'Scene15' and dataset not in set(frame.dataset):
            continue
        assert dataset in set(frame.dataset), f'Missing dataset {dataset}'
        views = len(dims) if dims else 3
        selected = frame[frame.dataset == dataset]
        seeds = sorted(selected.seed.unique())
        assert len(seeds) == 5, f'{dataset}: expected five seeds'
        for seed in seeds:
            for model, per_setting in [('MVFCM', 6), ('MVAG', 4)]:
                part = selected[(selected.seed == seed) & (selected.model == model)]
                assert len(part) == 1 + (6 + views) * per_setting, (dataset, seed, model, len(part))
                baseline = part[part.setting == 'baseline']
                assert len(baseline) == 1 and baseline.iloc[0].method == 'ORIGINAL'
                assert (part.n_train == int(.8 * n)).all()
                for rate in (.01, .05, .1):
                    for selection in ('sample_random', 'sample_adversarial'):
                        block = part[(part.rate == rate) & (part.setting == selection)]
                        check_block(block, model)
                        deleted = max(1, int(round(int(.8 * n) * rate)))
                        assert (block.n_deleted == deleted).all()
                        assert (block.mia_train_pairs == deleted // 2).all()
                        assert (block.mia_test_pairs == deleted - deleted // 2).all()
                        assert block.mia_auc.between(0, 1).all()
                for view in range(views):
                    block = part[(part.setting == 'view') & (part.drop_view == view)]
                    check_block(block, model)
                    assert block.mia_auc.isna().all()
                expected_total += 1 + (6 + views) * per_setting
    assert len(frame) == expected_total, 'Unexpected extra rows'
    assert frame[['acc', 'nmi', 'fidelity_ari']].apply(lambda s: s.between(-1, 1).all()).all()
    assert (frame.seconds > 0).all() and np.isfinite(frame.speedup).all()
    fuzzy = frame[frame.model == 'MVFCM']
    assert np.isfinite(fuzzy.membership_error).all() and np.isfinite(fuzzy.centre_shift).all()
    stats = fuzzy[fuzzy.method == 'STAT-DOWNDATE']
    assert (stats.n_iter <= stats.budget).all()
    print(f'Validated {len(frame)} rows: full dataset/seed/deletion/method grid, timing ratios, attack splits, and iteration budgets.', flush=True)
    return frame

def check_block(block, model):
    expected = {('RETRAIN', 0), ('NO-UNLEARN', 0), ('WARM-START', 0)}
    expected |= {('STAT-DOWNDATE', t) for t in (1, 3, 5)} if model == 'MVFCM' else {('GRAPH-DOWNDATE', 0)}
    assert set(zip(block.method, block.budget)) == expected
    retrain = block[block.method == 'RETRAIN'].iloc[0]
    assert retrain.fidelity_ari == 1 and retrain.speedup == 1
    np.testing.assert_allclose(block.speedup, retrain.seconds / block.seconds, rtol=1e-9)

if __name__ == '__main__':
    validate_results(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / 'results')
