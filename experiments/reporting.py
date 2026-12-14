from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MEASURES = ['acc', 'nmi', 'ari', 'fidelity_ari', 'membership_error', 'centre_shift',
            'seconds', 'speedup', 'mia_auc', 'n_iter', 'effective_clusters', 'max_membership']
GROUPS = ['dataset', 'model', 'setting', 'rate', 'drop_view', 'method', 'budget']

def summaries(frame, output):
    group = frame.groupby(GROUPS, dropna=False)
    result = group[MEASURES].agg(['mean', 'std'])
    result.columns = ['_'.join(c) for c in result.columns]
    result['seeds'] = group.size()
    result.reset_index().to_csv(output / 'summary.csv', index=False)
    compact = frame[frame.setting != 'baseline'].groupby(['model', 'method', 'budget'], dropna=False)[
        ['acc', 'fidelity_ari', 'speedup', 'mia_auc']].mean().reset_index()
    compact.to_csv(output / 'summary_table.csv', index=False)
    return compact

def plots(frame, output):
    for rate in sorted(frame.loc[frame.setting.str.startswith('sample'), 'rate'].unique()):
        subset = frame[(frame.rate == rate) & frame.setting.str.startswith('sample')].copy()
        fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
        for column, model in enumerate(['MVFCM', 'MVAG']):
            selected = subset[subset.model == model].copy()
            selected['label'] = selected.method + selected.budget.map(lambda b: f' T={int(b)}' if b else '')
            grouped = selected.groupby(['label', 'setting'])
            colors = dict(zip(sorted(selected.label.unique()), plt.cm.tab10.colors))
            for (method, setting), group in grouped:
                marker = 'o' if setting == 'sample_random' else '^'
                axes[0, column].scatter(group.speedup.median(), group.fidelity_ari.mean(), marker=marker,
                                        color=colors[method], label=f'{method}, {setting[7:]}', s=45)
            axes[0, column].set(xscale='log', xlabel='Median speed-up (log scale)', ylabel='Mean ARI to retraining', title=model)
            axes[0, column].axhline(1, color='grey', linewidth=.5)
            axes[0, column].legend(fontsize=6)
            means = selected.groupby(['label', 'setting']).mia_auc.agg(['mean', 'std']).unstack('setting')
            labels = list(means.index)
            x = np.arange(len(labels))
            for j, setting in enumerate(['sample_random', 'sample_adversarial']):
                axes[1, column].bar(x + (j - .5) * .36, means['mean'][setting], .36,
                                    yerr=means['std'][setting].fillna(0), capsize=2, label=setting[7:])
            axes[1, column].set(xticks=x, xticklabels=labels, ylabel='Attack AUC (mean ± SD)', ylim=(0, 1), xlabel='Method')
            axes[1, column].tick_params(axis='x', labelrotation=30, labelsize=7)
            axes[1, column].axhline(.5, color='grey', linestyle='--')
            axes[1, column].legend(fontsize=8)
        fig.suptitle(f'Deletion {rate:.0%}; pooled across datasets and {subset.seed.nunique()} seed(s) (triangle = adversarial)')
        fig.savefig(output / f'deletion_{int(round(rate * 100)):02d}pct.png', dpi=160)
        plt.close(fig)

def write_report(frame, output, manifest, compact):
    lines = ['# Multi-view unlearning pilot', '',
             f"Status: {manifest['status']}", '',
             f"Command: `{manifest['command']}`", '',
             f"Python: `{manifest['python']}`; versions: `{manifest['versions']}`.", '',
             f"CPU only; BLAS/OpenMP threads: {manifest['threads']}. Seeds: {manifest['seeds']}.", '',
             f"Started (UTC): {manifest['started_utc']}; Stage A wall clock: {manifest.get('stage_a_wall_seconds', manifest['wall_seconds']):.3f} seconds. Stage B invocation timing is reported separately below.", '',
             f"Rows completed: {len(frame)}; datasets: {manifest['datasets']}.", '',
             f"Validation: {manifest.get('validation', 'pytest passed before the experiment; final artifact audit pending')}.", '',
             '## Findings', '', *findings(frame), '',
             '## Protocol', '',
             '- One seeded 80/20 split per dataset/seed. Preprocessing is fitted only on the 80% training partition, then frozen for every method. This pilot unlearns the clusterer, not preprocessing. Remaining quality uses ground truth only for evaluation and the supplied cluster count.',
             '- Random and smallest top-two membership-gap deletions at 1%, 5%, 10% of training rows (rounded to nearest integer). Each view is also removed in turn. Full sample counts are used; no subsampling.',
             '- RETRAIN uses a fresh fit with the original seed. Fuzzy WARM-START uses old retained memberships and weights for up to 300 iterations; STAT-DOWNDATE uses exact subtracted sufficient statistics for at most 1, 3, or 5 iterations. All use m=p=2, tolerance 1e-6.',
             '- Anchor selection uses seeded KMeans (n_init=1, max_iter=300), m=min(200,floor(n/5)), and five adaptive neighbours. The spectral KMeans uses n_init=10. Anchor WARM-START refits anchors from old centres; when m shrinks, the first m old centres initialise them. GRAPH-DOWNDATE fixes the original anchors, as requested, even when retraining would choose fewer anchors.',
             '- Anchor consensus averages per-view graphs in their seeded anchor index order, per the specified construction. S0 is the raw B.T diag(B1)^-1 B. A sample contribution is stored factorised as b_i and its row sum; the spectral degree is recomputed after exact subtraction. The normalised adjacency uses the largest c eigenvectors (equivalent to the smallest normalised-Laplacian eigenvectors).',
             '- NO-UNLEARN preserves the original solution and drops sample outputs. On view deletion its original labels and memberships persist; centre fidelity compares only surviving views. Other methods see only surviving views.',
             '- Method time uses perf_counter and includes model copies, row selection, and the requested update; excludes loading, preprocessing, deletion selection, quality metrics, attack training, and plotting. Original fit times are baseline rows. Speed-up uses the corresponding setting/seed RETRAIN time.',
             '- Fuzzy cluster alignment uses Hungarian matching on hard-label contingency. Centre shift averages Euclidean centre movement over clusters and surviving views. Summary standard deviations are sample SD over seeds. The compact table and plots pool datasets/settings; use summary.csv for individual conditions.',
             '', '## Membership inference limits', '',
             '- Attack features are maximum membership and nearest-centre distance. For MVAG, memberships are cluster votes over anchors, distance is the square root of the average per-view nearest-anchor squared distance, and the third feature is the requested sum of normalised anchor affinities (constant one, hence uninformative).',
             '- Logistic regression uses no class labels. Deleted points and a seeded equal-size subset of never-seen points form disjoint train/test pairs; half the pairs train the attack. All methods share pair selection and split seeds. CSV records pair counts. View deletion and baseline have no deleted records: their MIA is undefined (blank).',
             '- At 1% deletion, BBCSport has only four deleted records and two test pairs. Individual AUC values are very noisy. Adversarial selection can distinguish the selected deleted population from random never-seen controls even after retraining; RETRAIN AUC is the empirical reference, not a guaranteed 0.5.',
             '- Speed/fidelity and attack scores are empirical results, not an unlearning/privacy guarantee. Fuzzy collapse is visible in effective_clusters and max_membership; high fidelity to a collapsed model does not imply good clustering.',
             '', '## Dataset provenance', '',
             'Source: https://github.com/ChuanbinZhang/Multi-view-datasets',
             'Pinned commit: `03ead31e6538322e4e0701c3c28a01595c1a015d` (partial clone; only four requested blobs checked out).', '',
             '| File | SHA-256 |', '|---|---|']
    lines.extend(f'| {name} | `{digest}` |' for name, digest in manifest['checksums'].items())
    lines.extend(['', '## Mean results pooled across deletion conditions', '', '```text', compact.to_string(index=False, float_format=lambda v: f'{v:.4f}'), '```', '',
                  '## Original fitting times (seconds)', '',
                  '```text', frame[frame.setting == 'baseline'].groupby(['dataset', 'model']).seconds.agg(['mean', 'std']).to_string(), '```', '',
                  '## Skipped / optional work', '', *[f'- {item}' for item in manifest['skipped']], '',
                  'Stage B details, if run, are in STAGE_B.md; that file is also included below when available.'])
    stage_b = output / 'STAGE_B.md'
    if stage_b.exists():
        lines.extend(['', stage_b.read_text(encoding='utf-8')])
    (output / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

def findings(frame):
    lines = []
    samples = frame[frame.setting.str.startswith('sample')]
    for model, method, budget in [('MVFCM', 'STAT-DOWNDATE', 3), ('MVAG', 'GRAPH-DOWNDATE', 0)]:
        ours = samples[(samples.model == model) & (samples.method == method) & (samples.budget == budget)]
        if ours.empty:
            continue
        random = ours[ours.setting == 'sample_random']
        reference = samples[(samples.model == model) & (samples.method == 'RETRAIN') & (samples.setting == 'sample_random')]
        lines.append(f'- {model} {method}' + (f' T={budget}' if budget else '') +
                     f': median sample-deletion speed-up {ours.speedup.median():.2f}x; mean ARI to fresh retraining {ours.fidelity_ari.mean():.4f}. '
                     f'Mean random-deletion MIA AUC {random.mia_auc.mean():.4f}, compared with RETRAIN {reference.mia_auc.mean():.4f}.')
    baseline = frame[(frame.setting == 'baseline') & (frame.model == 'MVFCM')]
    classes = {'Handwritten': 10, 'BBCSport': 5, 'Caltech101-7': 7, 'OutdoorScene': 8, 'Scene15': 15}
    collapsed = sorted({r.dataset for r in baseline.itertuples() if r.max_membership < 1 / classes[r.dataset] + 1e-5})
    if collapsed:
        lines.append('- Near-uniform fuzzy memberships occurred for: ' + ', '.join(collapsed) +
                     '. Their hard labels are sensitive to numerical differences; inspect membership error alongside ARI.')
    lines.append('- These measurements do not establish near-equivalence to fresh retraining for every condition. Dataset-level mean/SD and every seed are retained in the CSVs.')
    return lines
