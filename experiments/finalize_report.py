"""Refresh derived reports from completed measurements without timing new fits."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import json
from mvunlearn.data.fetch_data import ROOT
from mvunlearn.experiments.validate_results import validate_results
from mvunlearn.experiments.reporting import summaries, plots, write_report

def main():
    output = ROOT / 'results'
    frame = validate_results(output)
    manifest = json.loads((output / 'run_manifest.json').read_text(encoding='utf-8'))
    manifest.setdefault('stage_a_wall_seconds', manifest['wall_seconds'])
    helper_log = output / 'matlab_helper_checks.log'
    if helper_log.exists() and 'MATLAB metric and graph compatibility checks passed.' in helper_log.read_text(encoding='utf-8', errors='replace'):
        manifest['matlab_helper_checks'] = 'Passed: metric equivalence to scikit-learn on four partitions and graph connected components.'
    stage_b = output / 'STAGE_B.md'
    if stage_b.exists():
        text = stage_b.read_text(encoding='utf-8').replace('Stage B total wall clock including clone:', 'Stage B final invocation wall clock (clone already present):')
        if manifest.get('matlab_helper_checks') and 'Helper verification:' not in text:
            text += '\nHelper verification: `matlab -batch "run(\'matlab/test_helpers.m\')"` passed. Our MATLAB ACC/NMI/ARI match scikit-learn on four test partitions, including rectangular assignments and degenerate partitions. The graph compatibility call also passed. See matlab_helper_checks.log.\n'
        stage_b.write_text(text, encoding='utf-8')
    compact = summaries(frame, output)
    plots(frame, output)
    write_report(frame, output, manifest, compact)
    print(compact.to_string(index=False, float_format=lambda x: f'{x:.4f}'))

if __name__ == '__main__':
    main()
