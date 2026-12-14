"""Optional MATLAB reference, gated on a complete, validated Stage A."""
import os
for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
from pathlib import Path
import json
import shutil
import subprocess
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pandas as pd
from mvunlearn.data.fetch_data import ROOT
from mvunlearn.experiments.validate_results import validate_results
from mvunlearn.experiments.reporting import summaries, write_report

URL = 'https://github.com/Tracesource/RCAGL'

def table(columns, rows):
    return '\n'.join(['| ' + ' | '.join(columns) + ' |', '| ' + ' | '.join(['---'] * len(columns)) + ' |',
                      *['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]])

def run_stage_b(output):
    output = Path(output).resolve()
    manifest = json.loads((output / 'run_manifest.json').read_text(encoding='utf-8'))
    manifest.setdefault('stage_a_wall_seconds', manifest['wall_seconds'])
    if not manifest['status'].startswith('Stage A complete'):
        raise RuntimeError('Stage B is allowed only after Stage A is complete')
    frame = validate_results(output)
    subprocess.run([sys.executable, '-m', 'pytest', '-q'], cwd=ROOT, check=True)
    start = time.perf_counter()
    repo = ROOT / 'third_party/RCAGL'
    if not repo.exists():
        subprocess.run(['git', 'clone', URL, str(repo)], cwd=ROOT, check=True)
    origin = subprocess.check_output(['git', '-C', str(repo), 'remote', 'get-url', 'origin'], text=True).strip()
    if origin.removesuffix('.git') != URL:
        raise RuntimeError('Unexpected RCAGL clone origin')
    if subprocess.check_output(['git', '-C', str(repo), 'status', '--porcelain'], text=True).strip():
        raise RuntimeError('RCAGL source is modified; refusing to run it')
    commit = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    info = ['## Stage B: RCAGL', '', f'Reference: {URL}; commit `{commit}`. Reference code was not edited.', '',
            'Command: `matlab -batch "run(\'matlab/run_rcagl.m\')"`.', '']
    if shutil.which('matlab') is None:
        info += ['MATLAB is not on PATH; Stage B was skipped. Run the command above from the project root.', '']
        manifest['skipped'].append('MATLAB not on PATH; Stage B wrapper prepared but not executed.')
        print('matlab -batch "run(\'matlab/run_rcagl.m\')"', flush=True)
    else:
        env = os.environ.copy()
        env['MVUNLEARN_OUTPUT'] = str(output)
        print(f'Running RCAGL commit {commit} in MATLAB; log: {output / "rcagl_run.log"}', flush=True)
        with (output / 'rcagl_run.log').open('w', encoding='utf-8') as log:
            completed = subprocess.run(['matlab', '-batch', "run('matlab/run_rcagl.m')"], cwd=ROOT, env=env,
                                       stdout=log, stderr=subprocess.STDOUT)
        info += [f'MATLAB process exit code: {completed.returncode}; Stage B wall clock: {time.perf_counter() - start:.3f} seconds.', '']
        if completed.returncode == 0:
            reference = pd.read_csv(output / 'rcagl_baseline.csv')
            assert len(reference) == 20 and not reference.duplicated(['dataset', 'seed']).any()
            baseline = frame[(frame.model == 'MVAG') & (frame.setting == 'baseline') & frame.dataset.isin(reference.dataset)]
            rows = []
            for dataset in reference.dataset.unique():
                for label, data in [('RCAGL', reference), ('Python MVAG', baseline)]:
                    selected = data[data.dataset == dataset]
                    assert len(selected) == 5
                    rows.append([dataset, label, *[f'{selected[m].mean():.4f} ± {selected[m].std():.4f}' for m in ['acc', 'nmi', 'ari']]])
            info += ['Both methods use the same saved 80% training indices for each seed. RCAGL follows the entire published demo grid: anchors=[c,2c,3c], lambda=[1,100,1000,1e6]. As in the demo, the best ACC configuration is selected using ground truth; this gives RCAGL a tuning advantage. All 240 trials and their runtimes are retained in rcagl_grid.csv. The baseline CSV seconds column is the total grid-search time per dataset/seed.', '',
                     'RCAGL receives raw training features and applies its internal mapstd; Python MVAG uses the requested z-score or BBCSport TF-IDF preprocessing. Thus the comparison includes the reference preprocessing choices. The requested wrapper seeds are the five Stage A seeds, but the unmodified reference explicitly resets rand(\'twister\',12) internally: these are not five independent internal KMeans seeds.', '',
                     'MATLAB R2024b compatibility: our matlab/compat/graphconncomp.m delegates the symmetric-graph call to graph/conncomp. No reference file is changed. A four-thread CPU pool is used when Parallel Computing Toolbox is installed; otherwise reference parfor loops execute serially. GPU functions are not used.', '',
                     table(['Dataset', 'Method', 'ACC', 'NMI', 'ARI'], rows), '']
            manifest['status'] = 'Stage A complete; Stage B complete; all tests passed'
        else:
            log_text = (output / 'rcagl_run.log').read_text(encoding='utf-8', errors='replace')
            reason = ('Statistics and Machine Learning Toolbox is unavailable: the reference kmeans call requires it.'
                      if 'kmeans requires Statistics and Machine Learning Toolbox' in log_text
                      or 'RCAGL requires the Statistics and Machine Learning Toolbox' in log_text
                      else 'MATLAB execution failed; see rcagl_run.log.')
            info += [f'Stage B could not run: {reason} Nothing was installed. No RCAGL scores are claimed.', '',
                     'The earlier wrapper attempt also found Parallel Computing Toolbox unavailable; wrapper detection was corrected and that log is retained in rcagl_attempt1_parallel_toolbox.log. RCAGL itself was never edited.', '',
                     'The wrapper follows the demo grid anchors=[c,2c,3c], lambda=[1,100,1000,1e6], selects the best ACC as in the demo, and saves every trial. It uses the five saved Stage A splits. The reference internally resets the RNG to 12, so the five requested wrapper seeds are not five independent internal KMeans seeds.', '']
            # Keep an explicit empty schema instead of inventing observations.
            baseline_file = output / 'rcagl_baseline.csv'
            if not baseline_file.exists():
                pd.DataFrame(columns=['dataset','seed','anchors','lambda','acc','nmi','ari','seconds','iterations']).to_csv(baseline_file, index=False)
            baseline = frame[(frame.model == 'MVAG') & (frame.setting == 'baseline')]
            rows = []
            for dataset in ['Handwritten', 'BBCSport', 'Caltech101-7', 'OutdoorScene']:
                selected = baseline[baseline.dataset == dataset]
                rows += [[dataset, 'RCAGL', 'Unavailable', 'Unavailable', 'Unavailable'],
                         [dataset, 'Python MVAG', *[f'{selected[m].mean():.4f} ± {selected[m].std():.4f}' for m in ['acc', 'nmi', 'ari']]]]
            info += [table(['Dataset','Method','ACC','NMI','ARI'], rows), '',
                     'rcagl_baseline.csv contains the header only; there are no completed RCAGL measurements. Rerun the exact MATLAB command after the required toolbox becomes available. Stage A results remain complete.', '']
            manifest['skipped'] = [item for item in manifest['skipped'] if not item.startswith('Stage B comparison unavailable:')]
            manifest['skipped'].append('Stage B comparison unavailable: ' + reason)
    info += [f'Stage B invocation wall clock (includes cloning only when created in this invocation): {time.perf_counter() - start:.3f} seconds.', '']
    manifest['stage_b_commit'] = commit
    manifest['stage_b_wall_seconds'] = time.perf_counter() - start
    manifest['skipped'] = [item for item in manifest['skipped'] if item != 'Stage B optional; not requested for this command.']
    (output / 'STAGE_B.md').write_text('\n'.join(info), encoding='utf-8')
    write_report(frame, output, manifest, summaries(frame, output))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results')
    run_stage_b(parser.parse_args().output)
