import argparse
from datetime import datetime, timezone
import hashlib
import json
import platform
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from .common import ROOT, OUTPUT, preservation
from ..v6.protocol import SPECS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['all', 'utility', 'capacity', 'report'], default='all')
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not (OUTPUT / 'preservation.json').exists():
        raise RuntimeError('Create the v1-v6 preservation snapshot before running fits')
    path = OUTPUT / 'run_manifest.json'
    m = json.loads(path.read_text()) if path.exists() else dict(
        budget_started_epoch=OUTPUT.stat().st_ctime - 600,
        preflight_allowance_seconds=600, stage_seconds={}, reductions=[],
        started_utc=datetime.now(timezone.utc).isoformat())
    m.update(status='running', phase=args.phase, workers=4, threads_per_worker=1,
             python=sys.executable, python_version=platform.python_version(),
             master_seed_sha256=hashlib.sha256((ROOT / 'results/v3/private/master_seed.bin').read_bytes()).hexdigest())

    def save():
        m['budget_elapsed_seconds'] = time.time() - m['budget_started_epoch']
        path.write_text(json.dumps(m, indent=2))

    def stage(name, function):
        m['running_stage'] = name
        save()
        started = time.perf_counter()
        try:
            result = function()
        except BaseException:
            m.update(status='failed', failed_stage=name)
            m['stage_seconds'][name] = m['stage_seconds'].get(name, 0) + time.perf_counter() - started
            save()
            raise
        m['stage_seconds'][name] = m['stage_seconds'].get(name, 0) + time.perf_counter() - started
        m.pop('running_stage', None)
        if m.get('failed_stage') == name:
            m.pop('failed_stage')
        save()
        return result

    save()
    if args.phase in ('all', 'utility'):
        from .fits import run_utility
        stage('A_utility', run_utility)
        m['protected_files'] = stage('hash_after_A', preservation)
    if args.phase in ('all', 'capacity'):
        from .fits import run_capacity_wave
        twenty = stage('B_20c', lambda: run_capacity_wave(20))
        forty = stage('B_40c', lambda: run_capacity_wave(40))
        # Predict the 80c wave from measured 20c/40c cell costs, respecting caps.
        # No timings or fitting parameters are changed after observing outcomes.
        paired = twenty.merge(forty, on=['dataset', 'seed', 'strategy', 'prep'], suffixes=('_20', '_40'))
        projected = []
        for row in paired.itertuples():
            ratio = max(row.n_anchors_40 / row.n_anchors_20, 1.0001)
            exponent = np.clip(np.log(max(row.elapsed_seconds_40 / max(row.elapsed_seconds_20, .001), 1)) / np.log(ratio), 1, 3)
            next_m = min(80 * SPECS[row.dataset][2], 1000, row.n_train_40 // 5)
            projected.append(1.3 * row.elapsed_seconds_40 * (next_m / row.n_anchors_40) ** exponent)
        future = sum(projected) / 4 + max(projected) / 2
        m['forecast_80c_seconds'] = float(future)
        m['forecast_total_seconds'] = float(time.time() - m['budget_started_epoch'] + future + 600)
        print('80c runtime forecast:', m['forecast_80c_seconds'], 'seconds; total including final checks:', m['forecast_total_seconds'], flush=True)
        m['include_80c'] = bool(m['forecast_total_seconds'] <= 14400)
        if m['include_80c']:
            stage('B_80c', lambda: run_capacity_wave(80))
        elif 'Task B 80c dropped by runtime forecast' not in m['reductions']:
            m['reductions'].append('Task B 80c dropped by runtime forecast')
        save()
        multiples = [20, 40] + ([80] if m['include_80c'] else [])
        pd.concat([pd.read_csv(OUTPUT / f'capacity_{multiple}c.csv', float_precision='round_trip') for multiple in multiples], ignore_index=True).to_csv(OUTPUT / 'random_capacity.csv', index=False)
    if args.phase in ('all', 'report'):
        from .report import run_report
        stage('reports', lambda: run_report(m))
        def tests():
            checked = subprocess.run([sys.executable, '-m', 'pytest', '-q'], cwd=ROOT, text=True,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            print(checked.stdout, flush=True)
            checked.check_returncode()
            import re
            m['tests_passed'] = int(re.search(r'(\d+) passed', checked.stdout).group(1))
        stage('tests', tests)
        m['protected_files'] = stage('final_hashes', preservation)
        m['status'] = 'Complete'
    else:
        m['status'] = args.phase + ' complete'
    save()
    if m['status'] == 'Complete':
        with (OUTPUT / 'README.md').open('a', encoding='utf-8') as f:
            f.write(f"\nFinal checks: {m['tests_passed']} tests pass; {m['protected_files']} protected files unchanged. Budget elapsed including the conservative 10-minute preflight allowance: {m['budget_elapsed_seconds']/3600:.3f} hours.\n")


if __name__ == '__main__':
    main()
