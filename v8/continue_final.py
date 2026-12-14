"""Finish the large dataset and consolidation after the core compute queue."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results/v8'


def invoke(phase, *args):
    log = OUTPUT / f'{phase}_run.log'
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1')
    print(f'Starting {phase}', flush=True)
    with log.open('a', encoding='utf-8') as stream:
        result = subprocess.run([sys.executable, '-B', '-u', str(ROOT/'v8/run.py'), phase, *args], cwd=ROOT,
                                env=env, stdout=stream, stderr=subprocess.STDOUT)
    print(f'{phase} returned {result.returncode}', flush=True)
    return result.returncode


def main():
    while True:
        try:
            e1 = json.loads((OUTPUT/'E1/status.json').read_text(encoding='utf-8'))
            if e1['status'] == 'stop':
                return 1
            outcomes = json.loads((OUTPUT/'compute_outcomes.json').read_text(encoding='utf-8'))
        except (OSError, ValueError):
            time.sleep(15)
            continue
        if 'E3' in outcomes or outcomes.get('E2', {}).get('exit_code') == 2:
            break
        time.sleep(15)

    results = {}
    try:
        schema_path = OUTPUT / 'E4/verified_mat_schema.json'
        if schema_path.is_file() and not any(item.get('exit_code') == 2 for item in outcomes.values()):
            schema = json.loads(schema_path.read_text(encoding='utf-8'))
            results['E4'] = invoke('E4', schema['path'])
        else:
            results['E4'] = 'not run: data unavailable or the authorized compute budget was reached'
        results['F'] = invoke('F')
    finally:
        results['verify'] = invoke('verify')
        (OUTPUT / 'final_outcomes.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    return int(any(isinstance(value, int) and value for value in results.values()))


if __name__ == '__main__':
    sys.exit(main())
