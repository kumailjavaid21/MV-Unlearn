"""Run the authorized E2 and E3 queues after E1 passes."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results/v8'


def main():
    e1_path = OUTPUT / 'E1/status.json'
    while True:
        try:
            audit = json.loads(e1_path.read_text(encoding='utf-8'))
        except (ValueError, OSError):
            time.sleep(5)
            continue
        if audit['status'] == 'pass':
            break
        if audit['status'] == 'stop':
            print('E1 mismatch. E2 and E3 remain gated.', flush=True)
            return 1
        time.sleep(5)

    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1')
    outcomes = {}
    for phase in ('E2', 'E3'):
        log = OUTPUT / f'{phase}_run.log'
        print(f'Starting {phase}', flush=True)
        with log.open('a', encoding='utf-8') as stream:
            result = subprocess.run([sys.executable, '-B', '-u', str(ROOT / 'v8/run.py'), phase], cwd=ROOT,
                                    env=env, stdout=stream, stderr=subprocess.STDOUT)
        print(f'{phase} returned {result.returncode}', flush=True)
        outcomes[phase] = dict(exit_code=result.returncode, log=log.name)
        (OUTPUT / 'compute_outcomes.json').write_text(json.dumps(outcomes, indent=2), encoding='utf-8')
        if result.returncode == 2:
            return result.returncode
    return int(any(item['exit_code'] for item in outcomes.values()))


if __name__ == '__main__':
    sys.exit(main())
