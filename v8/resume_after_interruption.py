"""Resume the interrupted E3 profiles, then run the remaining packages."""
import json
import sys

from continue_final import OUTPUT, invoke, main as finish


def main():
    outcomes_path = OUTPUT / 'compute_outcomes.json'
    outcomes = json.loads(outcomes_path.read_text(encoding='utf-8'))
    if outcomes.get('E2', {}).get('exit_code') != 0:
        raise RuntimeError('The resume requires completed E2 results')
    interrupted = outcomes.pop('E3', None)
    if interrupted:
        (OUTPUT / 'interrupted_compute_outcomes.json').write_text(
            json.dumps({'E2': outcomes['E2'], 'E3': interrupted}, indent=2), encoding='utf-8')
    outcomes_path.write_text(json.dumps(outcomes, indent=2), encoding='utf-8')
    outcomes['E3'] = dict(exit_code=invoke('E3'), log='E3_run.log')
    outcomes_path.write_text(json.dumps(outcomes, indent=2), encoding='utf-8')
    return finish()


if __name__ == '__main__':
    sys.exit(main())
