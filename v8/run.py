"""Single-process entry point for the v8 finalization experiments."""
import argparse
import json
import os
from pathlib import Path
import sys


THREADS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS', 'BLIS_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS')


def main():
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    sys.dont_write_bytecode = True
    for name in THREADS:
        os.environ[name] = '1'
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['snapshot', 'sanity', 'E1', 'E2', 'E3', 'memory-cell', 'E4', 'F', 'verify'])
    parser.add_argument('cell', nargs='*')
    parser.add_argument('--all-available-deleted-probes', action='store_true')
    args = parser.parse_args()
    phase = args.phase
    from mvunlearn.v8.protection import OUTPUT, SNAPSHOT, snapshot, verify
    OUTPUT.mkdir(exist_ok=True)
    if phase == 'snapshot':
        snapshot(SNAPSHOT)
    elif phase in ('sanity', 'E1'):
        from mvunlearn.v8.audit import run
        run(THREADS, sanity_only=phase == 'sanity', short_deleted=args.all_available_deleted_probes)
    elif phase == 'verify':
        print(f'Verified {verify():,} protected files', flush=True)
    elif phase == 'memory-cell':
        if len(args.cell) != 6:
            parser.error('memory-cell requires dataset, method, version, seed, mode and path')
        from mvunlearn.v8.memory import profile_cell
        dataset, method, version, seed, mode, path = args.cell
        profile_cell(dataset, method, version, int(seed), mode, Path(path))
    else:
        from mvunlearn.v8.budget import BudgetReached, account, deadline
        try:
            with account(phase):
                if phase == 'E2':
                    from mvunlearn.v8.efficiency import run
                    run()
                elif phase == 'E3':
                    from mvunlearn.v8.history import run
                    status_path = OUTPUT / 'E3/status.json'
                    status = json.loads(status_path.read_text(encoding='utf-8')) if status_path.is_file() else {}
                    if status.get('status') != 'E3a_to_E3e_complete' and not run():
                        raise AssertionError('E3a found a released-state mismatch; subsequent E3 packages were stopped.')
                    from mvunlearn.v8.memory import run as measure
                    measure(deadline())
                elif phase == 'E4':
                    if len(args.cell) != 1:
                        parser.error('E4 requires the verified dataset path')
                    from mvunlearn.v8.large_scale import run
                    run(Path(args.cell[0]).resolve())
                elif phase == 'F':
                    from mvunlearn.v8.reporting import finish
                    if not finish():
                        raise AssertionError('An expected-value check failed. The measured values and check records were retained.')
        except BudgetReached as error:
            print(error, flush=True)
            return 2


if __name__ == '__main__':
    sys.exit(main())
