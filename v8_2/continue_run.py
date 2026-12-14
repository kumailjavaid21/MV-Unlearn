"""Run each v8.2 stage after its verification gate, within the shared deadline."""
import os
import subprocess
import sys
import time

from protection import OUTPUT, ROOT


def run(module, args, deadline):
    remaining = deadline-time.time()
    if remaining <= 0:
        raise TimeoutError('v8.2 deadline reached')
    with (OUTPUT/f'{module}_{args[0]}_run.log').open('x', encoding='utf-8') as log:
        subprocess.run([sys.executable, '-B', '-u', str(ROOT/'v8_2'/f'{module}.py'), *args],
                       cwd=ROOT, env=dict(os.environ, PYTHONIOENCODING='utf-8'),
                       stdout=log, stderr=subprocess.STDOUT, timeout=remaining+10, check=True)


def main(deadline):
    target = OUTPUT/'replay_reference_hashes.csv'
    while not target.is_file():
        error = OUTPUT/'reference_stderr.log'
        if error.is_file() and error.stat().st_size:
            raise RuntimeError('Reference replay stopped. Inspect reference_stderr.log.')
        if time.time() >= deadline:
            raise TimeoutError('v8.2 deadline reached during the reference gate')
        time.sleep(5)
    # The child asserts the original per-request metadata and checks every reference checkpoint.
    run('measure', ['profile', str(deadline)], deadline)
    run('summarize', ['profile'], deadline)
    run('equivalence', [str(deadline)], deadline)
    run('measure', ['fixed', str(deadline)], deadline)
    run('summarize', ['fix'], deadline)


if __name__ == '__main__':
    main(float(sys.argv[1]))
