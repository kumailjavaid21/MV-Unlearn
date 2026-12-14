"""Local sequential continuation; never runs two scientific phases together."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'results/v7'


def main():
    while True:
        try:manifest=json.loads((OUTPUT/'run_manifest.json').read_text())
        except (OSError,json.JSONDecodeError):time.sleep(5);continue
        if manifest.get('status')=='failed':raise RuntimeError('Earlier v7 phase failed; inspect its log before resuming')
        if manifest.get('status')=='privacy complete':break
        time.sleep(10)
    environment=dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1')
    for phase in ('timing','baselines','memory','paper'):
        logfile=OUTPUT/f'{phase}_final_run.log'
        if logfile.exists():raise FileExistsError('Preserve existing continuation log before rerunning: '+str(logfile))
        print('Starting sequential v7 phase:',phase,flush=True)
        with logfile.open('w',encoding='utf-8') as stream:
            process=subprocess.run([sys.executable,'-u',str(ROOT/'experiments/run_pilot_v7.py'),'--phase',phase],cwd=ROOT,env=environment,stdout=stream,stderr=subprocess.STDOUT)
        process.check_returncode();print('Completed sequential v7 phase:',phase,flush=True)


if __name__=='__main__':main()
