"""Resume saved memory profiles and then emit reports; preserve previous logs."""
import os
from pathlib import Path
import subprocess
import sys


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    env=dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1')
    for phase in ('memory','paper'):
        path=root/'results/v7'/f'{phase}_resume_20261210.log'
        if path.exists():raise FileExistsError(path)
        print('Resuming v7:',phase,flush=True)
        with path.open('w',encoding='utf-8') as stream:
            result=subprocess.run([sys.executable,'-u',str(root/'experiments/run_pilot_v7.py'),'--phase',phase],cwd=root,env=env,stdout=stream,stderr=subprocess.STDOUT)
        result.check_returncode();print('Completed v7:',phase,flush=True)
