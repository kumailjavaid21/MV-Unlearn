import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from datetime import datetime,timezone
from pathlib import Path
import argparse
import importlib
import json
import subprocess
import sys
import time
import pandas as pd
from .protocol import ROOT,OUTPUT,preservation,fetch_one,snapshot
from .private_noise import initialise
from .jobs import run_job
from .reporting import report

def tests():subprocess.run([sys.executable,'-m','pytest','-q'],cwd=ROOT,check=True)

def pilot(datasets,manifest):
    for dataset in datasets:fetch_one(dataset)
    with ProcessPoolExecutor(max_workers=4) as executor:
        pending={executor.submit(run_job,dataset,seed):(dataset,seed) for dataset in datasets
                 for seed in range(3 if dataset in ('MNIST-10k','ALOI') else 5)}
        while pending:
            done,_=wait(pending,timeout=30,return_when=FIRST_COMPLETED)
            for future in done:
                future.result(); task=pending.pop(future); print(f'Completed v3 {task}; {len(pending)} jobs pending',flush=True)
            report(manifest)
    tests()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--phase',choices=['all','four','report'],default='all');args=p.parse_args()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    snapshot()
    versions={}
    for module in ('numpy','scipy','sklearn','pandas','matplotlib','h5py','pytest'):
        try:versions[module]=importlib.import_module(module).__version__
        except ImportError:raise SystemExit(f'Missing {module}; nothing installed; stopping')
    path=OUTPUT/'run_manifest.json'
    manifest=json.loads(path.read_text()) if path.exists() else dict(status='running',stage_seconds={},skipped=[],started_utc=datetime.now(timezone.utc).isoformat())
    manifest.update(python=sys.executable,versions=versions,workers=4)
    if args.phase!='report':
        manifest['command']=subprocess.list2cmdline([sys.executable,*sys.argv])
        manifest['master_seed_sha256']=initialise()
    elif 'master_seed_sha256' not in manifest:
        raise SystemExit('No completed run manifest; report mode does not generate new DP randomness')
    previous=manifest.get('wall_seconds',0); start=time.perf_counter()
    tests()
    if args.phase!='report':
        if 'four' not in manifest['stage_seconds']:
            t=time.perf_counter(); pilot(['Handwritten','BBCSport','Caltech101-7','OutdoorScene'],manifest)
            manifest['stage_seconds']['four']=time.perf_counter()-t
        if 'forecast' not in manifest:
            durations=[json.loads(x.read_text())['wall_seconds'] for x in (OUTPUT/'jobs').glob('*/complete.json')]
            typical=float(pd.Series(durations).median())
            estimates={'MNIST-10k':typical*3*5/4,'scaling':typical*2,'stream':typical*6,
                       'NUS-WIDE':typical*5*1.5/4,'capacity':typical*12,'ALOI':typical*3*65/4}
            elapsed=manifest['stage_seconds']['four']; remaining=list(estimates)
            while remaining and elapsed+sum(estimates[k] for k in remaining)>8*3600:
                removed=remaining.pop();manifest['skipped'].append(f'{removed}: dropped from the end because runtime forecast exceeds eight hours')
            manifest['planned_remaining']=remaining
            manifest['forecast']=dict(per_context_median_seconds=typical,remaining_seconds=estimates,total_seconds=elapsed+sum(estimates[k] for k in remaining),budget_seconds=28800)
        print('RUNTIME FORECAST AFTER THE FOUR DATASETS:\n'+json.dumps(manifest['forecast'],indent=2),flush=True)
        if args.phase=='all':
            for stage in manifest['planned_remaining']:
                if stage in manifest['stage_seconds']:continue
                t=time.perf_counter()
                if stage in ('MNIST-10k','NUS-WIDE','ALOI'):pilot([stage],manifest)
                elif stage=='scaling':
                    from .scaling import run_scaling
                    run_scaling();tests()
                elif stage=='stream':
                    from .streams import run_streams
                    run_streams();tests()
                elif stage=='capacity':
                    from .capacity import run_capacity
                    run_capacity();tests()
                manifest['stage_seconds'][stage]=time.perf_counter()-t
                manifest['wall_seconds']=previous+time.perf_counter()-start; report(manifest)
    manifest['wall_seconds']=previous+time.perf_counter()-start
    manifest['protected_files']=preservation()
    manifest['status']='First four datasets complete; forecast recorded' if args.phase=='four' else 'Complete' if args.phase=='all' else manifest.get('status','running')
    report(manifest)
    if args.phase!='four':
        from .finalize import finalize
        finalize(manifest)
    for name in ('base_health_summary.csv','calibration.csv','headline_summary.csv','decision.csv'):
        file=OUTPUT/name
        if file.exists():print('\n'+name+'\n'+pd.read_csv(file).to_string(index=False),flush=True)

if __name__=='__main__':main()
