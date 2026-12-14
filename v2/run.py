import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import importlib
import json
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime,timezone
import pandas as pd
from ..data.fetch_data import ROOT
from ..data.loaders import available,EXPECTED
from .prepare import prepare,OUTPUT
from .experiment import run_job
from .reporting import aggregate,write_report,plots

def main():
    parser=argparse.ArgumentParser(description='Pilot v2: health, references, downdates, online LiRA, scaling and MATLAB check.')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--phase',choices=['all','pilot','scaling','stage-b','report'],default='all')
    args=parser.parse_args()
    if args.workers<1: parser.error('workers must be positive')
    for module in ['numpy','scipy','sklearn','pandas','matplotlib','h5py','pytest']:
        try: importlib.import_module(module)
        except ImportError: raise SystemExit(f'Missing {module}; nothing installed; stopping.')
    output=OUTPUT
    started=time.perf_counter()
    old=json.loads((output/'run_manifest.json').read_text()) if (output/'run_manifest.json').exists() else {}
    datasets=available()
    manifest=dict(status='running',python=sys.executable,command=subprocess.list2cmdline([sys.executable,*sys.argv]),
                  workers=args.workers,started_utc=datetime.now(timezone.utc).isoformat(),datasets=datasets,seeds=list(range(5)),
                  n_shadows=16,wall_seconds=0,skipped=['Scene15.mat absent.'] if 'Scene15' not in datasets else [],phases={})
    if args.phase in ('all','pilot'):
        health=prepare(datasets)
        health_manifest=json.loads((output/'health_manifest.json').read_text())
        manifest['health_wall_seconds']=health_manifest['wall_seconds']; manifest['checksums']=health_manifest['checksums']
        subprocess.run([sys.executable,'-m','pytest','-q'],cwd=ROOT,check=True)
        serial=sum(r.seconds*((6+(len(EXPECTED[r.dataset][1]) if EXPECTED[r.dataset][1] else 3))*5.5+16*.7) for r in health.itertuples())
        forecast=serial/args.workers*1.5+manifest['health_wall_seconds']
        v1=json.loads((ROOT/'results/run_manifest.json').read_text())
        n_shadows=8 if forecast>3*v1['wall_seconds'] else 16
        # Completed jobs fix a run's calibration size; never silently mix shadow counts.
        existing=[json.loads(p.read_text())['n_shadows'] for p in (output/'jobs').glob('*/complete.json')]
        if existing:
            if len(set(existing))!=1: raise RuntimeError('Mixed shadow counts in existing jobs')
            n_shadows=existing[0]
        manifest['n_shadows']=n_shadows
        manifest['runtime_forecast_seconds']=forecast
        manifest['shadow_decision']=f'{n_shadows} shadows; conservative {args.workers}-worker runtime forecast {forecast:.1f}s, compared with 3×v1={3*v1["wall_seconds"]:.1f}s.'
        (output/'configuration.json').write_text(json.dumps(dict(datasets=datasets,seeds=list(range(5)),workers=args.workers,n_shadows=n_shadows,rates=[.01,.05,.1]),indent=2))
        print(manifest['shadow_decision'],flush=True)
        directories=[output/'jobs'/f'{dataset}_{seed}' for dataset in datasets for seed in range(5)]
        t=time.perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            pending={executor.submit(run_job,str(d),n_shadows):d for d in directories}
            while pending:
                done,_=wait(pending,timeout=20,return_when=FIRST_COMPLETED)
                for future in done:
                    path=future.result(); pending.pop(future)
                    print(f'Completed {path}; {len(pending)} jobs remaining',flush=True)
                frame=aggregate(output)
                if len(frame):
                    manifest['wall_seconds']=time.perf_counter()-started
                    write_report(frame,output,manifest)
        manifest['phases']['pilot_seconds']=time.perf_counter()-t
        frame=aggregate(output)
        from .validate import validate
        validate(output)
        plots(frame,output)
        manifest['status']='Pilot v2 complete; full grid validated; tests passed'
        manifest['wall_seconds']=time.perf_counter()-started
        write_report(frame,output,manifest)
    else:
        manifest=old
        frame=aggregate(output)
    if args.phase in ('all','scaling'):
        from .scaling import run_scaling
        t=time.perf_counter(); run_scaling(output,args.workers)
        manifest['phases']['scaling_seconds']=time.perf_counter()-t
    if args.phase in ('all','stage-b'):
        from .stage_b import stage_b
        t=time.perf_counter(); stage_b(output,manifest)
        manifest['phases']['stage_b_seconds']=time.perf_counter()-t
    from .validate import preservation
    preservation(output)
    manifest['v1_preserved']=True
    manifest['wall_seconds']=time.perf_counter()-started if args.phase in ('all','pilot') else manifest.get('wall_seconds',0)
    compact=write_report(frame,output,manifest)
    print('\nBASE HEALTH\n'+pd.read_csv(output/'base_health_summary.csv').to_string(index=False),flush=True)
    print('\nHEADLINE: random deletion 5% and 10%\n'+compact.to_string(index=False),flush=True)

if __name__=='__main__': main()
