import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse
import hashlib
import importlib
import json
import subprocess
import sys
import time
from .protocol import ROOT,OUTPUT,MAIN,discover,preservation,snapshot

def tests():subprocess.run([sys.executable,'-m','pytest','-q'],cwd=ROOT,check=True)

def save(manifest):
    (OUTPUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')

def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['all','scaling','main','remaining','report'],default='all');args=p.parse_args()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    snapshot()
    manifest_path=OUTPUT/'run_manifest.json'
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else dict(status='running',stage_seconds={},skipped=[],started_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=0)
    if 'stage1_scaling' not in manifest['stage_seconds'] and (OUTPUT/'scaling_v4.csv').exists() and (OUTPUT/'scaling_run.log').exists():
        stat=(OUTPUT/'scaling_run.log').stat();seconds=stat.st_mtime-stat.st_ctime
        manifest['stage_seconds']['stage1_scaling']=seconds;manifest['wall_seconds']+=seconds
        manifest['stage1_timing_note']='Recovered from scaling log creation/final-write timestamps after a newly added test failed; corrected test passed before Stage 2.'
    manifest.setdefault('executed_phases',[]).append(dict(phase=args.phase,utc=datetime.now(timezone.utc).isoformat()))
    versions={}
    for module in ('numpy','scipy','sklearn','pandas','matplotlib','h5py','pytest'):
        try:versions[module]=importlib.import_module(module).__version__
        except ImportError:raise SystemExit(f'Missing {module}; nothing installed; stopping')
    secret=ROOT/'results/v3/private/master_seed.bin'
    if not secret.exists():raise SystemExit('Existing private DP master seed is missing; no replacement is generated.')
    manifest.update(python=sys.executable,versions=versions,workers=4,master_seed_sha256=hashlib.sha256(secret.read_bytes()).hexdigest())
    if args.phase!='report':manifest['command']=subprocess.list2cmdline([sys.executable,*sys.argv])
    previous=manifest['wall_seconds'];start=time.perf_counter()
    manifest['status']='running'
    def checkpoint(stage,stage_start):
        manifest['stage_seconds'][stage]=manifest['stage_seconds'].get(stage,0)+time.perf_counter()-stage_start
        manifest['wall_seconds']=previous+time.perf_counter()-start;save(manifest)
    t=time.perf_counter();tests();checkpoint('stage0_validation',t)
    paths,records=discover();available=MAIN+list(paths);manifest['datasets']=available;manifest['external_records']=records
    manifest['skipped']=[f'{r["dataset"]}: {r["status"]}: {r["reason"]}' for r in records if r['status']!='valid']
    save(manifest)
    if args.phase in ('all','scaling'):
        from .scaling import run_scaling
        t=time.perf_counter();run_scaling(available);tests();checkpoint('stage1_scaling',t)
    if args.phase in ('all','main'):
        from .experiment import run_main,run_variants
        t=time.perf_counter();run_main(available);tests();checkpoint('stage2_main',t)
        # Conservative measured projection: remaining shadow cells, LSC coding and streams.
        estimated_remaining=manifest['stage_seconds']['stage2_main']*2.5
        forecast=manifest['wall_seconds']+estimated_remaining
        manifest['forecast']=dict(projected_total_seconds=forecast,budget_seconds=8*3600,remaining_seconds=estimated_remaining,
            basis='2.5 times measured Stage 2, conservative allowance for variants, public studies, LSC and streams')
        manifest['reduce_stream']=forecast>8*3600
        manifest['reduce_shift']=forecast-manifest['stage_seconds']['stage2_main']*.3>8*3600
        print('Runtime forecast: '+json.dumps(manifest['forecast'])+'; reduce_stream='+str(manifest['reduce_stream'])+'; reduce_shift='+str(manifest['reduce_shift']),flush=True)
        save(manifest)
    if args.phase in ('all','remaining'):
        from .experiment import run_variants
        t=time.perf_counter();run_variants(available);tests();checkpoint('stage3_variants',t)
        from .studies import run_public_studies
        t=time.perf_counter();run_public_studies(available,include_shift=not manifest.get('reduce_shift',False));tests();checkpoint('stage4_public',t)
        from .generality import run_lsc
        t=time.perf_counter();run_lsc(available);tests();checkpoint('stage5_lsc',t)
        from .streams import run_streams
        if not manifest.get('reduce_stream',False):
            t=time.perf_counter();run_streams(available);tests();checkpoint('stage6_stream',t)
        else:manifest['skipped'].append('Stage 6 stream omitted by measured 8-hour runtime forecast')
        if manifest.get('reduce_shift',False):manifest['skipped'].append('Stage 4 shift omitted after Stage 6 reduction by runtime forecast')
    manifest['wall_seconds']=previous+time.perf_counter()-start
    manifest['protected_files']=preservation();manifest['status']={'scaling':'Scaling complete','main':'Main complete'}.get(args.phase,'Complete')
    save(manifest)
    if args.phase not in ('scaling','main'):
        from .finalize import finalize
        finalize(manifest)
    for name in ('base_health_summary.csv','calibration.csv','scaling_summary.csv','public_fraction_summary.csv','headline_summary.csv','decision.csv'):
        if (OUTPUT/name).exists():
            import pandas as pd
            print('\n'+name+'\n'+pd.read_csv(OUTPUT/name).to_string(index=False),flush=True)

if __name__=='__main__':main()
