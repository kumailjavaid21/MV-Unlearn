import argparse,json,time,subprocess,sys,hashlib,importlib,platform,re
from datetime import datetime,timezone
from .protocol import ROOT,OUTPUT,snapshot,preservation,provenance

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',default='all',choices=['all','engineering','validation','main','remaining','scaling','privacy','streams','context','sensitivity','paper']);args=parser.parse_args()
    OUTPUT.mkdir(parents=True,exist_ok=True);snapshot();provenance();p=OUTPUT/'run_manifest.json'
    m=json.loads(p.read_text()) if p.exists() else dict(started_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=0.,stage_seconds={},reductions=[])
    if any('No v6 processes remained' in item.get('reason','') for item in m.get('interrupted_attempts',[])):
        m['wall_seconds_note']='The overnight interruption duration was recovered from log creation/last-write timestamps; its exact process termination time is unavailable. Recorded total is a lower bound if execution continued beyond the last checkpoint. Per-method perf_counter timings are unaffected.'
    secret=ROOT/'results/v3/private/master_seed.bin'
    if not secret.exists():raise RuntimeError('Existing private seed absent')
    m.update(status='running',phase=args.phase,python=sys.executable,python_version=platform.python_version(),versions={name:importlib.import_module(name).__version__ for name in ('numpy','scipy','sklearn','pandas','matplotlib','numba','pytest')},workers=4,threads_per_worker=1,master_seed_sha256=hashlib.sha256(secret.read_bytes()).hexdigest())
    p.write_text(json.dumps(m,indent=2))
    def stage(key,fn):
        m['running_stage']=key;p.write_text(json.dumps(m,indent=2))
        started=time.perf_counter()
        try:
            fn()
            checked=subprocess.run([sys.executable,'-m','pytest','-q'],cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            print(checked.stdout,flush=True);checked.check_returncode()
            count=re.search(r'(\d+) passed',checked.stdout)
            if count:m['tests_passed']=int(count.group(1))
        except BaseException:
            elapsed=time.perf_counter()-started;m['stage_seconds'][key]=m['stage_seconds'].get(key,0)+elapsed;m['wall_seconds']+=elapsed;m.update(status='failed',failed_stage=key);p.write_text(json.dumps(m,indent=2));raise
        m['protected_files']=preservation();elapsed=time.perf_counter()-started;m['stage_seconds'][key]=m['stage_seconds'].get(key,0)+elapsed;m['wall_seconds']+=elapsed
        m.pop('running_stage',None)
        if m.get('failed_stage')==key:m.pop('failed_stage')
        p.write_text(json.dumps(m,indent=2))
        return elapsed
    if args.phase in ('all','engineering'):
        from .engineering import run_engineering
        stage('stage0_engineering',run_engineering)
    if args.phase in ('all','validation'):
        from .official import run_validation
        stage('stage2_validation',run_validation)
    if args.phase in ('all','main'):
        from .experiment import run_main
        latest_main=stage('stage1_main',run_main)
        # Remaining scaling, context and streams are conservatively forecast
        # from completed main and official-validation durations.
        forecast=m['wall_seconds']+3*latest_main+2*m['stage_seconds'].get('stage2_validation',0)
        m['forecast_basis']='Sunk execution wall time plus 3x latest main continuation and 2x validation; old interrupted-backend work remains in spent time, not projected future cost.'
        m['forecast_seconds']=forecast;m['reduce_stream']=forecast>57600;m['reduce_sensitivity']=forecast>64800;m['skip_large_rcagl']=forecast>72000
        m['reductions']=(['Stream length 500 to 200'] if m['reduce_stream'] else [])+(['Sensitivity restricted to Handwritten and MNIST-10k'] if m['reduce_sensitivity'] else [])+(['RCAGL skipped on large datasets'] if m['skip_large_rcagl'] else [])
        print('Runtime forecast after main:',forecast,'seconds; reductions:',m['reductions'],flush=True);p.write_text(json.dumps(m,indent=2))
    if args.phase in ('all','remaining','scaling'):
        from .scaling import run_scaling
        stage('stage5_scaling',run_scaling)
    if args.phase in ('all','remaining','privacy'):
        from .statistics_reporting import run_privacy
        stage('stage7_privacy',run_privacy)
    if args.phase in ('all','remaining','streams'):
        from .streams import run_streams
        m['matched_stream_stride']=10 if m.get('forecast_seconds',0)>28800 else 1
        stage('stage6_streams',lambda:run_streams(200 if m.get('reduce_stream') else 500,m['matched_stream_stride']))
    if args.phase in ('all','remaining','context'):
        from .official import run_context
        stage('stage3_context',lambda:run_context(m.get('skip_large_rcagl',False)))
    if args.phase in ('all','remaining','sensitivity'):
        from .sensitivity import run_sensitivity
        stage('stage4_sensitivity',lambda:run_sensitivity(m.get('reduce_sensitivity',False)))
    if args.phase in ('all','remaining','paper'):
        from .paper import run_paper
        stage('stage8_paper',lambda:run_paper(m))
    m['status']='Complete' if args.phase in ('all','remaining','paper') else args.phase+' complete';p.write_text(json.dumps(m,indent=2))
    if m['status']=='Complete':
        with (OUTPUT/'paper/methods.md').open('a',encoding='utf-8') as f:f.write(f"\nFinal verified stage wall clocks (s): {m['stage_seconds']}. Total execution: {m['wall_seconds']:.1f} s. Protected files verified unchanged: {m['protected_files']}. Python {m.get('python_version')}; package versions: {m.get('versions')}. Matched stream timing stride: {m.get('matched_stream_stride',1)}.\n")
        with (OUTPUT/'README.md').open('a',encoding='utf-8') as f:f.write(f"\nRecorded execution: {m['wall_seconds']/3600:.2f} hours; {m.get('tests_passed','unknown')} tests passed; {m['protected_files']} protected files match their original hashes. {m.get('wall_seconds_note','')}\n")

if __name__=='__main__':main()
