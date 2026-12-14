import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
import argparse,json,sys,subprocess,time,hashlib,importlib
from datetime import datetime,timezone
from .protocol import ROOT,OUTPUT,MAIN,LARGE,load,preservation,snapshot

def tests():subprocess.run([sys.executable,'-m','pytest','-q'],cwd=ROOT,check=True)
def save(manifest):(OUTPUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')

def forecast(manifest):
    scaling=manifest['stage_seconds']['stage4_scaling']
    # Scaling fits matched, fresh and bounded-refit models for every one of 50
    # requests at every n. Main/shadow studies need fewer full KMeans fits.
    projected=manifest['wall_seconds']+4*scaling
    manifest['forecast']=dict(projected_total_seconds=projected,budget_seconds=28800,remaining_seconds=4*scaling,
        basis='Four times measured scaling time for remaining work; scaling includes 50 full fresh/matched/bounded refits at every nested n')
    manifest['reduce_stream']=projected>28800;manifest['drop_sweep']=projected-2*scaling>28800
    manifest['skipped']=[s for s in manifest.get('skipped',[]) if not s.startswith('Budget:')]
    if manifest['reduce_stream']:manifest['skipped'].append('Budget: Stage 8 reduced to MNIST-10k after the Stage 4 runtime forecast')
    if manifest['drop_sweep']:manifest['skipped'].append('Budget: m sweep dropped after reducing Stage 8, per the pre-registered order')
    print('Runtime forecast after Stage 4: '+json.dumps(manifest['forecast'])+f'; MNIST-only stream={manifest["reduce_stream"]}; drop m sweep={manifest["drop_sweep"]}',flush=True);save(manifest)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['all','core','scaling','main','remaining','report'],default='all');args=parser.parse_args()
    OUTPUT.mkdir(parents=True,exist_ok=True);snapshot();path=OUTPUT/'run_manifest.json'
    manifest=json.loads(path.read_text()) if path.exists() else dict(started_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=0.,stage_seconds={},skipped=[])
    secret=ROOT/'results/v3/private/master_seed.bin'
    if not secret.exists():raise SystemExit('Existing private master seed absent; no replacement is generated')
    manifest.update(status='running',phase=args.phase,command=subprocess.list2cmdline([sys.executable,*sys.argv]),python=sys.executable,
        versions={k:importlib.import_module(k).__version__ for k in ('numpy','scipy','sklearn','pandas','matplotlib','pytest')},workers=4,
        master_seed_sha256=hashlib.sha256(secret.read_bytes()).hexdigest(),protected_files=preservation())
    previous=manifest['wall_seconds'];started=time.perf_counter()
    def stage(name,fn):
        t=time.perf_counter();fn();tests();manifest['stage_seconds'][name]=manifest['stage_seconds'].get(name,0)+time.perf_counter()-t
        manifest['wall_seconds']=previous+time.perf_counter()-started;manifest['protected_files']=preservation();save(manifest)
    tests();save(manifest)
    if args.phase in ('all','core'):
        def validate():
            rows=[]
            from ..data.fetch_data import sha256
            for name in MAIN:
                xs,y=load(name);print(f'v5 validated {name}: N={len(y)}, views={len(xs)}',flush=True)
                raw=ROOT/'data/raw'/f'{name}.mat' if name in MAIN[:6] else ROOT/'data/raw/yeqinglee'/('Reuters.mat' if name=='Reuters' else 'NUSWIDEOBJ.mat')
                rows.append(dict(dataset=name,n_samples=len(y),dims=[x.shape[1] for x in xs],sha256=sha256(raw)))
            (OUTPUT/'dataset_checksums.json').write_text(json.dumps(rows,indent=2))
        stage('stage0_data',validate)
        from .distribution import run_distributional
        stage('stages1_3_core',run_distributional)
    if args.phase in ('all','scaling'):
        from .scaling import run_scaling
        stage('stage4_scaling',run_scaling)
        forecast(manifest)
    if args.phase in ('all','main'):
        if args.phase=='main':forecast(manifest)
        from .experiment import run_main
        stage('stage5_main',lambda:run_main(include_sweep=not manifest.get('drop_sweep',False)))
    if args.phase in ('all','remaining'):
        from .generality import run_lsc
        stage('stage6_lsc',run_lsc)
        from .capacity import run_capacity
        stage('stage7_capacity',run_capacity)
        from .streams import run_streams
        stage('stage8_stream',lambda:run_streams(mnist_only=manifest.get('reduce_stream',False)))
    manifest['wall_seconds']=previous+time.perf_counter()-started;manifest['protected_files']=preservation()
    manifest['status']='Complete' if args.phase in ('all','remaining','report') else args.phase+' complete';save(manifest)
    if args.phase in ('all','remaining','report'):
        from .finalize import finalize
        finalize(manifest)

if __name__=='__main__':main()
