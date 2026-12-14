import argparse,json,time,sys,subprocess,re,hashlib
from datetime import datetime,timezone
from .common import ROOT,OUTPUT,preservation,elapsed_accounting


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['utility','exactness','timing','privacy','baselines','memory','paper','remaining','finish','all'],default='all');args=parser.parse_args()
    path=OUTPUT/'run_manifest.json'
    m=json.loads(path.read_text()) if path.exists() else dict(started_utc=datetime.now(timezone.utc).isoformat(),budget_started_epoch=OUTPUT.stat().st_ctime-600,preflight_allowance_seconds=600,stage_seconds={},reductions=[])
    preference=OUTPUT/'budget_preference.json'
    if preference.exists():m['budget_policy']=json.loads(preference.read_text())
    interruptions=OUTPUT/'interruption_accounting.json'
    if interruptions.exists():m['interruptions']=json.loads(interruptions.read_text())
    m.update(status='running',phase=args.phase,workers=4,threads_per_worker=1,python=sys.executable,
             master_seed_sha256=hashlib.sha256((ROOT/'results/v3/private/master_seed.bin').read_bytes()).hexdigest())
    def save():
        m.update(elapsed_accounting(m));m['budget_elapsed_seconds']=m['accounted_execution_seconds_lower_bound'];path.write_text(json.dumps(m,indent=2))
    def stage(name,fn):
        m['running_stage']=name;save();started=time.perf_counter()
        try:
            fn()
            tests=subprocess.run([sys.executable,'-m','pytest','-q'],cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            print(tests.stdout,flush=True);tests.check_returncode();m['tests_passed']=int(re.search(r'(\d+) passed',tests.stdout).group(1))
            expected=re.search(r'(\d+) xfailed',tests.stdout);m['expected_upstream_failures']=int(expected.group(1)) if expected else 0
            m['protected_files']=preservation()
        except BaseException:
            m.update(status='failed',failed_stage=name);m['stage_seconds'][name]=m['stage_seconds'].get(name,0)+time.perf_counter()-started;save();raise
        m['stage_seconds'][name]=m['stage_seconds'].get(name,0)+time.perf_counter()-started;m.pop('running_stage',None);m.pop('failed_stage',None);save()
    save()
    if args.phase in ('all','utility'):
        from .study import run_utility
        stage('A_utility',run_utility)
    if args.phase in ('all','remaining','exactness'):
        from .engineering import run_exactness
        stage('A_exactness',run_exactness)
    if args.phase in ('all','remaining','timing'):
        from .timing import run_timing
        stage('A_timing',lambda:run_timing(m))
    if args.phase in ('all','remaining','finish','privacy'):
        from .privacy import run_privacy
        stage('A_privacy',lambda:run_privacy(m))
    if args.phase in ('all','remaining','finish','baselines'):
        from .baselines import run_baselines
        stage('B_baselines',lambda:run_baselines(m))
    if args.phase in ('all','remaining','finish','memory'):
        from .memory import run_memory
        stage('C_memory',lambda:run_memory(m))
    if args.phase in ('all','remaining','finish','paper'):
        from .paper import run_paper
        stage('paper',lambda:run_paper(m))
    m['status']='Complete' if args.phase in ('all','remaining','finish','paper') else args.phase+' complete';save()

if __name__=='__main__':main()
