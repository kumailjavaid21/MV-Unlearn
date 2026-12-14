"""Continue the already-authorized stages after the active main run finishes."""
import json,subprocess,sys,time
from .protocol import OUTPUT,ROOT

def main():
    print('Waiting for the active main run to finish; remaining stages are queued.',flush=True)
    while True:
        try:manifest=json.loads((OUTPUT/'run_manifest.json').read_text())
        except (FileNotFoundError,json.JSONDecodeError):time.sleep(5);continue
        status=manifest.get('status','')
        if status=='main complete':break
        if status=='Complete':return
        if status=='failed':raise RuntimeError(f"Main run failed at {manifest.get('failed_stage')}; continuation stopped")
        time.sleep(30)
    print('Main complete; starting scaling, privacy, streams, context, sensitivity and paper output.',flush=True)
    with (OUTPUT/'remaining_run.log').open('x',encoding='utf-8') as log:
        subprocess.run([sys.executable,'-u',str(ROOT/'experiments/run_pilot_v6.py'),'--phase','remaining'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    print('Remaining stages completed.',flush=True)

if __name__=='__main__':main()
