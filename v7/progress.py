"""Read-only status for long local runs; no scientific imports or key reads."""
import json
import time
from pathlib import Path
from datetime import datetime


def progress():
    output=Path(__file__).resolve().parents[1]/'results/v7'
    try:manifest=json.loads((output/'run_manifest.json').read_text())
    except (OSError,json.JSONDecodeError):return dict(stage='updating manifest',status='running',active=[])
    variants=2
    if not manifest.get('ginart_defaults_only'):
        variants+=int(manifest.get('ginart_q_alternative',True))+2*int(manifest.get('ginart_dc_sensitivity',True))
    jobs=output/'cache/jobs';active=[]
    for path in jobs.glob('*/B_*_requests.csv'):
        count=path.read_bytes().count(b'\n')-1
        if count<251:active.append(dict(case=path.parent.name+'/'+path.stem,kind='case',calls=count,total=251,stream=max(0,count-51),mtime=path.stat().st_mtime))
    block_count=0;refit_saved=0
    for path in jobs.glob('*/B_*_block*.csv'):
        block=int(path.stem.rsplit('_block',1)[1]);expected=1 if block==1 else 50
        count=path.read_bytes().count(b'\n')-1;refit_saved+=max(0,count)
        if count==expected:block_count+=1
        else:active.append(dict(case=path.parent.name+'/'+path.stem,kind='refit block',calls=count,total=expected,stream=max(0,(block-2)*50+count) if block>=2 else 0,mtime=path.stat().st_mtime))
    active.sort(key=lambda row:row['mtime'],reverse=True)
    now=time.time();span=now-manifest['budget_started_epoch']
    unobserved=sum(max(0.,min(now,item['resumed_epoch'])-max(manifest['budget_started_epoch'],item['last_checkpoint_epoch'])) for item in manifest.get('interruptions',[]))
    return dict(time=datetime.now().isoformat(timespec='seconds'),stage=manifest.get('running_stage',manifest.get('status')),status=manifest.get('status'),
                elapsed_hours=round((span-unobserved)/3600,3),calendar_hours=round(span/3600,3),completed=len(list(jobs.glob('*/B_*_summary.csv'))),baseline_total=20*(variants+7),
                memory_cells=len(list((output/'cache/memory').glob('*.csv'))),memory_total=59+4*variants,refit_blocks_complete=block_count,refit_blocks_total=240,refit_calls_saved=refit_saved,active=active)


if __name__=='__main__':print(json.dumps(progress()))
