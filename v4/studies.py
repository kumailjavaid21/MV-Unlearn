from pathlib import Path
import pandas as pd
from .protocol import OUTPUT,LARGE,seeds
from .factory import Spec
from .experiment import run_tasks

SPECS=[Spec('NONPRIVATE'),Spec('PUBLIC'),*[Spec('DP-REFINE',r) for r in (.25,1.,4.)]]

def study_table(frame,study):
    paths=sorted((OUTPUT/'jobs').glob(f'*/{study}_*_health.csv'))
    health=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True) if paths else pd.DataFrame()
    if health.empty:return health
    keys=['dataset','seed','pipeline','dim','public_fraction','shift','strategy','rho','T','alpha']
    if 'lira_auc' in frame:
        privacy=frame[frame.attack.eq('selected') & frame.method.eq('ROW-DELETE')]
        fields=['lira_auc','tpr_at_1fpr','tpr_at_5fpr','excess_auc_vs_fresh','excess_tpr_at_1fpr']
        if len(privacy):health=health.merge(privacy.groupby(keys,dropna=False)[fields].mean().reset_index(),on=keys,how='left')
    health.to_csv(OUTPUT/f'{study}.csv',index=False);return health

def run_public_studies(available,include_shift=True):
    for study,shift,ps in [('public_fraction',False,(.01,.02,.05,.1,.2)),('shift',True,(.05,.2))]:
        if shift and not include_shift:
            pd.DataFrame(columns=['dataset','status']).to_csv(OUTPUT/'shift.csv',index=False);continue
        tasks=[]
        for name in LARGE:
            if name not in available:continue
            for seed in seeds(name):
                for p in ps:
                    for spec in SPECS:
                        attack=spec.strategy!='NONPRIVATE' and (shift or p in (.01,.05))
                        tasks.append((name,seed,50,p,shift,spec,study,[('random',.05),('random',.1)],attack))
        frame=run_tasks(tasks);study_table(frame,study)
