"""Private fit orchestration. Attack scoring stays in unchanged key-blind modules."""
from pathlib import Path
import numpy as np
import pandas as pd

from ..v2.lira import shadow_membership
from ..v3.anchors import public_seed
from ..v4.attacks import all_calibrations,select_from_shadows
from ..v6.attack_scores import evaluate
from .common import prepare
from .study import target,tag
from .reservoir import fit


def privacy_job(task):
    name,split,prep,multiple=task;ctx=prepare(name,split,prep);directory=Path(ctx['directory']);path=directory/(tag(multiple)+'_privacy.csv')
    if path.exists():return str(path)
    original=target(ctx,multiple);n=len(ctx['truth']);pool=[np.concatenate((a,b)) for a,b in zip(ctx['train'],ctx['never'])];pool_ids=np.r_[ctx['train_ids'],ctx['never_ids']]
    masks=shadow_membership(len(pool_ids),ctx['n_shadows'],public_seed(split,'v5_shadow_halves'));statistics=[]
    for shadow,inside in enumerate(masks):
        checkpoint=directory/f'{tag(multiple)}_shadow_{shadow}.npz'
        if checkpoint.exists():
            with np.load(checkpoint) as saved:statistics.append(saved['statistics'])
            continue
        model=fit(ctx,multiple,m=original.m,scope=('shadow',shadow),views=[x[inside] for x in pool],ids=pool_ids[inside])
        values=model.full_features(pool);statistics.append(values);np.savez_compressed(checkpoint,statistics=values);del model
        print(f'v7 shadows {name} seed={split} {prep} r={multiple}m {shadow+1}/{len(masks)}',flush=True)
    statistics=np.asarray(statistics);calibrations=all_calibrations(statistics,masks);selection=select_from_shadows(statistics,masks)
    order=np.random.default_rng(public_seed(split,'deletion')).permutation(n);rows=[]
    for rate in (.05,.1):
        deleted=order[:max(1,round(n*rate))];keep=np.ones(n,bool);keep[deleted]=False
        positive=len(deleted);ids=np.r_[deleted,n+np.arange(len(ctx['never'][0]))];queries=[x[ids] for x in pool]
        changed=original.delete(deleted)
        fresh=fit(ctx,multiple,m=original.m,scope=('privacy_fresh',rate),views=[x[keep] for x in ctx['train']],ids=ctx['train_ids'][keep])
        scores={};metrics={}
        for method,model in [('FRESH',fresh),('R-DELETE',changed),('NO-UNLEARN',original)]:
            metric,raw=evaluate(model.full_features(queries),ids,positive,calibrations,selection);scores[method]=raw['selected'];metrics[method]=metric['selected']
        for method,metric in metrics.items():
            reference=metrics['FRESH'];rows.append(dict(dataset=name,seed=split,prep=prep,r_multiple=multiple,rate=rate,method=method,n_anchors=original.m,r_initial=len(original.reservoir_),n_train=n,n_deleted=positive,n_controls=len(ctx['never'][0]),n_shadows=ctx['n_shadows'],**selection,
                auc=metric['lira_auc'],tpr_at_1fpr=metric['tpr_at_1fpr'],tpr_at_5fpr=metric['tpr_at_5fpr'],fresh_auc=reference['lira_auc'],fresh_tpr_at_1fpr=reference['tpr_at_1fpr'],excess_auc=metric['lira_auc']-reference['lira_auc']))
        np.savez_compressed(directory/f'{tag(multiple)}_privacy_scores_{rate:g}.npz',n_positive=np.array(positive),**scores)
        del fresh,changed
    pd.DataFrame(rows).to_csv(path,index=False)
    print(f'v7 privacy {name} seed={split} {prep} r={multiple}m complete',flush=True);return str(path)
