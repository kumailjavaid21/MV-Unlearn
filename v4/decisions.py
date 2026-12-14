import json
import numpy as np
import pandas as pd
from .protocol import OUTPUT,LARGE

def decide(pilot,health,calibration,exact):
    rows=[]
    records=json.loads((OUTPUT/'external_datasets.json').read_text()).get('records',[])
    def unavailable(name):
        reasons=[r.get('reason',r['status']) for r in records if r['dataset']==name and r['status']!='valid']
        return name+': unavailable'+(' ('+'; '.join(reasons)+')' if reasons else '')
    def add(name,passed,observed,threshold,notes='',status=None):
        rows.append(dict(criterion=name,passed=bool(passed),status=status or ('pass' if passed else 'fail'),observed=observed,threshold=threshold,notes=notes))
    selected=calibration[calibration.attack.eq('selected')]
    passed=selected.calibrated.sum();total=len(selected);failures=selected[~selected.calibrated].groupby('dataset').size()
    worst=int(failures.max()) if len(failures) else 0
    add('D1',total>0 and passed/total>=.95 and worst<=2,f'{passed}/{total} cells ({passed/max(total,1):.3%}); max failures/dataset={worst}',
        '>=95% own-FRESH selected AUC in [0.45,0.55]; <=2 failures per dataset','Cells average public seeds for each study/hyperparameter/setting/rate. All settings, including diagnostics, are retained.')
    scaling=pd.read_csv(OUTPUT/'scaling_summary.csv');details=[];okay=[]
    for name in ('NUS-WIDE-26K','Reuters'):
        s=scaling[scaling.dataset.eq(name)&scaling.request_type.eq('single')]
        if s.empty:details.append(unavailable(name));continue
        pub=s[s.strategy.eq('PUBLIC')&s.method.eq('ROW-DELETE')];npfit=s[s.method.eq('MATCHED-RETRAIN')]
        full=pub[pub.n_train.eq(pub.n_full)].iloc[0]
        good=pub.slope.iloc[0]<=.2 and npfit.slope.iloc[0]>=.7 and full.speedup_vs_matched>=10 and full.speedup_vs_fresh>=30
        okay.append(good);details.append(f'{name}: row slope={pub.slope.iloc[0]:.4f}, matched slope={npfit.slope.iloc[0]:.4f}, ratios={full.speedup_vs_matched:.2f}/{full.speedup_vs_fresh:.2f}')
    add('D2',len(okay)==2 and all(okay),'; '.join(details),'Both named datasets: row slope<=0.2; matched>=0.7; full speedups>=10x/30x',
        'MNIST/ALOI measurements are descriptive and cannot replace the two named datasets. Any observed threshold failure makes D2 fail even if the other dataset is unavailable.',status='incomplete' if len(okay)<2 and all(okay) else None)
    pub=pd.read_csv(OUTPUT/'public_fraction.csv');sub=pub[pub.public_fraction.eq(.05)&pub.status.eq('complete')]
    means=sub.groupby(['dataset','strategy']).acc.mean().unstack();details=[];count=0
    for name in LARGE:
        if name not in means.index:details.append(unavailable(name));continue
        loss=means.loc[name,'NONPRIVATE']-means.loc[name,'PUBLIC'];count+=int(loss<=.03);details.append(f'{name}: ACC loss={loss:.4f}')
    add('D3',count>=3,f'{count}/4 datasets; '+'; '.join(details),'PUBLIC ACC loss<=0.03 at p=.05 on >=3 of 4',status='incomplete' if count<3 and count+4-len(means)>=3 else None)
    candidates=pd.concat([pub[pub.public_fraction.eq(.01)],pd.read_csv(OUTPUT/'shift.csv')],ignore_index=True)
    keys=['dataset','public_fraction','shift'];valid=candidates[candidates.status.eq('complete')]
    public=valid[valid.strategy.eq('PUBLIC')].groupby(keys,dropna=False).acc.mean().rename('public_acc')
    dp=valid[valid.strategy.eq('DP-REFINE')&valid.rho.le(1)].groupby(keys+['rho'],dropna=False)[['acc','excess_auc_vs_fresh']].mean().reset_index()
    dp=dp.merge(public.reset_index(),on=keys,how='left');dp['gain']=dp.acc-dp.public_acc
    dp['qualifies']=dp.gain.ge(.03)&dp.excess_auc_vs_fresh.le(.02)
    dp.to_csv(OUTPUT/'dp_value.csv',index=False);winners=dp[dp.qualifies].dataset.unique().tolist()
    add('D4',len(winners)>=2,f'{len(winners)}/4 qualifying datasets: {winners}','rho<=1, gain>=.03 at p=.01 or class shift; paired ROW excess AUC<=.02',
        'Infeasible PUBLIC anchor cells cannot establish an ACC gain. See dp_value.csv for every candidate.',status='incomplete' if len(winners)<2 and len(winners)+4-valid.dataset.nunique()>=2 else None)
    lsc=health[health.pipeline.eq('LSC')&health.alpha.eq(1)&health.status.eq('complete')]
    utility=lsc.groupby(['dataset','strategy']).acc.mean().unstack();loss=float((utility.NONPRIVATE-utility.PUBLIC).mean())
    exact_lsc=exact[exact.pipeline.eq('LSC')]
    complete=len(utility)==5
    add('D5',complete and len(exact_lsc)>0 and exact_lsc.passed.all() and loss<=.03,
        f'{int(exact_lsc.passed.sum())}/{len(exact_lsc)} real-data exact rebuild checks; macro ACC loss={loss:.6f}',
        'Exact LSC tests pass; PUBLIC-LSC macro ACC loss<=.03',f'{len(utility)}/5 requested LSC datasets available; full macro is incomplete if any are missing. Utility averages seed base fits, then datasets, as in v3.',status='incomplete' if not complete else None)
    audit=pilot[pilot.study.eq('main')&pilot.attack.eq('selected')&pilot.headline&pilot.strategy.eq('NONPRIVATE')&pilot.calibrated]
    perf=audit.groupby(['dataset','method']).tpr_at_1fpr.mean().unstack();wins=[];details=[]
    for name,g in perf.iterrows():
        fresh=g.get('FRESH-RETRAIN',np.nan);no=g.get('NO-UNLEARN',np.nan);yes=bool(no>0 and no>=3*fresh)
        if yes:wins.append(name)
        details.append(f'{name}: NO={no:.6f}, FRESH={fresh:.6f}, ratio={no/fresh if fresh>0 else np.inf if no>0 else np.nan:.3f}')
    add('D6',len(wins)>=5,f'{len(wins)}/8 datasets; '+'; '.join(details),'NO selected TPR@1% >=3x own FRESH on >=5 of 8 main datasets',
        'Calibrated headline cells only; both-zero TPR is not evidence. Missing datasets never shrink the denominator.',
        status='incomplete' if len(wins)<5 and len(wins)+8-perf.index.nunique()>=5 else None)
    result=pd.DataFrame(rows);result.to_csv(OUTPUT/'decision.csv',index=False);return result
