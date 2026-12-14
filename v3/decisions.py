import numpy as np
import pandas as pd
from .protocol import OUTPUT

def decide(output=OUTPUT):
    pilot=pd.read_csv(output/'pilot_results.csv');calibration=pd.read_csv(output/'calibration.csv');health=pd.read_csv(output/'base_health.csv')
    rows=[]
    def add(name,passed,observed,threshold,notes=''):
        rows.append(dict(criterion=name,passed=bool(passed),observed=str(observed),threshold=str(threshold),notes=notes))
    expected=7*8*2
    add('C1',len(calibration)==expected and calibration.calibrated.all(),f'{int(calibration.calibrated.sum())}/{expected} calibration cells pass',
        'Every dataset/strategy/attack fresh AUC in [0.45,0.55]','Missing datasets or uncalibrated cells prevent a pass.')
    head=pilot[pilot.headline & pilot.attack.eq('full') & pilot.calibrated]
    ratios=[]
    for dataset,g in head[head.strategy=='NONPRIVATE'].groupby('dataset'):
        fresh=g[g.method=='FRESH-RETRAIN'].tpr_at_1fpr.mean();no=g[g.method=='NO-UNLEARN'].tpr_at_1fpr.mean()
        ratio=no/fresh if fresh>0 else np.inf if no>0 else 0.
        ratios.append((dataset,ratio))
    count=sum(r>=5 for _,r in ratios)
    add('C2',count>=4,f'{count}/7 datasets; '+', '.join(f'{d}:{r:.3g}x' for d,r in ratios),'>=5x fresh TPR on >=4 of 7 datasets','Only calibrated FULL-attack cells count; both-zero TPR is not evidence of leakage.')
    c3=[]
    for strategy,rho,g,method in [('PUBLIC',0.,0.,'ROW-DELETE'),('DP',1.,0.,'ROW-DELETE'),('Q',0.,.1,'Q-DELETE'),('Q',0.,.3,'Q-DELETE')]:
        eligible=head[(head.strategy==strategy)&(head.rho==rho)&(head.g_scale==g)]
        selected=eligible[eligible.method==method];ref=eligible[eligible.method=='FRESH-RETRAIN']
        excess=selected.excess_auc_vs_fresh.mean();tpr=selected.tpr_at_1fpr.mean();fresh=ref.tpr_at_1fpr.mean()
        ratio=tpr/fresh if fresh>0 else 0. if tpr==0 else np.inf
        passed=len(selected)>0 and excess<=.02+1e-12 and ratio<=1.5+1e-12
        c3.append(passed)
        add('C3-'+strategy+(f'-rho{rho:g}' if strategy=='DP' else f'-g{g:g}' if strategy=='Q' else ''),passed,
            f'excess AUC={excess:.6f}; TPR ratio={ratio:.6f}; eligible cells={len(selected)}','excess AUC<=0.02 AND TPR<=1.5x own fresh','Pooled calibrated headline cells only.')
    add('C3',all(c3),f'{sum(c3)}/4 strategy/grid checks pass','All four C3 checks pass')
    base=health.groupby(['dataset','strategy','rho','g_scale']).acc.mean()
    public_gaps=[];dp_gaps=[]
    for dataset in health.dataset.unique():
        original=base.loc[(dataset,'NONPRIVATE',0.,0.)]
        public_gaps.append((dataset,original-base.loc[(dataset,'PUBLIC',0.,0.)]))
        dp_gaps.append((dataset,original-base.loc[(dataset,'DP',1.,0.)]))
    public_mean=float(np.mean([g for _,g in public_gaps]))
    pub_pass=len(public_gaps)==7 and public_mean<=.03+1e-12
    public_every=len(public_gaps)==7 and all(g<=.03+1e-12 for _,g in public_gaps)
    dp_count=sum(g<=.05+1e-12 for _,g in dp_gaps)
    add('C4-PUBLIC',pub_pass,f'macro mean ACC loss={public_mean:.6f}; '+', '.join(f'{d}:{g:+.4f}' for d,g in public_gaps),
        'Macro mean NONPRIVATE ACC minus PUBLIC <=0.03 across all 7 datasets',
        'The brief does not specify PUBLIC pooling. C4 uses the macro mean and also reports the stricter per-dataset diagnostic separately. Utility alone is not privacy evidence.')
    add('D-PUBLIC-per-dataset',public_every,f'{sum(g<=.03+1e-12 for _,g in public_gaps)}/7 datasets individually within 0.03',
        'All 7 individually within 0.03','Diagnostic only; not an additional C4 gate.')
    add('C4-DP-rho1',dp_count>=4,f'{dp_count}/7 datasets; '+', '.join(f'{d}:{g:+.4f}' for d,g in dp_gaps),'<0.05 ACC loss on >=4 of 7 datasets')
    add('C4',pub_pass and dp_count>=4,f'PUBLIC={pub_pass}; DP qualifying datasets={dp_count}/7','Both C4 utility checks pass')
    scaling=output/'scaling.csv';stream=output/'stream.csv'
    if scaling.exists() and stream.exists():
        s=pd.read_csv(scaling);s=s[(s.n_train>=4000)&s.method.eq('ROW-DELETE')&((s.strategy=='PUBLIC')|((s.strategy=='DP')&(s.rho==1)))]
        med=s.groupby(['strategy','n_train']).speedup_vs_np_matched.median()
        latency=pd.read_csv(stream)
        mr=latency[(latency.strategy=='NONPRIVATE')&latency.method.eq('MATCHED-RETRAIN')].seconds.median()
        ratios_stream=[]
        for strategy,rho in [('PUBLIC',0.),('DP',1.)]:
            own=latency[(latency.strategy==strategy)&(latency.rho==rho)&latency.method.eq('ROW-DELETE')].seconds.median()
            ratios_stream.append((strategy,mr/own))
        min_scaling=float(med.min());min_stream=min(v for _,v in ratios_stream)
        add('C5',len(med)==4 and min_scaling>=10 and min_stream>=20,
            'scaling per-strategy/n medians='+str({str(k):round(v,4) for k,v in med.items()})+'; stream median ratios='+str(ratios_stream),
            'ROW >=10x at n=4000 and 6000; pooled median stream latency >=20x lower','PUBLIC and DP rho=1 both required. Timing evidence remains descriptive when attack calibration fails.')
    else:add('C5',False,'Required scaling or stream stage unavailable','Both timing stages required','Budget-skipped evidence is not a pass.')
    decision=pd.DataFrame(rows);decision.to_csv(output/'decision.csv',index=False)
    return decision
