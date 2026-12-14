from itertools import combinations
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from .protocol import OUTPUT
from .private import private_rng,sample_indices,delete_indices

def distribution_case(case):
    count=200000;n=12;m=3;requests=[0,1] if case=='two_record_batch' else [0]
    universe=np.array([i for i in range(n) if i not in requests]);categories={tuple(c):j for j,c in enumerate(combinations(universe,m))}
    left=np.zeros(len(categories),int);right=left.copy();rng=private_rng('distribution',case,'update');reference=private_rng('distribution',case,'fresh')
    for _ in range(count):
        if case=='conditioned_anchor':ids=np.r_[0,1+sample_indices(11,2,rng)]
        elif case=='conditioned_nonanchor':ids=1+sample_indices(11,3,rng)
        else:ids=sample_indices(n,m,rng)
        ids=delete_indices(n,ids,requests,rng);left[categories[tuple(sorted(ids))]]+=1
        fresh=np.sort(universe[sample_indices(len(universe),m,reference)]);right[categories[tuple(fresh)]]+=1
    statistic,p,df,_=chi2_contingency(np.vstack((left,right)),correction=False)
    return dict(case=case,n=n,m=m,runs_per_arm=count,n_categories=len(categories),chi_square=statistic,degrees_freedom=df,p_value=p,passed=p>.01)

def run_distributional():
    path=OUTPUT/'distributional_test.csv'
    if path.exists():return pd.read_csv(path)
    cases=['fixed_record','conditioned_anchor','conditioned_nonanchor','two_record_batch']
    with ProcessPoolExecutor(max_workers=4) as ex:rows=list(ex.map(distribution_case,cases))
    result=pd.DataFrame(rows);result.to_csv(path,index=False);print(result.to_string(index=False),flush=True);return result
