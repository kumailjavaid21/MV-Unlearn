"""Online LiRA: per-point conditional means, globally pooled fixed variances."""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from .references import fresh

def shadow_membership(n, count, seed):
    if count%2 or count<4: raise ValueError('Use an even number of >=4 shadows')
    rng=np.random.default_rng(seed)
    membership=np.zeros((count,n),bool)
    for pair in range(count//2):
        ids=rng.permutation(n)[:n//2]
        membership[2*pair,ids]=True
        membership[2*pair+1]=~membership[2*pair]
    return membership

def features(model, views):
    if hasattr(model,'m'):
        raw=model.attack_features(views)
        confidence=np.clip(raw[:,0],1e-6,1-1e-6)
        return np.column_stack((np.log(np.maximum(raw[:,1],1e-12)),np.log(confidence/(1-confidence))))
    raw=model.lira_features(views)
    return np.log(np.maximum(raw,1e-12))

class Calibration:
    def __init__(self, statistics, membership):
        statistics=np.asarray(statistics,float); membership=np.asarray(membership,bool)
        if statistics.shape[:2]!=membership.shape: raise ValueError('Shadow dimensions differ')
        if not (membership.any(0).all() and (~membership).any(0).all()):
            raise ValueError('Every point requires both IN and OUT observations')
        self.means_, self.variances_ = [], []
        for mask in (membership,~membership):
            count=mask.sum(0)
            mean=np.sum(statistics*mask[:,:,None],axis=0)/count[:,None]
            residual=(statistics-mean[None,:,:])**2
            variance=np.sum(residual*mask[:,:,None],axis=(0,1))/max(int(mask.sum())-len(count),1)
            self.means_.append(mean); self.variances_.append(np.maximum(variance,1e-6))
        self.counts_=membership.sum(0)

    def score(self, target_statistics, ids):
        values=np.asarray(target_statistics)
        likelihood=[]
        for means,variance in zip(self.means_,self.variances_):
            likelihood.append(-.5*np.sum(np.log(variance)+(values-means[ids])**2/variance,axis=1))
        return likelihood[0]-likelihood[1]

def train_shadows(original, pool, n_shadows, seed, record=None):
    membership=shadow_membership(len(pool[0]),n_shadows,seed+70000)
    statistics=[]
    for j,in_mask in enumerate(membership):
        model=fresh(original,[x[in_mask] for x in pool],seed+80000+j*1009)
        statistics.append(features(model,pool))
        if record: record(model,'shadow',shadow_index=j)
    statistics=np.stack(statistics)
    return Calibration(statistics,membership),statistics,membership

def attack_scores(calibration,model,pool,positive_ids,negative_ids):
    ids=np.concatenate((positive_ids,negative_ids))
    values=features(model,[x[ids] for x in pool])
    return calibration.score(values,ids)

def attack_metrics(scores,n_positive):
    truth=np.r_[np.ones(n_positive),np.zeros(len(scores)-n_positive)]
    fpr,tpr,_=roc_curve(truth,scores,drop_intermediate=False)
    return dict(lira_auc=float(roc_auc_score(truth,scores)),
                tpr_at_1fpr=float(tpr[fpr<=.01].max()),tpr_at_5fpr=float(tpr[fpr<=.05].max()))
