import warnings
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (roc_auc_score, average_precision_score, balanced_accuracy_score,
                             matthews_corrcoef,brier_score_loss)
from sklearn.preprocessing import StandardScaler
from imblearn.ensemble import BalancedRandomForestClassifier
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from joblib import Parallel,delayed
import scipy.special as special
from scipy.stats import ks_2samp
from scipy.stats import false_discovery_control
X=np.loadtxt('../data/secom.data')
a=pd.read_csv('../data/secom_labels.data',header=None,sep=' ')
t=pd.to_datetime(a[1],format='%d/%m/%Y %H:%M:%S')
y=(a[0].values>0).astype(int)
assert t.is_monotonic_increasing and y.sum()==104
def prep(i,j):
    keep=np.isnan(X[i]).mean(0)<.5
    z=SimpleImputer(strategy='median').fit(X[i][:,keep]).transform(X[:,keep])
    z=z[:,z[i].var(0)>1e-8]
    z=StandardScaler().fit(z[i]).transform(z)
    order=np.argsort(-np.nan_to_num(f_classif(z[i],y[i])[0]))
    return z[i][:,order],z[j][:,order]
def fit(n,h,x,b,v):
    weight=(len(b)-b.sum())/b.sum()
    params=dict(n_estimators=100,random_state=42,n_jobs=1)
    if n=='RF':
        f=RandomForestClassifier(**params,max_depth=8,class_weight='balanced')
    if n=='BRF':
        f=BalancedRandomForestClassifier(**params,max_depth=8)
    if n=='Elastic':
        # Convex weighted logistic objective with nonnegative split coefficients.
        from scipy.optimize import minimize
        w=len(b)/(2*np.bincount(b)[b])
        m=x.shape[1]
        lam=.5/[.01,.1][h]
        def objective(z):
            beta=z[:m]-z[m:2*m]
            eta=x@beta+z[-1]
            loss=w@(np.logaddexp(0,eta)-b*eta)+lam*(z[:-1].sum()+.5*(beta@beta))
            diff=w*(special.expit(eta)-b)
            grad=x.T@diff+lam*beta
            return loss,np.r_[grad+lam,-grad+lam,diff.sum()]
        opt=minimize(objective,np.zeros(2*m+1),jac=True,method='L-BFGS-B',
                     bounds=[(0,None)]*(2*m)+[(None,None)],options={'maxiter':3000,'ftol':1e-12})
        assert opt.success,opt.message
        z=opt.x
        return special.expit(v@(z[:m]-z[m:2*m])+z[-1])
    if n=='LGBM':
        f=LGBMClassifier(**params,verbosity=-1,num_leaves=[4,8][h],learning_rate=.05,scale_pos_weight=weight)
    if n=='XGB':
        f=XGBClassifier(**params,max_depth=[2,4][h],learning_rate=.05,scale_pos_weight=weight)
    if n=='Cat':
        f=CatBoostClassifier(iterations=100,learning_rate=.05,depth=[3,5][h],random_seed=42,thread_count=1,
                             auto_class_weights='Balanced',verbose=False,allow_writing_files=False)
    f.fit(x,b)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='X does not have valid feature names')
        return f.predict_proba(v)[:,1]
def score(b,p):
    z=p>=.5
    return [roc_auc_score(b,p),average_precision_score(b,p),balanced_accuracy_score(b,z),matthews_corrcoef(b,z),brier_score_loss(b,p)]
def fold(end,window):
    i=np.arange(0 if window=='expand' else end-567,end)
    j=np.arange(end,end+200)
    cut=end-150
    while t[cut]==t[cut-1]:cut-=1
    assert t[end]>t[end-1] and y[cut:end].min()!=y[cut:end].max()
    tr=i[i<cut]; va=np.arange(cut,end)
    x,v=prep(tr,va);u,w=prep(i,j)
    stats=[];probs=[]
    for n in ['Prior','RF_all','RF','BRF','Elastic','LGBM','XGB','Cat']:
        if n=='Prior':
            k=h=0;p=cal=np.full(len(j),y[i].mean())
        else:
            candidates=[]
            for k in ([999] if n=='RF_all' else [32,100]):
                for h in ([0] if n.startswith('RF') or n=='BRF' else [0,1]):
                    q=fit(n.split('_')[0],h,x[:,:k],y[tr],v[:,:k])
                    candidates.append((average_precision_score(y[va],q),k,h,q))
            _,k,h,q=max(candidates,key=lambda z:z[0])
            p=fit(n.split('_')[0],h,u[:,:k],y[i],w[:,:k])
            trans=lambda z:special.logit(np.clip(z,1e-5,1-1e-5)).reshape(-1,1)
            calibrator=LogisticRegression().fit(trans(q),y[va])
            cal=calibrator.predict_proba(trans(p))[:,1]
        stats.append([end,window,n,y[j].sum(),k,h,*score(y[j],p),brier_score_loss(y[j],cal)])
        probs.extend(zip(j,[window]*200,[n]*200,y[j],p,cal))
    ks=[ks_2samp(x1,x2,method='asymp') for x1,x2 in zip(u.T,w.T)]
    drift=[end,window,len(ks),np.median([z.statistic for z in ks]),(false_discovery_control([z.pvalue for z in ks])<=.05).sum(),y[i].mean(),y[j].mean()]
    return stats,probs,drift
if __name__=='__main__':
    res=Parallel(n_jobs=3,verbose=5)(delayed(fold)(e,s) for e in range(567,1567,200) for s in ['expand','rolling'])
    for name,data,header in [('folds',sum([r[0] for r in res],[]),'end window model events k h auc ap ba mcc brier calibrated'),
        ('probabilities',sum([r[1] for r in res],[]),'index window model label probability calibrated'),
        ('drift',[r[2] for r in res],'end window features medianKS shifted base_rate test_rate')]:
        pd.DataFrame(data,columns=header.split()).to_csv(name+'.csv',index=False)
