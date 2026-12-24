"""SECOM time holdout. Run inside extension/ under the CFCA repository."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
import shap
from scipy.stats import rankdata
from joblib import Parallel, delayed
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from stress import screen


def run(seed,X,y,pool,test,ids,split):
    sample=np.random.default_rng(seed).choice(pool,len(pool))
    f=RandomForestClassifier(n_estimators=100,max_depth=8,class_weight='balanced',random_state=seed)
    f.fit(X[sample],y[sample])
    pr=f.predict_proba(X[test])
    rows=[]
    for method in ('tree_path_dependent','interventional'):
        bg=None if method=='tree_path_dependent' else X[np.random.default_rng(2026).choice(pool,16,replace=False)]
        obj=shap.TreeExplainer(f,data=bg,feature_perturbation=method)
        z=obj.shap_values(X[test],check_additivity=False)
        err=float(np.max(abs(z.sum(1)+obj.expected_value-pr)))
        assert err<1e-5, err
        a,b=np.split(abs(z[:,:,1]),2)
        row=dict(split=split,method=method,seed=seed,features=len(ids),max_error=err,
                 positive=int(y[test[300:]].sum()),auc=roc_auc_score(y[test[300:]],pr[300:,1]),
                 ap=average_precision_score(y[test[300:]],pr[300:,1]),mean=a.mean(0).tolist())
        for tag,v in [('D',a),('C',b)]:
            row[tag]=ids[screen(v,len(ids)//3)].tolist()
        rows.append(row)
    return rows


if __name__=='__main__':
    folder=Path('../data')
    x=np.loadtxt(folder/'secom.data')
    dat=pd.read_csv(folder/'secom_labels.data',sep=' ',header=None)
    y=(dat[0].to_numpy()>0).astype(int)
    time=pd.to_datetime(dat[1],format='%d/%m/%Y %H:%M:%S')
    assert time.is_monotonic_increasing and time[966]<time[967] and time[1266]<time[1267]
    results=[]
    for split in ('time','random'):
        pool,test=np.arange(967),np.arange(967,1567)
        if split=='random':
            pool,res=train_test_split(np.arange(len(y)),test_size=600,stratify=y,random_state=42)
            d,c=train_test_split(res,test_size=300,stratify=y[res],random_state=44)
            test=np.r_[d,c]
        assert len(np.unique(np.r_[pool,test]))==1567
        keep=np.isnan(x[pool]).mean(0)<.5
        X=SimpleImputer(strategy='median').fit(x[pool][:,keep]).transform(x[:,keep])
        var=X[pool].var(0)>1e-8
        ids=(np.flatnonzero(keep)+1)[var]
        # Map training values to odd integers and unseen values to the intervening even integers.
        # This prevents tiny training gaps from collapsing in float32 threshold comparisons.
        for j in np.flatnonzero(var):
            levels=np.unique(X[pool,j])
            X[:,j]=np.searchsorted(levels,X[:,j],side='left')+np.searchsorted(levels,X[:,j],side='right')
        rows=Parallel(n_jobs=3,verbose=5)(delayed(run)(i,X[:,var],y,pool,test,ids,split) for i in range(20))
        results.extend(sum(rows,[]))
        np.savetxt(split+'_ids.txt',ids,fmt='%d')
    Path('secom.json').write_text(json.dumps(results))
