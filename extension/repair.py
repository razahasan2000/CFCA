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


def equivalent_forest(f, X):
    """Represent every split exactly by an integer bin and half-integer boundary."""
    from copy import deepcopy
    proxy=deepcopy(f)
    used={}
    for tree in f.estimators_:
        t=tree.tree_
        for j,v in zip(t.feature,t.threshold):
            if j>=0:
                used.setdefault(j,set()).add(v)
    levels={j:np.array(sorted(vals)) for j,vals in used.items()}
    Z=np.zeros(X.shape,dtype=np.float32)
    for j,values in levels.items():
        z=X[:,j].astype(np.float32).astype(np.float64)
        Z[:,j]=np.searchsorted(values,z,side='left')
        assert len(values)<2**22
    for tree in proxy.estimators_:
        t=tree.tree_
        for i,j in enumerate(t.feature):
            if j>=0:
                t.threshold[i]=np.searchsorted(levels[j],t.threshold[i])+0.5
    np.testing.assert_array_equal(f.apply(X),proxy.apply(Z))
    np.testing.assert_array_equal(f.predict_proba(X),proxy.predict_proba(Z))
    return proxy,Z


def run(seed,X,y,pool,test,ids,split):
    sample=np.random.default_rng(seed).choice(pool,len(pool))
    f=RandomForestClassifier(n_estimators=100,max_depth=8,class_weight='balanced',random_state=seed)
    f.fit(X[sample],y[sample])
    pr=f.predict_proba(X[test])
    proxy,Z=equivalent_forest(f,X)
    rows=[]
    for method in ('tree_path_dependent','interventional'):
        bg=None if method=='tree_path_dependent' else Z[np.random.default_rng(2026).choice(pool,32,replace=False)]
        obj=shap.TreeExplainer(f if bg is None else proxy,data=bg,feature_perturbation=method)
        z=obj.shap_values((X if bg is None else Z)[test],check_additivity=True)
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
        rows=Parallel(n_jobs=3,verbose=5)(delayed(run)(i,X[:,var],y,pool,test,ids,split) for i in range(20))
        results.extend(sum(rows,[]))
        np.savetxt("repaired_"+split+'_ids.txt',ids,fmt='%d')
    Path('repaired.json').write_text(json.dumps(results))
