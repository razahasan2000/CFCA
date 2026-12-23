"""SECOM replication with preprocessing fitted on the training pool only."""
from audit import scores, screen
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from joblib import Parallel, delayed
from scipy.stats import rankdata
import json


def fit(seed, X, y, pool, d, c, ids):
    sub = np.random.default_rng(seed).choice(pool,len(pool))
    f = RandomForestClassifier(n_estimators=100,max_depth=8,class_weight='balanced',random_state=seed)
    f.fit(X[sub],y[sub])
    prob = f.predict_proba(X[c])[:,1]
    a,b = scores(f,X[d]),scores(f,X[c])
    out = dict(seed=seed,ap=average_precision_score(y[c],prob),auc=roc_auc_score(y[c],prob),
               mean=a.mean(0).tolist())
    for m in (1,3,5):
        for name,vals in [('D',a),('C',b)]:
            out[name+str(m)] = ids[screen(vals,len(ids)//3,3,m)].tolist()
    return out


if __name__ == '__main__':
    X = np.loadtxt('data/secom.data')
    y = (np.loadtxt('data/secom_labels.data',usecols=0)>0).astype(int)
    assert X.shape == (1567,590) and y.sum()==104
    pool,test = train_test_split(np.arange(len(y)),test_size=600,stratify=y,random_state=42)
    d,c = train_test_split(test,test_size=300,stratify=y[test],random_state=44)
    keep = np.isnan(X[pool]).mean(0)<.5
    X = SimpleImputer(strategy='median').fit(X[pool][:,keep]).transform(X[:,keep])
    var = X[pool].var(0)>1e-8
    ids = (np.flatnonzero(keep)+1)[var]
    rows = Parallel(n_jobs=3)(delayed(fit)(s,X[:,var],y,pool,d,c,ids) for s in range(20))
    cor = np.corrcoef([rankdata(r['mean']) for r in rows])[np.triu_indices(20,1)]
    summary = dict(features=len(ids), positives=int(y[c].sum()), stability=[cor.mean(),*np.quantile(cor,[.1,.9])],
                   ap=np.mean([r['ap'] for r in rows]),auc=np.mean([r['auc'] for r in rows]))
    for m in '135':
        hits = [set(r['D'+m]) & set(r['C'+m]) for r in rows]
        summary[m] = [sum(len(r['D'+m]) for r in rows),sum(map(len,hits)),
                      max([sum(i in h for h in hits) for i in ids])]
    print(summary)
    with open('secom_audit.json','w') as f:
        json.dump(dict(summary=summary,ids=ids.tolist(),fits=rows),f)
