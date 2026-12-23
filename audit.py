"""Revised CFCA audit. Run from the repository root."""
import json
from pathlib import Path
import numpy as np
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from scipy.stats import rankdata, spearmanr
from joblib import Parallel, delayed


def scores(model, x):
    # Path-dependent TreeSHAP for the predicted class probability.
    v = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
    a = v.shap_values(x, check_additivity=True)
    pr = model.predict_proba(x)
    np.testing.assert_allclose(a.sum(1) + v.expected_value, pr, atol=1e-6)
    return abs(a[np.arange(len(x)), :, pr.argmax(1)])


def screen(a, g, k, m):
    global_rank = rankdata(-a.mean(0), method="average")
    hits = rankdata(-a, axis=1, method="average") <= k
    return (global_rank > g) & (hits.sum(0) >= m)


def drive_fit(seed, X, y, train, disc, conf):
    rng = np.random.default_rng(seed)
    ix = rng.choice(train, len(train), replace=True)
    f = RandomForestClassifier(n_estimators=64, max_depth=10, random_state=seed)
    f.fit(X[ix], y[ix])
    a, b = (scores(f, X[j]) for j in (disc, conf))
    p = permutation_importance(f, X[disc], y[disc], n_repeats=5, random_state=seed)
    out = dict(seed=seed, accuracy=f.score(X[conf], y[conf]),
               shap=a.mean(0).tolist(), pfi=p.importances_mean.tolist(),
               pfi1=p.importances[:, 0].tolist())
    for g, k, m in [(15,3,1),(15,3,3),(15,3,5),(10,3,3),(20,3,3),(15,1,3),(15,5,3)]:
        for label, values in [('D',a), ('C',b)]:
            out[f'{g}-{k}-{m}{label}'] = (np.where(screen(values,g,k,m))[0]+1).tolist()
    return out


def summarize(rows):
    out = {}
    for name in ['shap','pfi','pfi1']:
        r = np.array([rankdata(-np.asarray(row[name])) for row in rows])
        corr = np.corrcoef(r)[np.triu_indices(len(r),1)]
        out[name] = [corr.mean(), *np.quantile(corr,[.1,.9])]
    out['accuracy'] = np.mean([r['accuracy'] for r in rows])
    out['agreement'] = np.mean([spearmanr(r['shap'],r['pfi']).statistic for r in rows])
    for key in rows[0]:
        if key.endswith('D'):
            d = [set(r[key]) for r in rows]
            c = [set(r[key[:-1]+'C']) for r in rows]
            both = [x & y for x,y in zip(d,c)]
            out[key[:-1]] = [sum(map(len,d)),sum(map(len,both)),
                             {str(i):sum(i in s for s in both) for i in sorted(set.union(*both))}]
    return out


if __name__ == '__main__':
    data = np.loadtxt('data/Sensorless_drive_diagnosis.txt')
    assert data.shape == (58509,49) and np.isfinite(data).all()
    X, y = data[:,:48], data[:,48]
    pool, audit = train_test_split(np.arange(len(y)), test_size=1200, stratify=y, random_state=42)
    train, _ = train_test_split(pool, train_size=6000, stratify=y[pool], random_state=43)
    disc, conf = train_test_split(audit, test_size=600, stratify=y[audit], random_state=44)
    assert len(set(np.r_[train,disc,conf])) == 7200
    rows = Parallel(n_jobs=4, verbose=5)(delayed(drive_fit)(s,X,y,train,disc,conf) for s in range(20))
    result = summarize(rows)
    print(result)
    Path('drive_audit.json').write_text(json.dumps(dict(summary=result, fits=rows),indent=1))
