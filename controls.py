"""Planted conditional dependence, negative controls and redundant inputs."""
import json
import numpy as np
from audit import scores, screen
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from joblib import Parallel, delayed


def simulate(seed, rate):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(4000,12))
    x[:,0] = rng.random(len(x)) < rate
    y = np.where(x[:,0],x[:,5],x[:,1:5].sum(1)) > 0
    f = RandomForestClassifier(n_estimators=48,max_depth=8,random_state=seed)
    f.fit(x[:2800],y[:2800])
    a = scores(f,x[2800:3400])
    b = scores(f,x[3400:])
    mask = x[3400:,0].astype(bool)
    res = dict(seed=seed,rate=rate,accuracy=f.score(x[3400:],y[3400:]),
               conditional=f.score(x[3400:][mask],y[3400:][mask]) if mask.any() else None)
    d = screen(a,5,3,3)
    both = d & screen(b,5,3,3)
    for name,z in [('single',d),('repeat',both),('strict',screen(a,5,1,3)&screen(b,5,1,3)),
                   ('mean',rankdata(-a.mean(0))<=5),('peak',rankdata(-a.max(0))<=5)]:
        res[name] = [int(z[5]),int(z[6:].sum()),int(z.sum())]
    return res


if __name__ == '__main__':
    rates = [0,.02,.05,.1,.2]
    rows = Parallel(n_jobs=4)(delayed(simulate)(s,r) for r in rates for s in range(20))
    summary = {}
    for r in rates:
        sub = [x for x in rows if x['rate']==r]
        summary[r] = {n:np.sum([x[n] for x in sub],axis=0).tolist()
                      for n in ['single','repeat','strict','mean','peak']}
        summary[r]['accuracy'] = np.mean([x['accuracy'] for x in sub])
        if r:
            summary[r]['conditional'] = np.mean([x['conditional'] for x in sub])
    print(summary)
    with open('controls.json','w') as f:
        json.dump(dict(summary=summary,fits=rows),f)
