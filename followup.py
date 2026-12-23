"""Exploratory follow-up, fresh seeds. Exactly two review slots per method."""
import json
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from audit import scores, screen


def compare(seed, rate):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(4000,12))
    x[:,0] = rng.random(len(x)) < rate
    y = np.where(x[:,0],x[:,5],x[:,1:5].sum(1)) > 0
    f = RandomForestClassifier(n_estimators=48,max_depth=8,random_state=seed)
    f.fit(x[:2800],y[:2800])
    a,b = scores(f,x[2800:3400]),scores(f,x[3400:])
    avg = a.mean(0)
    hits = (rankdata(-a,axis=1)<=3).sum(0)
    residual = rankdata(-avg)>4
    out = dict(seed=seed,rate=rate)
    for g in (4,5):
        both = screen(a,g,3,3)&screen(b,g,3,3)
        out[str(g)] = [int(both[5]),int(both[0]),int(both[6:].sum())]
    for name,score in [('mean',avg),('peak',a.max(0)),('hits',hits)]:
        # Descending mean breaks ties, then column order.
        selected = np.lexsort((-avg,-score,~residual))[:2]
        assert residual[selected].all()
        out[name] = [int(5 in selected),int(0 in selected),int((selected>=6).sum())]
    return out


if __name__=='__main__':
    rates = [0,.02,.05,.1,.2]
    rows = Parallel(n_jobs=4)(delayed(compare)(s,r) for r in rates for s in range(100,120))
    summary = {r:{n:np.sum([x[n] for x in rows if x['rate']==r],axis=0).tolist()
                  for n in ['4','5','mean','peak','hits']} for r in rates}
    print(summary)
    with open('followup.json','w') as f:
        json.dump(dict(summary=summary,fits=rows),f)
