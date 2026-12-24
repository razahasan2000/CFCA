"""Run from the extension directory. All data generated in memory."""
import numpy as np
import pandas as pd
import shap
from joblib import Parallel, delayed
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier


def attr(model, x, family):
    obj = shap.TreeExplainer(model,feature_perturbation='tree_path_dependent')
    z = obj.shap_values(x)
    target = model.predict_proba(x) if family=='RF' else model.decision_function(x)
    np.testing.assert_allclose(z.sum(1)+obj.expected_value,target,atol=1e-6)
    return abs(z[:,:,1] if family=='RF' else z)


def screen(a, g):
    return (rankdata(-a.mean(0))>g)&((rankdata(-a,axis=1)<=3).sum(0)>=3)


def one(seed,rate,scenario,family):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(4000,12))
    gate = rng.random(len(x)) < rate
    x[:,0] = gate
    y = np.where(gate,x[:,5],x[:,1:5].sum(1))>0
    flip = rng.random(len(x))<.1
    if scenario=='noise':
        y ^= flip
    if scenario=='proxy':
        x[:,6] = .9*x[:,5]+np.sqrt(.19)*x[:,6]
    # Matched rows across all conditions. Two outer bootstrap draws per seed.
    out, means = [], []
    for rep in range(2):
        ix = rng.integers(2800,size=2800)
        rs = seed*2+rep
        f = (RandomForestClassifier(n_estimators=48,max_depth=8,random_state=rs)
             if family=='RF' else GradientBoostingClassifier(n_estimators=48,max_depth=3,random_state=rs))
        f.fit(x[ix],y[ix])
        a,b = np.split(attr(f,x[2800:],family),2)
        means.append(a.mean(0))
        active=gate[3400:]
        assert active.any()
        pred=f.predict(x[3400:])
        swap=x[3400:].copy()
        swap[:,5]*=-1
        changed=pred!=f.predict(swap)
        row=dict(seed=seed,rate=rate,scenario=scenario,family=family,rep=rep,
                 acc=(pred==y[3400:]).mean(),active_acc=(pred[active]==y[3400:][active]).mean(),
                 flip_active=changed[active].mean(),flip_other=changed[~active].mean(),
                 rankD=rankdata(-a.mean(0))[5],rankC=rankdata(-b.mean(0))[5])
        for g in (0,4,5):
            both=screen(a,g)&screen(b,g)
            row.update({f'g{g}':int(both[5]),f'gate{g}':int(both[0]),f'burden{g}':both.sum(),
                        f'null{g}':both[7:].sum(),f'x7_{g}':int(both[6])})
        for name,v in [('mean',a.mean(0)),('peak',a.max(0)),('q95',np.quantile(a,.95,axis=0)),
                       ('count',(rankdata(-a,axis=1)<=3).sum(0))]:
            sel=np.lexsort((-a.mean(0),-v))[:2]
            row[name]=int(5 in sel)
            row[name+'_gate']=int(0 in sel)
        out.append(row)
    for row in out:
        row['rho']=spearmanr(*means).statistic
    return out


if __name__=='__main__':
    blocks=Parallel(n_jobs=5,verbose=5)(delayed(one)(s,r,c,f) for s in range(300,320)
            for r in (.05,.2) for c in ('clean','noise','proxy') for f in ('RF','GB'))
    df=pd.DataFrame(sum(blocks,[]))
    assert len(df)==480 and not df.isna().any().any()
    df.to_csv('stress.csv',index=False)
