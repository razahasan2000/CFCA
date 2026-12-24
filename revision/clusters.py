from stress import *
from sklearn.cluster import KMeans
def clustered(model,x,family):
    z=shap.TreeExplainer(model,feature_perturbation='tree_path_dependent').shap_values(x[:600])
    z=z[:,:,1] if family=='RF' else z
    labels=KMeans(2,n_init=10,random_state=42).fit_predict(z)
    a=abs(z)
    score=np.max([a[labels==k].mean(0) for k in range(2)],axis=0)
    return int(5 in np.lexsort((-a.mean(0),-score))[:2])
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
        out.append(dict(seed=seed,rate=rate,scenario=scenario,family=family,rep=rep,cluster=clustered(f,x[2800:],family)))
    return out
if __name__=='__main__':
    df=pd.read_csv('stress.csv')
    keys=['seed','rate','scenario','family']
    blocks=Parallel(n_jobs=4)(delayed(one)(*v) for v in df[keys].drop_duplicates().values)
    res=df.merge(pd.DataFrame(sum(blocks,[])),on=keys+['rep'],validate='one_to_one')
    assert len(res)==480
    res.to_csv('cluster_results.csv',index=False)
    print(res.groupby('rate')[['mean','peak','q95','count','cluster']].sum())
