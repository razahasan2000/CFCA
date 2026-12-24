import numpy as np,pandas as pd,shap
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score,average_precision_score,balanced_accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed
from scipy.stats import rankdata
d=pd.read_csv('cycles.csv')
x=d.iloc[:,5:].values
names=[c.split('_')[0] for c in d.columns[5::4]]
group=np.unique(d.iloc[:,:4].values,axis=0,return_inverse=True)[1].ravel()
def run(task,fold,tr,te):
    assert not set(group[tr])&set(group[te])
    y=(d.iloc[:,task].values!=[100,100,0,130][task]).astype(int)
    rng=np.random.default_rng(900+fold)
    f=RandomForestClassifier(n_estimators=80,max_depth=8,class_weight='balanced',random_state=fold).fit(x[tr],y[tr])
    pr=lambda v:f.predict_proba(v)[:,1]
    v=x[te];p=pr(v)
    stats=[d.columns[task],fold,len(te),y[te].sum(),roc_auc_score(y[te],p),average_precision_score(y[te],p),balanced_accuracy_score(y[te],p>=.5)]
    # Attribution rankings on training-side cycles only. Independent held-out replacement test.
    ids=rng.choice(tr,size=256,replace=False)
    z=x[ids];obj=shap.TreeExplainer(f)
    phi=obj.shap_values(z)[:,:,1]
    a=np.abs(phi.reshape(-1,14,4).sum(2))
    inter=obj.shap_interaction_values(z)[:,:,:,1]
    np.testing.assert_allclose(inter.sum(2),phi,atol=1e-6)
    inter=inter.reshape(-1,14,4,14,4).sum((2,4))
    inter[:,np.arange(14),np.arange(14)]=0
    scores=dict(mean=a.mean(0),peak=a.max(0),q95=np.quantile(a,.95,axis=0),
                count=(rankdata(-a,axis=1)<=3).sum(0),interaction=abs(inter).sum(2).mean(0),random=rng.random(14))
    base=roc_auc_score(y[ids],pr(z)); scaled=StandardScaler().fit_transform(z)
    pf=[];cp=[]
    for k in range(14):
        sl=slice(k*4,k*4+4);w=np.delete(scaled,np.s_[sl],axis=1)
        nn=NearestNeighbors(n_neighbors=10).fit(w).kneighbors(return_distance=False)
        for dest in [pf,cp]:
            dif=[]
            for j in range(3):
                perm=rng.permutation(len(z)) if dest is pf else nn[np.arange(len(z)),rng.integers(10,size=len(z))]
                q=z.copy();q[:,sl]=z[perm,sl]
                dif.append(base-roc_auc_score(y[ids],pr(q)))
            dest.append(np.mean(dif))
    # Budgeted CFCA extension: exclude four leading sensors, rank by local frequency.
    eligible=rankdata(-scores['mean'])>4
    scores['cfca']=np.where(eligible,scores['count'],-1)
    scores.update(pfi=np.array(pf),conditional=np.array(cp))
    donors=[rng.permutation(len(v)) for _ in range(10)]
    rows=[]
    for key,val in scores.items():
        top=np.lexsort((-a.mean(0),-val))[:3]
        cols=np.concatenate([np.arange(4*k,4*k+4) for k in top])
        changes=[]
        for perm in donors:
            q=v.copy();q[:,cols]=v[perm][:,cols];new=pr(q)
            changes.append([np.mean(abs(p-new)),stats[4]-roc_auc_score(y[te],new),np.mean((p>=.5)!=(new>=.5))])
        rows.append([*stats[:2],key,' '.join(names[i] for i in top),*np.mean(changes,axis=0)])
    return stats,rows
if __name__=='__main__':
    result=Parallel(n_jobs=4,verbose=5)(delayed(run)(k,i,tr,te) for i,(tr,te) in enumerate(GroupKFold(5).split(x,groups=group)) for k in range(4))
    pd.DataFrame([r[0] for r in result],columns='task fold n positives auc ap ba'.split()).to_csv('rig.csv',index=False)
    pd.DataFrame(sum([r[1] for r in result],[]),columns='task fold method top3 delta auc_loss flips'.split()).to_csv('replacement.csv',index=False)
