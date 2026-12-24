import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier
d=pd.read_csv('cycles.csv')
x=d.iloc[:,5:].values
names=[c.split('_')[0] for c in d.columns[5::4]]
group=np.unique(d.iloc[:,:4].values,axis=0,return_inverse=True)[1].ravel()
bad=d.iloc[:,:4].values!=[100,100,0,130]
sel=pd.read_csv('replacement.csv')
rows=[]
profiles=[]
for task in range(4):
 y=bad[:,task].astype(int)
 other=bad.sum(1)-y
 for fold,(tr,te) in enumerate(GroupKFold(5).split(x,groups=group)):
    f=RandomForestClassifier(n_estimators=80,max_depth=8,class_weight='balanced',random_state=fold).fit(x[tr],y[tr])
    v=x[te];p=f.predict_proba(v)[:,1]
    rng=np.random.default_rng(900+fold)
    rng.choice(tr,size=256,replace=False);rng.random(14)
    for i in range(14):
        for j in range(3):rng.permutation(256)
        for j in range(3):rng.integers(10,size=256)
    donors=[rng.permutation(len(v)) for _ in range(10)]
    for r in sel[(sel.task==d.columns[task])&(sel.fold==fold)].itertuples():
        cols=[4*names.index(s)+k for s in r.top3.split() for k in range(4)]
        changes=[]
        for perm in donors:
            q=v.copy();q[:,cols]=v[perm][:,cols];new=f.predict_proba(q)[:,1]
            changes.append(new)
        a=np.array(changes)
        flip=((a>=.5)!=(p>=.5)).mean(0)
        np.testing.assert_allclose(flip.mean(),r.flips,atol=1e-10)
        for h in np.unique(group[te]):
            m=group[te]==h
            profiles.append([r.task,fold,r.method,*d.iloc[te[m][0],:4].tolist(),int(y[te][m][0]),m.sum(),flip[m].mean(),abs(a[:,m]-p[m]).mean()])
        for n in range(4):
            mask=other[te]==n
            if not mask.any():continue
            yt=y[te][mask]
            loss=roc_auc_score(yt,p[mask])-np.mean([roc_auc_score(yt,z[mask]) for z in a]) if len(set(yt))==2 else np.nan
            rows.append([r.task,fold,r.method,n,len(yt),yt.sum(),loss,flip[mask].mean(),flip[mask & bad[te,task]].mean() if yt.sum() else np.nan])
df=pd.DataFrame(rows,columns='task fold method others n positives loss flips positive_flips'.split())
df.to_csv('strata.csv',index=False)
print(df.groupby(['others','method']).agg({'loss':['count','mean'],'flips':'mean','positive_flips':'mean'}).round(4))
z=pd.DataFrame(profiles,columns=['task','fold','method',*d.columns[:4],'target','n','flips','delta'])
assert len(z)==144*4*9
z.to_csv('profiles.csv',index=False)
print(z.query('target==1 and n==10').groupby('method').flips.agg(['size','mean']))
