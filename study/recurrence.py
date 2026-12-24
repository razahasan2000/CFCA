"""Original CFCA rule on two disjoint sets of unseen hydraulic condition profiles."""
from rig import d,x,group,names,GroupKFold,RandomForestClassifier,np,pd,shap,rankdata,Parallel,delayed

def screen(a,g):
    return (rankdata(-a.mean(0))>g)&((rankdata(-a,axis=1)<=3).sum(0)>=3)
def check(task,fold,tr,te):
    y=(d.iloc[:,task].values!=[100,100,0,130][task]).astype(int)
    f=RandomForestClassifier(n_estimators=80,max_depth=8,class_weight='balanced',random_state=fold).fit(x[tr],y[tr])
    obj=shap.TreeExplainer(f)
    phi=obj.shap_values(x[te])[:,:,1]
    a=abs(phi.reshape(-1,14,4).sum(2))
    i,j=next(GroupKFold(2).split(a,groups=group[te]))
    assert not set(group[te[i]]) & set(group[te[j]])
    out=[]
    for g in (0,4,5):
        u,v=screen(a[i],g),screen(a[j],g)
        out.append([d.columns[task],fold,g,len(i),len(j),u.sum(),v.sum(),(u&v).sum(),
                    (u&v).sum()/max(1,(u|v).sum()),' '.join(np.array(names)[u&v])])
    return out
if __name__=='__main__':
    blocks=Parallel(n_jobs=4)(delayed(check)(k,i,tr,te) for i,(tr,te) in enumerate(GroupKFold(5).split(x,groups=group)) for k in range(4))
    df=pd.DataFrame(sum(blocks,[]),columns='task fold g nD nC D C both jaccard recurring'.split())
    df.to_csv('recurrence.csv',index=False)
    print(df.groupby('g')[['D','C','both','jaccard']].mean())
