import numpy as np,pandas as pd,shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from scipy.stats import rankdata
from joblib import Parallel,delayed
def load(ds):
    if ds=='Drive':
        a=np.loadtxt('../data/Sensorless_drive_diagnosis.txt')
        i,j=train_test_split(np.arange(len(a)),train_size=3000,test_size=600,stratify=a[:,-1],random_state=72)
        return a[i,:-1],a[i,-1],a[j,:-1],np.arange(1,49)
    a=np.loadtxt('../data/secom.data')
    y=(np.loadtxt('../data/secom_labels.data',usecols=0)>0).astype(int)
    keep=np.isnan(a[:967]).mean(0)<.5
    x=SimpleImputer(strategy='median').fit(a[:967,keep]).transform(a[:,keep])
    var=x[:967].var(0)>1e-8
    return x[:967,var],y[:967],x[967:,var],(np.flatnonzero(keep)+1)[var]
def run(ds,data,seed):
    x,y,test,ids=data
    rng=np.random.default_rng(seed)
    f=RandomForestClassifier(n_estimators=40,max_depth=7,random_state=seed,class_weight='balanced').fit(x,y)
    obj=shap.TreeExplainer(f)
    z=test[rng.choice(len(test),64,replace=False)]
    p=f.predict_proba(z);orig=obj.shap_values(z)
    sd=x.std(0);med=np.median(x,axis=0)
    target=rng.choice(np.flatnonzero(sd>0))
    corr=np.nan_to_num(abs(np.corrcoef(x,rowvar=False)[target]))
    corr[target]=-1
    partner=corr.argmax()
    gate=rng.choice(np.setdiff1d(np.arange(len(ids)),[target,partner]))
    order=np.argsort(z[:,gate],kind='stable')
    out=[]
    for mode in ['dropout','bias','drift','spike','saturation','pair','conditional']:
        v=z.copy();truth=[target];u=target
        if mode=='dropout':v[:,u]=med[u]
        if mode=='bias':v[:,u]+=2*sd[u]
        if mode=='drift':v[:,u]+=np.linspace(0,3,len(v))*sd[u]
        if mode=='spike':v[rng.choice(len(z),8,replace=False),u]+=5*sd[u]
        if mode=='saturation':v[:,u]=np.minimum(v[:,u],np.quantile(x[:,u],.75))
        if mode=='pair':
            truth.append(partner);v[:,truth]+=2*sd[truth]
        if mode=='conditional':v[order[-16:],u]+=3*sd[u]
        changed=np.any(v!=z,axis=1)
        new=f.predict_proba(v);phi=obj.shap_values(v)
        a=abs(phi).mean(2);diff=abs(phi-orig).mean(2)
        scores={'mean':a.mean(0),'peak':a.max(0),'q95':np.quantile(a,.95,axis=0),
                'count':(rankdata(-a,axis=1)<=3).sum(0),'paired':diff.mean(0),
                'random':rng.random(len(ids)),'input':(abs(v-z)/sd).mean(0)}
        allow=rankdata(-scores['mean'])>(15 if ds=='Drive' else len(ids)//3)
        scores['cfca']=np.where(allow,scores['count'],-1)
        # Unpaired mean shift baseline uses only the training reference.
        scores['shift']=abs(v.mean(0)-x.mean(0))/sd
        tie=rng.random(len(ids))
        for method,score in scores.items():
            r=np.argsort(np.lexsort((tie,-score)))[truth]+1
            hits=(r<=3).sum();prec=hits/3;rec=hits/len(r)
            ndcg=np.sum((r<=3)/np.log2(r+1))/np.sum(1/np.log2(np.arange(len(r))+2))
            out.append([ds,seed,mode,method,ids[u],ids[partner] if mode=='pair' else -1,
              changed.sum(),(new.argmax(1)!=p.argmax(1)).mean(),abs(new-p).sum(1).mean()/2,
              prec,rec,2*hits/(3+len(r)),1-prec,1/r.min(),ndcg])
    return out
if __name__=='__main__':
    rows=[]
    for ds in ['Drive','SECOM']:
        data=load(ds)
        jobs=Parallel(n_jobs=4,verbose=5)(delayed(run)(ds,data,s) for s in range(700,720))
        rows+=sum(jobs,[])
    pd.DataFrame(rows,columns='dataset seed mode method target second changed flips tv precision recall f1 fdp rr ndcg'.split()).to_csv('faults.csv',index=False)
