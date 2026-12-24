import pandas as pd,numpy as np
from scipy.stats import wilcoxon
import matplotlib.pyplot as plt
rng=np.random.default_rng(312)
a=pd.read_csv('folds.csv')
f=pd.read_csv('faults.csv')
r=pd.read_csv('replacement.csv')
q=pd.read_csv('rig.csv')
assert len(a)==80 and len(f)==2520 and len(r)==180 and len(q)==20
assert f.changed.min()>0
assert pd.read_csv('probabilities.csv').shape[0]==16000
assert (q.groupby('task').n.sum()==2205).all()
def save(z,name):
    print(z.round(4).to_string())
    z.to_csv(name+'.csv')
save(a.groupby(['window','model'])[['auc','ap','ba','mcc','brier','calibrated']].mean(),'time_summary')
save(q.groupby('task')[['auc','ap','ba']].mean(),'rig_summary')
save(r.groupby('method')[['delta','auc_loss','flips']].mean(),'reliance')
save(f.groupby(['dataset','method'])[['precision','recall','f1','fdp','rr','ndcg']].mean(),'localization')
f.groupby(['dataset','mode','method']).mean(numeric_only=True).to_csv('fault_modes.csv')
# Pair within the seed, averaging the seven injections first.
rows=[]
for ds,z in f.groupby('dataset'):
    x=z.pivot_table(index='seed',columns='method',values='recall')
    idx=rng.integers(20,size=(10000,20))
    for key in x:
        if key=='cfca':continue
        diff=(x[key]-x.cfca).values
        p=wilcoxon(np.round(diff,10),method='auto').pvalue if np.any(diff) else 1
        rows.append([ds,key,diff.mean(),*np.quantile(diff[idx].mean(1),[.025,.975]),p])
tab=pd.DataFrame(rows,columns='data comparator effect low high p'.split()).sort_values('p')
tab['holm']=np.minimum(1,np.maximum.accumulate(tab.p*np.arange(len(tab),0,-1)))
save(tab,'contrasts')
fig,ax=plt.subplots(1,2,figsize=(8,3.4),layout='constrained')
m=a[a.window=='expand'].pivot(index='model',columns='end',values='auc').loc[['RF_all','RF','BRF','Elastic','Cat','LGBM','XGB']]
print(m.round(3))
ax[0].imshow(m,cmap='RdBu',vmin=.1,vmax=.9,aspect='auto')
for i,row in enumerate(m.values):
    for j,v in enumerate(row):ax[0].text(j,i,f'{v:.2f}',ha='center',va='center',color='white' if abs(v-.5)>.24 else 'black')
ax[0].set(xticks=range(5),xticklabels=['1','2','3','4','5'],yticks=range(7),yticklabels=['All RF','RF','BRF','Elastic','Cat','LGBM','XGB'],xlabel='Test period',title='A   Expanding-window AUROC')
g=a[(a.model=='Cat')&(a.window=='expand')]
ax[1].bar(range(5),g.events,color='#28716e')
ax[1].set(xticks=range(5),xticklabels=range(1,6),xlabel='Test period',title='B   Failures per 200 rows',yticks=range(0,21,5))
ax[1].spines[['top','right']].set_visible(False)
fig.savefig('periods.png',dpi=320)
