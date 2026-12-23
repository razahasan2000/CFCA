"""Plot stored results and resample complete simulation seeds across rates."""
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import rankdata

def read(name):
    return json.load(open(name+'.json'))['fits']

d, s, f = map(read,['drive_audit','secom_audit','followup'])
fig,ax=plt.subplots(figsize=(7,2.6),layout='constrained')
for i,(r,n) in enumerate([(s,'mean'),(d,'pfi1'),(d,'pfi'),(d,'shap')]):
    a=np.corrcoef([rankdata(x[n]) for x in r])[np.triu_indices(20,1)]
    ax.plot(np.quantile(a,[.1,.9]),[i,i],lw=4,color='#97bbc7')
    ax.scatter(a.mean(),i,color='#104660',zorder=4)
    ax.text(np.quantile(a,.9)+.02,i,f'{a.mean():.3f}',va='center')
ax.set_yticks(range(4),['SECOM · SHAP','Drive · PFI (1)','Drive · PFI (5)','Drive · SHAP'])
ax.set(xlim=(0,1.12),ylim=(-.55,3.55),xlabel='Pairwise Spearman correlation',xticks=np.arange(0,1.1,.2))
ax.spines[['top','right','left']].set_visible(False)
fig.savefig('stability.png',dpi=300)
rates=[.02,.05,.1,.2]
fig,axes=plt.subplots(1,2,figsize=(7,3),layout='constrained',sharey=True)
for j,ax in enumerate(axes):
    for key,label,color,marker in [('4','Exclude four','#00655f','o'),('5','Exclude five','#ad461d','x')]:
        counts=[sum(x[key][j] for x in f if x['rate']==r) for r in rates]
        ax.plot(range(4),counts,marker=marker,label=label,color=color)
    ax.set(xticks=range(4),xticklabels=['2%','5%','10%','20%'],xlabel='Gate probability',title=['Conditional feature','Gate'][j])
    ax.spines[['top','right']].set_visible(False)
axes[0].set_ylabel('Recoveries per 20 fits')
axes[0].legend(frameon=False,loc='center right',fontsize=9)
fig.savefig('cutoff.png',dpi=300)
rng=np.random.default_rng(2026)
idx=rng.integers(20,size=(10000,20))
for left,right in [('4','5'),('hits','mean'),('hits','peak')]:
    for j in [0,1]:
        diff=np.array([np.mean([x[left][j]-x[right][j] for x in f if x['rate'] and x['seed']==seed])
                       for seed in range(100,120)])
        print(left,right,j,diff.mean(),np.quantile(diff[idx].mean(1),[.025,.975]))
