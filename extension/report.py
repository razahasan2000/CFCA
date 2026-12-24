import pandas as pd
import numpy as np
import json
from pathlib import Path
from scipy.stats import rankdata,spearmanr
import matplotlib.pyplot as plt
df=pd.read_csv('stress.csv')
assert len(df)==480 and not df.duplicated(['family','scenario','rate','seed','rep']).any()
assert (df.g0>=df.g4).all() and (df.g4>=df.g5).all()
summary=df.groupby(['family','scenario','rate']).mean(numeric_only=True)
summary.to_csv('conditions.csv')
print(summary[['rho','g0','g4','g5','active_acc','flip_active']].round(3))
print(df.groupby('family').mean(numeric_only=True).T.round(3))
pairs=df.groupby(['family','scenario','rate','seed']).agg({'rho':'first','g0':'sum','g5':'sum','flip_active':'mean'})
for cutoff in [.8,.9,.95]:
    h=pairs[pairs.rho>=cutoff]
    print('rho threshold',cutoff,len(h),'both missed',sum(h.g5==0),'both missed despite both locally prominent',sum((h.g5==0)&(h.g0==2)))
print('at least one exclusion',((df.rankD<=5)|(df.rankC<=5)).sum())
print('total',df[['g0','g4','g5','null0','null4','null5','burden0','burden4','burden5']].sum())
rng=np.random.default_rng(20261223)
ix=rng.integers(20,size=(10000,20))
out=[]
for first,last in [('g0','g5'),('g4','g5'),('burden0','burden5'),('null0','null5'),('mean','count'),('peak','count'),('q95','count')]:
    z=(df[first]-df[last]).groupby(df.seed).mean().values
    out.append([first,last,z.mean(),*np.quantile(z[ix].mean(1),[.025,.975])])
pd.DataFrame(out,columns=['first','minus','estimate','lower','upper']).to_csv('intervals.csv',index=False)
print(out)
fig,axs=plt.subplots(1,2,figsize=(7,3.35),layout='constrained',sharey=True)
for ax,family in zip(axs,['RF','GB']):
    rows=summary.loc[family]
    for j,k in enumerate(['g0','g4','g5']):
        ax.barh(np.arange(6)+(j-1)*.24,rows[k]*100,height=.22,label=['None','Four','Five'][j],color=['#13635d','#4683ae','#b74c21'][j])
    ax.set(yticks=np.arange(6),yticklabels=[f'{n.title()} {r:.0%}' for n,r in rows.index],xlim=(0,100),xlabel='Recovery (%)',title={'RF':'Random forest','GB':'Gradient boosting'}[family])
    ax.spines[['top','right']].set_visible(False)
axs[0].invert_yaxis()
fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False,title='Number of globally leading features skipped')
fig.get_layout_engine().set(wspace=0.19)
fig.savefig('screening.png',dpi=300)
rows=[]
for name in ['unscaled','secom','repaired']:
    dat=json.loads(Path(name+'.json').read_text())
    for split in ['random','time']:
        for method in sorted({x['method'] for x in dat}):
            sub=[x for x in dat if x['split']==split and x['method']==method]
            assert len(sub)==20
            rho=np.corrcoef([rankdata(x['mean']) for x in sub])[np.triu_indices(20,1)]
            rows.append([name,split,method,sub[0]['features'],sub[0]['positive'],np.mean([x['auc'] for x in sub]),np.mean([x['ap'] for x in sub]),rho.mean(),sum(len(x['D']) for x in sub),sum(len(set(x['D'])&set(x['C'])) for x in sub),max(x['max_error'] for x in sub)])
            if method=='interventional':
                other=[x for x in dat if x['split']==split and x['method']!=method]
                print(split,'reference agreement',np.mean([spearmanr(x['mean'],y['mean']).statistic for x,y in zip(sub,other)]))
tab=pd.DataFrame(rows,columns=['encoding','split','method','p','positives','auc','ap','rho','discovered','confirmed','abs_error'])
print(tab.to_string(index=False))
tab.to_csv('industrial.csv',index=False)
before=json.loads(Path('unscaled.json').read_text())
after=json.loads(Path('repaired.json').read_text())
assert len(before)==40 and len(after)==80
assert before==[x for x in after if x['method']=='tree_path_dependent']
for a,b in zip(before,after[1::2]):
    assert (a['seed'],a['split'],a['auc'],a['ap'])==(b['seed'],b['split'],b['auc'],b['ap'])
    assert b['max_error']<1e-5
print('All original path-based outputs preserved exactly.')
