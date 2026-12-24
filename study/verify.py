import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,balanced_accuracy_score,matthews_corrcoef
f=pd.read_csv('folds.csv')
p=pd.read_csv('probabilities.csv')
for _,r in f.iterrows():
    z=p[(p.window==r.window)&(p.model==r.model)&(p['index']>=r.end)&(p['index']<r.end+200)]
    y=z.label;v=z.probability
    assert len(z)==z['index'].nunique()==200 and y.sum()==r.events
    np.testing.assert_allclose([r.auc,r.ap,r.ba,r.mcc,r.brier,r.calibrated],
        [roc_auc_score(y,v),average_precision_score(y,v),balanced_accuracy_score(y,v>=.5),matthews_corrcoef(y,v>=.5),
         brier_score_loss(y,v),brier_score_loss(y,z.calibrated)],atol=1e-10)
assert list(f[(f.window=='expand')&(f.model=='Cat')].events)==[6,9,4,20,4]
assert np.isclose(f[(f.window=='expand')&(f.model=='Cat')].auc.mean(),.63680217136)
r=pd.read_csv('recurrence.csv')
assert list(r.groupby('g').both.sum())==[135,44,35]
s=pd.read_csv('faults.csv')
assert len(s)==2520 and len(s.drop_duplicates(['dataset','seed','mode']))==280
assert s[s.dataset=='SECOM'].flips.max()==0
assert s[s.method=='input'].recall.min()==1
np.testing.assert_allclose(s[s.method=='paired'].groupby('dataset').recall.mean(),[.982142857,.710714286])
assert len(pd.read_csv('cycles.csv').iloc[:,:4].drop_duplicates())==144
assert (pd.read_csv('replacement.csv').top3.str.split().str.len()==3).all()
print('Verified all 80 temporal evaluations, operating profiles, budgets and injection totals.')
