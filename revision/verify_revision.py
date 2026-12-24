import pandas as pd
z=pd.read_csv('profiles.csv').query('target==1')
assert len(z)==408*9
assert len(z.query('n==10'))==333*9
assert (100*z.groupby('method').flips.mean()[['cfca','count']]).round(2).tolist()==[1.49,30.62]
assert (100*z.query('n==10').groupby('method').flips.mean()[['cfca','count','random']]).round(2).tolist()==[1.59,31.41,2.54]
s=pd.read_csv('strata.csv')
assert s.query('method=="cfca"').groupby('others').loss.count().tolist()==[2,18,18,17]
c=pd.read_csv('cluster_results.csv')
assert len(c)==480 and c.cluster.eq(0).all()
assert c[['mean','peak','count','q95']].sum().tolist()==[0,1,1,8]
print('Verified')
