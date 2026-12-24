from pathlib import Path
import json
import pandas as pd
import numpy as np

s=pd.read_csv('stress.csv')
assert len(s)==480 and s.seed.nunique()==20
assert list(s[['g0','g4','g5']].sum())==[367,358,48]
assert list(s[['burden0','burden4','burden5']].sum())==[3127,1203,760]
h=s.groupby(['seed','scenario','family','rate']).agg({'rho':'first','g5':'sum','g0':'sum'})
assert len(h)==240
h=h[h.rho>=.9]
assert (len(h),sum(h.g5==0),sum((h.g5==0)&(h.g0==2)))==(73,62,55)
r=pd.read_csv('residuals.csv')
assert len(r)==40 and r.old_failures.sum()==7946 and r.new_failures.sum()==0
assert r.new_max.max()<1.12e-8
raw=json.loads(Path('repaired.json').read_text())
for row in raw[1::2]:
    matched=r[(r.seed==row['seed'])&(r.split==row['split'])]
    assert len(matched)==1 and np.isclose(row['max_error'],matched.new_max.iloc[0],atol=1e-12)
t=pd.read_csv('industrial.csv')
assert list(t[t.encoding=='repaired'].confirmed)==[21,1,16,0]
assert list(t[t.encoding=='repaired'].discovered)==[86,3,71,0]
print('Published totals and reconstruction checks passed.')
