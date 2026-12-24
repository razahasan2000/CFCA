import zipfile, numpy as np, pandas as pd
from pathlib import Path
from urllib.request import urlretrieve
if not Path('hydraulic.zip').exists():
    urlretrieve('https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip','hydraulic.zip')
with zipfile.ZipFile('hydraulic.zip') as z:
    y=np.loadtxt(z.open('profile.txt'),dtype=int)
    assert y.shape==(2205,5)
    print(np.unique(y[:,:4],axis=0).shape)
    out=pd.DataFrame(y,columns=['cooler','valve','pump','accumulator','unstable'])
    for name in sorted(n[:-4] for n in z.namelist() if n.startswith(('PS','EPS','TS','FS','VS'))):
        x=pd.read_csv(z.open(name+'.txt'),sep='\t',header=None).to_numpy(dtype=float)
        print(name,x.shape)
        for stat,fn in [('mean',np.mean),('sd',np.std),('min',np.min),('max',np.max)]:
            out[name+'_'+stat]=fn(x,axis=1)
    assert out.shape==(2205,61) and not out.isna().any().any()
    out.to_csv('cycles.csv',index=False)
