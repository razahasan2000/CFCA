"""Check input identities, saved estimates, rank ties and a redundancy counterexample."""
import hashlib
import json
from pathlib import Path
import numpy as np
from audit import screen, summarize, scores
from sklearn.tree import DecisionTreeClassifier
from scipy.stats import rankdata

for filename, expected in zip(['Sensorless_drive_diagnosis.txt','secom.data','secom_labels.data'],
        ['9101c388dfa5ccd3bfbec96c00efe2b1d7c36f32','69fbabe279b3a1a04a51cfa3d8382078cab50c45','3465abe5f7975bcc61d040e75860160873feb0bf']):
    b = (Path('data')/filename).read_bytes()
    assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==expected

assert not screen(np.ones((6,4)),1,1,1).any()
assert screen(np.array([[9,0],[9,0],[0,8]]),1,1,1).tolist()==[False,True]
x = np.array([[0,0],[1,1]]*100)
y = x[:,0]
tree = DecisionTreeClassifier(max_depth=1,random_state=0).fit(x,y)
used = tree.tree_.feature[0]
assert np.allclose(scores(tree,x).mean(0)[[used,1-used]],[.5,0])
for j in [used,1-used]:
    z = x.copy()
    z[:,j] = np.repeat([0,1],100)
    assert 1-tree.score(z,y)==(.5 if j==used else 0)
print('Duplicate input stump passed. Active column',used+1)

def read(name):
    return json.loads(Path(name+'.json').read_text())

d = read('drive_audit')
assert len(d['fits'])==20 and summarize(d['fits'])==d['summary']
s = read('secom_audit')
assert len(s['fits'])==20
cor = np.corrcoef([rankdata(r['mean']) for r in s['fits']])[np.triu_indices(20,1)]
assert np.isclose(cor.mean(),s['summary']['stability'][0])
for m in '135':
    assert sum(len(set(r['D'+m]) & set(r['C'+m])) for r in s['fits'])==s['summary'][m][1]
for name in ['controls','followup']:
    result = read(name)
    assert len(result['fits'])==100
    for rate, values in result['summary'].items():
        sub = [r for r in result['fits'] if r['rate']==float(rate)]
        assert len(set(r['seed'] for r in sub))==20
        for key,value in values.items():
            if isinstance(value,list):
                assert np.sum([r[key] for r in sub],axis=0).tolist()==value
print('Verified inputs and audit summaries.')
