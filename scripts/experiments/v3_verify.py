"""Fixed late fusion, no test-set fitting. Run from any working directory."""
from pathlib import Path
import numpy as np
import csv, hashlib, json, datetime

root = Path(__file__).resolve().parents[2] / 'outputs'
out = root / 'v3'
out.mkdir(exist_ok=True)
rng = np.random.default_rng(42)
N = 2000
rows, metrics, hashes = [], [], {}
keys = ['B1','C0','C1','C2']
methods = keys + ['M0','M1','M2']
diffs = {}

def read(p):
    hashes[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def save(name, data):
    with (out/name).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)

for cat in ['breakfast_box','juice_bottle','screw_bag','splicing_connectors']:
    d = root/'v2'/cat/'experiment'
    val = np.array([[float(r[k]) for k in keys] for r in read(d/'validation_scores.csv')])
    test = {}
    for r in read(d/'predictions.csv'):
        if r['method'] in keys:
            sample = test.setdefault((r['split'],r['stem']),{})
            assert r['method'] not in sample
            sample[r['method']] = float(r['score'])
    q, med, h = np.percentile(val,[25,50,75],axis=0)
    def transform(x):
        z = (x-med)/np.maximum(h-q,1e-6)
        return np.column_stack([z,(z[:,0:1]+z[:,1:])/2])
    threshold = np.quantile(transform(val),.95,axis=0)
    scores = transform(np.array([[r[k] for k in keys] for r in test.values()]))
    assert np.isfinite(scores).all()
    for (s,i),v in zip(test,scores):
        rows.append(dict(category=cat,split=s,stem=i,**dict(zip(methods,v))))
    labels = np.array([s for s,i in test])
    g = scores[labels=='test_good']
    for group in ['logical','structural']:
        a = scores[labels==group]
        # Shared stratified resamples for all methods, half credit for ties.
        A = rng.multinomial(len(a),np.ones(len(a))/len(a),size=N)/len(a)
        G = rng.multinomial(len(g),np.ones(len(g))/len(g),size=N)/len(g)
        delta = a[:,None,:]-g[None,:,:]
        win = (delta>0)+.5*(delta==0)
        auc = win.mean((0,1))
        boot = np.stack([((A@w)*G).sum(1) for w in win.transpose(2,0,1)],axis=1)
        for j,k in enumerate(methods):
            metrics.append(dict(category=cat,group=group,method=k,auc=auc[j],threshold=threshold[j],
                                fp=int((g[:,j]>threshold[j]).sum()),normal=len(g),
                                tp=int((a[:,j]>threshold[j]).sum()),positive=len(a)))
        for u,v in [(4,0),(4,1),(5,4),(6,5),(6,4),(3,1)]:
            diffs.setdefault((group,methods[u]+'-'+methods[v]),[]).append(np.r_[auc[u]-auc[v],boot[:,u]-boot[:,v]])
        print(cat,group,np.round(auc*100,2))
assert len(rows)==1258
save('scores.csv',rows)
save('metrics.csv',metrics)
summary=[]
for (group,pair),values in diffs.items():
    x = np.mean(values,axis=0)*100
    lo,hi = np.quantile(x[1:],[.025,.975])
    summary.append(dict(group=group,pair=pair,delta_pp=x[0],low=lo,high=hi))
    print(group,pair,np.round([x[0],lo,hi],2))
save('paired.csv',summary)
(out/'run.json').write_text(json.dumps(dict(time=datetime.datetime.now().isoformat(),seed=42,n=N,
    numpy=np.__version__,inputs=hashes,script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    protocol='V2.1 known test; median/IQR on normal validation; equal weights; strict q95; category macro paired bootstrap'),indent=2))

