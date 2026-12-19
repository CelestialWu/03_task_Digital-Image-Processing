"""Normal-only tail calibration and branch complementarity audit."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
R=Path(__file__).resolve().parents[2]
O=R/'outputs/v4/diagnostics'
O.mkdir(parents=True,exist_ok=True)
metrics=[];diag=[];pred=[];case=[];hashes={}
def read(p):
 hashes[str(p.relative_to(R))]=hashlib.sha256(p.read_bytes()).hexdigest()
 return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def save(n,t):
 with (O/n).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=t[0]);w.writeheader();w.writerows(t)
for cat in ['breakfast_box','juice_bottle','screw_bag','splicing_connectors']:
 d=R/'outputs/v2'/cat/'experiment'
 v=read(d/'validation_scores.csv')
 keys=['B1','C0','C2']
 va=np.array([[float(r[k]) for k in keys] for r in v])
 records={}
 for r in read(d/'predictions.csv'):
  if r['method'] in keys:records.setdefault((r['split'],r['stem']),{})[r['method']]=float(r['score'])
 x=np.array([[t[k] for k in keys] for t in records.values()])
 labels=np.array([s for s,i in records])
 # ECDF upper-tail transformation; first half reference, second half thresholds.
 ref=va[::2];cal=va[1::2]
 def rank(x):
  return np.column_stack([-np.log((1+(ref[:,j,None]>=x[:,j]).sum(0))/(len(ref)+1)) for j in range(3)])
 def trans(x):
  z=rank(x)
  return np.c_[z[:,0],z[:,1],z[:,2],np.maximum(z[:,0],z[:,1])]
 a=trans(x);ac=trans(cal)
 thr=np.quantile(ac,.95,axis=0)
 names=['Rank_B1','Rank_C0','Rank_C2','V4_max']
 # Original thresholds and score for baseline comparisons, all provided labels aligned.
 q,med,h=np.percentile(va,[25,50,75],axis=0)
 def z(t):return (t-med)/np.maximum(h-q,1e-6)
 zx=z(x);zv=z(va)
 a=np.c_[a,x[:,0],x[:,1],(zx[:,0]+zx[:,1])/2]
 thr=np.r_[thr,np.quantile(va[:,:2],.95,axis=0),np.quantile((zv[:,0]+zv[:,1])/2,.95)]
 names+=['B1','C0','M0']
 pb=x[:,0]>thr[-3];pc=x[:,1]>thr[-2]
 for group in ['test_good','logical','structural']:
  sel=labels==group;y=group!='test_good'
  b=pb[sel]==y;c=pc[sel]==y
  diag.append(dict(category=cat,group=group,both_correct=int((b&c).sum()),B1_only=int((b&~c).sum()),C0_only=int((~b&c).sum()),both_wrong=int((~b&~c).sum())))
  for method,j in zip(names,range(len(names))):
   mask=(labels==group)|(labels=='test_good')
   if group=='test_good':continue
   yy=labels[mask]!='test_good';sc=a[mask,j]
   metrics.append(dict(category=cat,group=group,method=method,auc=roc_auc_score(yy,sc),ap=average_precision_score(yy,sc),fp=int((a[labels=='test_good',j]>thr[j]).sum()),tp=int((a[sel,j]>thr[j]).sum()),positive=int(sel.sum()),threshold=float(thr[j])))
 for i,((s,stem),v0) in enumerate(records.items()):
  pred.append(dict(category=cat,group=s,stem=stem,**dict(zip(names,a[i])),**{'decision_'+n:int(a[i,j]>thr[j]) for j,n in enumerate(names)}))
  if s=='logical' and pc[i] and not pb[i]:case.append(dict(category=cat,stem=stem,role='C0补救B1漏检',V4=int(a[i,3]>thr[3])))
save('metrics.csv',metrics);save('complementarity.csv',diag);save('predictions.csv',pred);save('complementary_cases.csv',case)
(O/'run.json').write_text(json.dumps(dict(inputs=hashes,method='even validation reference ECDF, odd validation q95, max(B1,C0); no test-selected weight',test_role='previously analysed exploratory',script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
for n in names:
 for g in ['logical','structural']:
  t=[r for r in metrics if r['method']==n and r['group']==g]
  print(n,g,round(np.mean([r['auc'] for r in t])*100,2),round(np.mean([r['ap'] for r in t])*100,2),sum(r['fp'] for r in t),sum(r['tp'] for r in t))
print('complementarity',diag)

