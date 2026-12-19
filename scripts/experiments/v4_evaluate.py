"""Frozen corrected evaluation and normal-library stability audit."""
from pathlib import Path
import sys,csv,json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from src.v4_memory import ComponentMemory,normal_scale,standardize
from threadpoolctl import threadpool_limits
threadpool_limits(1)
R=Path(__file__).resolve().parents[2];O=R/'outputs/v4/results'
O.mkdir(parents=True,exist_ok=True)
CATS=['breakfast_box','juice_bottle','screw_bag','splicing_connectors']
SPLITS=['validation','test_good','logical','structural']
names=['B1','B2','M0','RegionCorrected','V4_corrected']
predictions=[];metrics=[];stability=[];unknowns=[];bootparts={};thresholds=[];raw={}
rng=np.random.default_rng(12345)
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def save(name,rows):
 with (O/name).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def auc(g,a):return float(roc_auc_score([0]*len(g)+[1]*len(a),np.r_[g,a]))
for cat in CATS:
 D=R/'outputs/v4/features';d={s:dict(np.load(D/(cat+'_'+s+'_repr.npz'))) for s in ['train']+SPLITS}
 val=read(R/'outputs/v2'/cat/'experiment/validation_scores.csv')
 vs={r['stem']:r for r in val}
 tests=read(R/'outputs/v2'/cat/'experiment/predictions.csv')
 ts={(r['split'],r['stem'],r['method']):float(r['score']) for r in tests}
 base={}
 for s in SPLITS:
  base[s]={m:np.array([float(vs[i][m]) if s=='validation' else ts[s,i,m] for i in d[s]['ids']]) for m in ['B1','B2','C0']}
 lib=ComponentMemory().fit(d['train']['pooled'])
 region={}
 for s in SPLITS:
  region[s],un=lib.score(d[s]['pooled'])
  unknowns.append(dict(category=cat,split=s,unknown_images=int((un>0).sum()),unknown_labels=int(un.sum())))
 bstats=normal_scale(base['validation']['B1']);cstats=normal_scale(base['validation']['C0']);rstats=normal_scale(region['validation'])
 scores={}
 for s in SPLITS:
  b=base[s]['B1'];c=base[s]['C0']
  scores[s]=np.column_stack([b,base[s]['B2'],(standardize(b,bstats)+standardize(c,cstats))/2,region[s],(standardize(b,bstats)+standardize(region[s],rstats))/2])
 assert all(np.isfinite(a).all() for a in scores.values())
 for s in SPLITS:
  for i,row in zip(d[s]['ids'],scores[s]):
   predictions.append(dict(category=cat,split=s,stem=i,**dict(zip(names,row))))
 for q in [.90,.95,.975]:
  thr=np.quantile(scores['validation'],q,axis=0)
  for j,m in enumerate(names):
   thresholds.append(dict(category=cat,method=m,quantile=q,threshold=thr[j]))
   for g in ['logical','structural']:
    ng=scores['test_good'][:,j];a=scores[g][:,j]
    metrics.append(dict(category=cat,group=g,method=m,quantile=q,auc=auc(ng,a),ap=float(average_precision_score([0]*len(ng)+[1]*len(a),np.r_[ng,a])),fp=int((ng>thr[j]).sum()),normal=len(ng),tp=int((a>thr[j]).sum()),positive=len(a),threshold=thr[j]))
 # Calibration bootstrap at fixed score definition, no threshold selected by test.
 bt=np.quantile(scores['validation'][rng.integers(len(scores['validation']),size=(2000,len(scores['validation'])))],.95,axis=1)
 for j,m in enumerate(names):
  fpr=(scores['test_good'][:,j,None]>bt[:,j]).mean(0)
  lo,hi=np.quantile(fpr,[.025,.975])
  stability.append(dict(category=cat,condition='calibration_bootstrap',seed='',method=m,logical_auc=auc(scores['test_good'][:,j],scores['logical'][:,j]),structural_auc=auc(scores['test_good'][:,j],scores['structural'][:,j]),normal_fpr_low=lo,normal_fpr_high=hi))
 # Reference removal: B1 backbone and its memory remain fixed.
 for seed in [42,123,2026]:
  idx=np.random.default_rng(seed).choice(len(d['train']['pooled']),size=int(.8*len(d['train']['pooled'])),replace=False)
  small=ComponentMemory().fit(d['train']['pooled'][idx])
  sr={s:small.score(d[s]['pooled'])[0] for s in SPLITS};stat=normal_scale(sr['validation'])
  v={s:(standardize(base[s]['B1'],bstats)+standardize(sr[s],stat))/2 for s in SPLITS}
  thr=np.quantile(v['validation'],.95)
  stability.append(dict(category=cat,condition='reference_80percent',seed=seed,method='V4_corrected',logical_auc=auc(v['test_good'],v['logical']),structural_auc=auc(v['test_good'],v['structural']),normal_fpr_low=float((v['test_good']>thr).mean()),normal_fpr_high=float((v['test_good']>thr).mean())))
 for g in ['logical','structural']:
  a=scores[g];n=scores['test_good']
  delta=a[:,None,:]-n[None,:,:]
  wins=(delta>0)+.5*(delta==0)
  A=rng.multinomial(len(a),np.ones(len(a))/len(a),size=2000)/len(a)
  G=rng.multinomial(len(n),np.ones(len(n))/len(n),size=2000)/len(n)
  boots=np.stack([((A@w)*G).sum(1) for w in wins.transpose(2,0,1)],axis=1)
  bootparts.setdefault(g,[]).append(boots)
 raw[cat]={'validation_ids':d['validation']['ids'].tolist(),'score_stats':dict(B1=bstats,C0=cstats,RegionCorrected=rstats)}
comparisons=[]
for g,parts in bootparts.items():
 boot=np.mean(parts,axis=0)
 for j in range(1,len(names)):
  diff=(boot[:,j]-boot[:,0])*100
  lo,hi=np.quantile(diff,[.025,.975])
  t=[x for x in metrics if x['quantile']==.95 and x['group']==g and x['method']==names[j]]
  b=[x for x in metrics if x['quantile']==.95 and x['group']==g and x['method']=='B1']
  comparisons.append(dict(group=g,comparison=names[j]+' - B1',delta_pp=(np.mean([x['auc'] for x in t])-np.mean([x['auc'] for x in b]))*100,low=lo,high=hi))
save('predictions.csv',predictions);save('metrics.csv',metrics);save('thresholds.csv',thresholds);save('stability.csv',stability);save('unknown_labels.csv',unknowns);save('paired.csv',comparisons)
(O/'calibration.json').write_text(json.dumps(raw,indent=2))
for m in names:
 for g in ['logical','structural']:
  t=[x for x in metrics if x['quantile']==.95 and x['method']==m and x['group']==g]
  print(m,g,round(np.mean([x['auc'] for x in t])*100,3),sum(x['fp'] for x in t),sum(x['tp'] for x in t))
print(comparisons[-1])
(O/'sources.json').write_text(json.dumps({str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [R/'src/v4_memory.py',Path(__file__)]+list((R/'outputs/v2').glob('*/experiment/calibration.json'))},indent=2))

