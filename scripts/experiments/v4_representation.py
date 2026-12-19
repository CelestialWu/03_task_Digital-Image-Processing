"""Exploratory four-category representation study using cached canonical features."""
import sys,json,time,hashlib,ast
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np,torch,cv2,joblib
from sklearn.metrics import roc_auc_score
from scipy.spatial.distance import cdist
from src.v2_components import component_attributes,describe
R=Path(__file__).resolve().parents[2]
O=R/'outputs/v4/features';O.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(4);cv2.setNumThreads(1)
from threadpoolctl import threadpool_limits
_thread_limit=threadpool_limits(1)
# Extract exact official method bodies, without importing training dependencies.
source=R/'work/third_party/LogiCo/models/logico.py'
tree=ast.parse(source.read_text())
cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='LogiCo')
methods=[x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name in ['get_comp_prototypes','lookup']]
stub=ast.Module(body=[ast.ClassDef(name='OfficialPool',bases=[],keywords=[],body=methods,decorator_list=[])],type_ignores=[])
ns={'torch':torch};exec(compile(ast.fix_missing_locations(stub),str(source),'exec'),ns)
pool=ns['OfficialPool']();pool.device='cpu';pool.comp_num=9
result={};records=[]
for cat in ['breakfast_box','juice_bottle','screw_bag','splicing_connectors']:
 seg=joblib.load(R/'outputs/v2'/cat/'checkpoints/deep.joblib').segmenter
 data={};ids={};residual=[]
 for split in ['train','validation','test_good','logical','structural']:
  desc=[];pooled=[];fine=[];paths=sorted((R/'outputs/v2'/cat/'features'/split).glob('*.npz'))
  assert paths, (cat,split,'feature cache missing')
  ids[split]=[p.stem for p in paths]
  cache=O/(cat+'_'+split+'_repr.npz')
  if cache.exists():
   z=np.load(cache);data[split]=(z['desc'],z['pooled'],z['fine']);names=z['names'].tolist()
   assert z['ids'].tolist()==ids[split], 'cached sample IDs do not match'
   print(cat,split,'reused',len(paths),flush=True);continue
  for ix,p in enumerate(paths):
   with np.load(p) as z:
    f=z['dino_can'].astype(np.float32);im=z['can'];mask=z['mask'].astype(bool);meta=json.loads(str(z['meta']))
   lm,comps,_=seg.segment(im,mask,f)
   attrs=component_attributes(im,lm,comps,8)
   d,names,_=describe(attrs,lm,meta,8)
   labels=cv2.resize(lm.astype(np.float32),(32,16),interpolation=cv2.INTER_NEAREST).astype(np.int64);labels[labels<0]=8
   ft=torch.from_numpy(f).permute(2,0,1)[None];lt=torch.from_numpy(labels)[None]
   proto=pool.get_comp_prototypes(ft,lt)
   recon=pool.lookup(lt,proto)
   residual.append(float(((ft-recon)**2).mean()))
   pooled.append(proto.numpy().ravel())
   codes=seg.centroids
   # Raw patch global and 2x4 cluster occupancies, same fixed codebook.
   lab=(f.reshape(-1,384)@codes.T).argmax(1).reshape(16,32)
   hist=[np.bincount(lab.ravel(),minlength=8)/512]
   for row in np.array_split(lab,2):
    for cell in np.array_split(row,4,axis=1):hist.append(np.bincount(cell.ravel(),minlength=8)/cell.size)
   fine.append(np.concatenate(hist));desc.append(d)
   if (ix+1)%50==0:print(cat,split,ix+1,'/',len(paths),flush=True)
  data[split]=(np.array(desc),np.array(pooled),np.array(fine))
  np.savez_compressed(cache,desc=data[split][0],pooled=data[split][1],fine=data[split][2],names=np.array(names),ids=np.array(ids[split]))
  print(cat,split,len(paths),flush=True)
 group={
 'count':[i for i,n in enumerate(names) if n.startswith('count[')],
 'compose':[i for i,n in enumerate(names) if n.startswith(('count[','area[','color[','present['))],
 'absolute':[i for i,n in enumerate(names) if n.startswith(('count[','area[','color[','present[','centroid[','part['))],
 'relative':[i for i,n in enumerate(names) if n.startswith(('count[','area[','color[','present[','rel[')) and not n.endswith('.adj')],
 'adjacency':[i for i,n in enumerate(names) if n.startswith(('count[','area[','color[','present[')) or n.endswith('.adj')],
 }
 scores={}
 for method in list(group)+['pooled','fine','pooled_fine','V4_balanced']:
  def rep(s):
   d,p,f=data[s]
   if method in group:return d[:,group[method]]
   return p if method=='pooled' else f if method=='fine' else np.c_[p,f]
  tr=rep('train');med=np.median(tr,axis=0);q=np.percentile(tr,[25,75],axis=0);scale=np.maximum(q[1]-q[0],.001)
  weight=np.ones(tr.shape[1])
  if method=='V4_balanced':
   pdim=data['train'][1].shape[1];fdim=data['train'][2].shape[1]
   weight[:pdim]=1/np.sqrt(pdim);weight[pdim:]=1/np.sqrt(fdim)
  ztr=np.clip((tr-med)/scale,-12,12)*weight
  def score(s):
   zz=np.clip((rep(s)-med)/scale,-12,12)*weight
   dist=cdist(zz,ztr)/np.sqrt(tr.shape[1])
   return np.sort(dist,axis=1)[:,:5].mean(1)
  sc={s:score(s) for s in data}
  threshold=float(np.quantile(sc['validation'],.95))
  scores[method]={g:float(roc_auc_score([0]*len(sc['test_good'])+[1]*len(sc[g]),np.r_[sc['test_good'],sc[g]])) for g in ['logical','structural']}
  print(cat,method,scores[method],flush=True)
  scores[method]['normal_fp']=int((sc['test_good']>threshold).sum())
  for split in data:
   for stem,value in zip(ids[split],sc[split]):records.append(dict(category=cat,method=method,split=split,stem=stem,score=float(value),threshold=threshold))
 result[cat]={'scores':scores,'pooled_reconstruction_mse':float(np.mean(residual)) if residual else None,'sample_ids':ids}
 (O/(cat+'_result.json')).write_text(json.dumps(result[cat],indent=2))
 (O/(cat+'_predictions.json')).write_text(json.dumps([r for r in records if r['category']==cat]))
(O/'representations.json').write_text(json.dumps(result,indent=2))
(O/'representation_predictions.json').write_text(json.dumps(records))
(O/'official_pool.json').write_text(json.dumps(dict(module=str(source.relative_to(R)),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),methods=[x.name for x in methods],note='exact official methods on project DINOv2 features; not full LogiCo inference'),indent=2))

