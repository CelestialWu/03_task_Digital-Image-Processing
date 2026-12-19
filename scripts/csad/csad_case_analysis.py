from pathlib import Path
import json,numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
R=Path('.');O=R/'outputs/csad_full';(O/'cases').mkdir(exist_ok=True)
plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
cats=['breakfast_box','juice_bottle','screw_bag','splicing_connectors'];names=dict(zip(cats,['早餐盒','果汁瓶','螺丝袋','接线连接器']))
allrows=[];stats=[];cases=[]
for cat in cats:
 a=pd.read_csv(O/f'{cat}_predictions.csv');b=pd.read_csv(R/f'outputs/v2/{cat}/experiment/predictions.csv');b=b[b.method=='B1'][['path','score','threshold','prediction','map_path']]
 val=a[a.split=='validation'];thresholds={k:float(val[k].quantile(.95)) for k in ['CSAD','PH','LGST']}
 t=a[a.split=='test'].merge(b,on='path',validate='one_to_one');assert len(t)==len(a[a.split=='test'])
 for k in thresholds:
  t[k+'_threshold']=thresholds[k];t[k+'_pred']=t[k]>thresholds[k];t[k+'_margin']=(t[k]-thresholds[k])/max(float(val[k].quantile(.75)-val[k].quantile(.25)),1e-8)
 t['category']=cat;allrows.append(t)
 for kind in ['good','logical_anomalies','structural_anomalies']:
  q=t[t.kind==kind];x=q.prediction.astype(bool);y=q.CSAD_pred
  stats.append(dict(category=cat,kind=kind,n=len(q),both=int((x&y).sum()),B1_only=int((x&~y).sum()),CSAD_only=int((~x&y).sum()),neither=int((~x&~y).sum()),PH=int(q.PH_pred.sum()),LGST=int(q.LGST_pred.sum()),CSAD=int(y.sum()),B1=int(x.sum())))
 selectors=[('CSAD补救逻辑异常',(t.kind=='logical_anomalies')&(t.prediction==0)&t.CSAD_pred),('B1补救反例',(t.kind!='good')&(t.prediction==1)&~t.CSAD_pred),('CSAD正常误报',(t.kind=='good')&t.CSAD_pred),('LGST补救结构异常',(t.kind=='structural_anomalies')&~t.PH_pred&t.LGST_pred&t.CSAD_pred)]
 for label,mask in selectors:
  q=t[mask].sort_values(['CSAD_margin','path'],ascending=[False,True])
  if len(q)==0:continue
  row=q.iloc[0];item=row.to_dict();item['case_type']=label;cases.append(item)
  fig,ax=plt.subplots(1,3,figsize=(12,3.7));im=Image.open(R/row.path).convert('RGB');ax[0].imshow(im);ax[0].axis('off');ax[0].set_title('原图')
  gt=np.zeros((im.height,im.width),bool);folder=R/'data/raw'/cat/'ground_truth'/row.kind/Path(row.path).stem
  for mp in folder.glob('*.png'):
   m=np.asarray(Image.open(mp));m=m.max(2) if m.ndim==3 else m;gt|=m>0
  ax[1].imshow(im);overlay=np.zeros((*gt.shape,4));overlay[gt]=[1,0,0,.5];ax[1].imshow(overlay);ax[1].axis('off');ax[1].set_title('GT异常区域（红色）' if gt.any() else '正常图，无GT异常区域')
  margins=[(row.score-row.threshold)/max(abs(row.threshold),1e-6),row.PH_margin,row.LGST_margin,row.CSAD_margin]
  ax[2].barh(['B1','PH','LGST','CSAD'],margins,color=['#659cca','#e3bb61','#8fbd9d','#c78399']);ax[2].axvline(0,c='black',lw=1);ax[2].set_title('距各自报警阈值的相对偏差');ax[2].set_xlabel('>0 报警；各方法尺度不同，仅示意判定')
  fig.suptitle(f'{names[cat]} · {label} · {Path(row.path).stem}');fig.tight_layout()
  fn=f'{cat}_{len(cases):02d}.png';fig.savefig(O/'cases'/fn,dpi=130);plt.close(fig);cases[-1]['figure']=(O/'cases'/fn).as_posix()
pd.concat(allrows).to_csv(O/'comparison_predictions.csv',index=False);pd.DataFrame(stats).to_csv(O/'detection_overlap.csv',index=False);pd.DataFrame(cases).to_csv(O/'case_manifest.csv',index=False)
fig,ax=plt.subplots(1,2,figsize=(11,4));methods=['PH','LGST','CSAD'];x=np.arange(4)
for j,g in enumerate(['logical_anomalies','structural_anomalies']):
 for i,k in enumerate(methods):
  ys=[json.loads((O/f'{c}_metrics.json').read_text())['metrics'][g][k]*100 for c in cats];ax[j].bar(x+(i-1)*.24,ys,.24,label=k)
 ax[j].set_xticks(x,[names[c] for c in cats]);ax[j].set_ylim(0,105);ax[j].set_ylabel('AUROC (%)');ax[j].set_title('逻辑异常' if j==0 else '结构异常');ax[j].legend()
fig.tight_layout();fig.savefig(O/'branch_comparison.png',dpi=160);plt.close(fig)
print(pd.DataFrame(stats).to_string(index=False));print('cases',len(cases))
