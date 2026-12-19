from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from src.common import ROOT
out=ROOT/'outputs/figures'
plt.rcParams.update({'font.size':11,'font.family':'DejaVu Sans'})
fig,ax=plt.subplots(figsize=(13,5));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
boxes=[(.01,.40,.16,.20,'RGB 448×224\nFrozen DINOv2-S/14'),(.23,.40,.14,.20,'16×32 patch tokens\n384D, L2 + FP16'),(.43,.68,.20,.21,'Normal patch bank\n512-vector coreset'),(.43,.12,.20,.23,'Normal KMeans K=8\nOccupancy + 2×4 grid\nCentroids / pair deltas'),(.69,.68,.14,.21,'Local distance\nTop 1% mean'),(.69,.12,.14,.23,'Multimodal normal\nstructure distance'),(.87,.40,.12,.20,'Validation scaling\nFixed fusion\nScore / maps')]
for x,y,w,h,text in boxes:
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.01',facecolor='#e7f0f1',edgecolor='#6e989e'));ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=10)
for a,b in [((.17,.5),(.23,.5)),((.37,.5),(.43,.78)),((.37,.5),(.43,.23)),((.63,.78),(.69,.78)),((.63,.23),(.69,.23)),((.83,.78),(.87,.54)),((.83,.23),(.87,.46))]:ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=14,color='#436c80'))
ax.text(.5,.98,'Implemented deep method: frozen features, independent learned codebook and normal relations',ha='center',va='top',fontsize=13)
for suffix in ['png','pdf']:fig.savefig(out/('deep_architecture.'+suffix),dpi=300,bbox_inches='tight')
plt.close(fig)
fig,ax=plt.subplots(figsize=(12,4.5));ax.axis('off')
rows=[['PatchCore','Normal local memory','No explicit assembly rules','CVPR 2022'],['GCAD / EfficientAD','Local + global context','Large-scale consistency','IJCV 2022 / WACV 2024'],['ComAD','DINO component statistics','Composition quantities','AEI 2023'],['CSAD','Unsupervised segmentation + LGST','Global / patch histograms','BMVC 2024'],['SALAD','Composition-map distribution','Learned semantic relations','ICCV 2025'],['This project','Explicit HSV + frozen DINO','Controlled count / relation ablation','Measured on one category']]
t=ax.table(cellText=rows,colLabels=['Method','Representation','Logical information','Role / venue'],cellLoc='left',colLoc='left',loc='center',colWidths=[.17,.31,.32,.22]);t.auto_set_font_size(False);t.set_fontsize(10);t.scale(1,2)
for (i,j),cell in t.get_celld().items():cell.set_edgecolor('#d8e1e5');cell.set_facecolor('#e8f0f0' if i==0 else 'white')
for suffix in ['png','pdf']:fig.savefig(out/('literature_map.'+suffix),dpi=300,bbox_inches='tight')
plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(8,3.5));m=json.loads((ROOT/'outputs/experiments/s42_k8_m512_t3/image_metrics.json').read_text())
for ax,method in zip(axs,['A2','B2']):
 d=m[method]['logical'];matrix=[[d['tn'],d['fp']],[d['fn'],d['tp']]];ax.imshow(matrix,cmap='Blues',vmin=0,vmax=119);ax.set(xticks=[0,1],xticklabels=['normal','anomaly'],yticks=[0,1],yticklabels=['normal','logical'],xlabel='Predicted',ylabel='True',title=method+' validation threshold')
 for y in range(2):
  for x in range(2):ax.text(x,y,str(matrix[y][x]),ha='center',va='center',fontsize=16,color='white' if matrix[y][x]>65 else '#18354a')
fig.tight_layout()
for suffix in ['png','pdf']:fig.savefig(out/('confusion_matrices.'+suffix),dpi=300,bbox_inches='tight')
print('Added deep architecture, literature map, confusion matrices')
manifest=out/'figure_manifest.json'
records=json.loads(manifest.read_text()) if manifest.exists() else []
extras=[('deep_architecture','src/deep.py','scripts/figures/generate_extra_diagrams.py','Implemented frozen-feature and structure branches'),('literature_map','docs/literature_review.md','scripts/figures/generate_extra_diagrams.py','Representation and relation comparison'),('confusion_matrices','outputs/experiments/s42_k8_m512_t3/image_metrics.json','scripts/figures/generate_extra_diagrams.py','Validation-threshold logical confusion counts'),('relation_visualization','src/traditional.py','scripts/figures/generate_relation.py','Observed endpoint relation and matrix'),('demo_screenshot','outputs/logs/demo_validation.json','Browser live UI screenshot','Observed actual live demo')]
for name,data,script,purpose in extras:
 if (out/(name+'.png')).exists() and name not in {r['figure'] for r in records}:records.append(dict(figure=name,data=data,script=script,purpose=purpose,experiment='s42_k8_m512_t3'))
manifest.write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf8')
