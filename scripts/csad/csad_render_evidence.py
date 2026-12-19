from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R=Path(__file__).resolve().parents[2]
O=R/'outputs/csad_full'
plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans']
plt.rcParams['axes.unicode_minus']=False
rows=pd.read_csv(O/'case_manifest.csv')
count=0
for _,row in rows.iterrows():
    target=R/row.figure
    data=target.with_name(target.stem+'_official_maps.npz')
    if not data.exists():continue
    a=np.load(data);im=Image.open(R/row.path).convert('RGB')
    fig,ax=plt.subplots(1,5,figsize=(15,3.8))
    ax[0].imshow(im);ax[0].set_title('原图')
    gt=np.zeros((im.height,im.width),bool)
    for f in (R/'data/raw'/row.category/'ground_truth'/row.kind/Path(row.path).stem).glob('*.png'):
        m=np.asarray(Image.open(f));m=m.max(2) if m.ndim==3 else m;gt|=m>0
    ax[1].imshow(im);overlay=np.zeros((*gt.shape,4));overlay[gt]=[1,0,0,.55];ax[1].imshow(overlay);ax[1].set_title('GT标注（红色）')
    ax[2].imshow(a['seg'],cmap='tab20',interpolation='nearest');ax[2].set_title('官方模型组成图')
    ax[3].imshow(a['lgst'],cmap='inferno');ax[3].set_title('LGST空间差异图')
    # Keep original numerical scores and thresholds visible, avoiding misleading
    # juxtaposition of branch values whose units and calibration differ.
    ax[4].text(.02,.95,f'B1  {row.score:.3f}\n阈值 {row.threshold:.3f}\n判定 {"NG" if row.prediction else "OK"}\n\nCSAD {row.CSAD:.3f}\n阈值 {row.CSAD_threshold:.3f}\n判定 {"NG" if row.CSAD_pred else "OK"}\n\nPH {"NG" if row.PH_pred else "OK"} / LGST {"NG" if row.LGST_pred else "OK"}',va='top',fontsize=11)
    for x in ax:x.axis('off')
    fig.suptitle(f'{row.category} / {row.kind} / {Path(row.path).name} · {row.case_type}')
    fig.text(.5,.01,'组成颜色仅为预测标签；热图逐图缩放，仅显示LGST分支；GT不参与评分。图像来源 MVTec LOCO AD，CC BY-NC-SA 4.0。',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.05,1,.93])
    fig.savefig(target.with_name(target.stem+'_evidence.png'),dpi=140);plt.close(fig);count+=1
print('Rendered',count,'of',len(rows))
