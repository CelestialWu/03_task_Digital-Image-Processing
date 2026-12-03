from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from src.common import ROOT,DATA,read_rgb
from src.traditional import extract

fig,axs=plt.subplots(2,2,figsize=(11,6),gridspec_kw={'width_ratios':[3,1]})
for i,path in enumerate([DATA/'train/good/007.png',DATA/'test/logical_anomalies/106.png']):
    obs=extract(read_rgb(path));axs[i,0].imshow(obs['rgb']);points=[]
    for side in [0,1]:
        cs=[c for c in obs['components'] if c['side']==side]
        if not cs:continue
        c=max(cs,key=lambda c:c['area']);x,y,w,h=c['bbox'];axs[i,0].add_patch(Rectangle((x,y),w,h,fill=False,color='#52d2ac',lw=1.5))
        relative_y=float(obs['features'][8+side]);point=(155 if side==0 else 357,y+relative_y*h);points.append(point)
        axs[i,0].scatter(*point,s=45,color='#ffdd56');axs[i,0].text(x,y-8,f'n={int(obs["features"][side])}, relative y={relative_y:.2f}',color='white',fontsize=10)
    if len(points)==2:axs[i,0].plot([p[0] for p in points],[p[1] for p in points],'--',color='#ffdd56',lw=1)
    axs[i,0].axis('off');axs[i,0].set_title(path.parent.name+' / '+path.stem+' : observed endpoint positions')
    d=float(obs['features'][9]-obs['features'][8]);matrix=np.array([[0,d],[-d,0]])
    axs[i,1].imshow(matrix,vmin=-1,vmax=1,cmap='RdBu_r');axs[i,1].set(xticks=[0,1],xticklabels=['left','right'],yticks=[0,1],yticklabels=['left','right'],title='Relative-y difference')
    for (y,x),value in np.ndenumerate(matrix):axs[i,1].text(x,y,f'{value:.2f}',ha='center',va='center',fontsize=12)
fig.tight_layout();fig.savefig(ROOT/'outputs/figures/relation_visualization.png',dpi=300,bbox_inches='tight');fig.savefig(ROOT/'outputs/figures/relation_visualization.pdf',bbox_inches='tight')
