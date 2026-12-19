import os,sys,json,csv
from pathlib import Path
os.environ['USE_TF']='0'
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import cv2,joblib,numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from sklearn.metrics import roc_curve,precision_recall_curve,roc_auc_score
from src.common import ROOT,DATA,read_rgb,save_json,relative
from src.pipeline import METHODS,NAMES
from src.traditional import extract

FIG=ROOT/'outputs/figures';EXP=ROOT/'outputs/experiments/s42_k8_m512_t3'
COLORS={'A0':'#aeb9c3','A1':'#8ebba7','A2':'#267e83','B0':'#8b9fc6','B1':'#c8a680','B2':'#a76a86','D0':'#8b9fc6','D1':'#c8a680','D2':'#90b99c'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
registry=[]

def save(fig,name,purpose,data='outputs/experiments/s42_k8_m512_t3/predictions.csv'):
    fig.savefig(FIG/(name+'.png'),dpi=300,bbox_inches='tight');fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
    registry.append(dict(figure=name,purpose=purpose,data=data,script='scripts/figures/generate_figures.py',experiment='s42_k8_m512_t3'))

def heat(ax,im,map_,method,cal):
    hm=cv2.resize(map_.astype('float32'),(im.shape[1],im.shape[0]))/max(cal['pixel_thresholds'][method],1e-6)
    ax.imshow(im);ax.imshow(hm,cmap='turbo',vmin=0,vmax=2,alpha=np.clip(hm,0,1)*.6);ax.axis('off')

def main():
    FIG.mkdir(parents=True,exist_ok=True);df=pd.read_csv(EXP/'predictions.csv');metrics=json.loads((EXP/'image_metrics.json').read_text());cal=json.loads((EXP/'calibration.json').read_text())
    summary=[]
    for m in METHODS:
        for g in ['all','logical','structural']:summary.append(dict(method=m,group=g,**{k:v for k,v in metrics[m][g].items() if k!='auroc_ci95'}))
    pd.DataFrame(summary).to_csv(ROOT/'outputs/metrics/main_summary.csv',index=False)
    seed_metrics=[json.loads((ROOT/f'outputs/experiments/s{s}_k8_m512_t3/image_metrics.json').read_text()) for s in [42,123,2026]]
    aggregate={m:{g:dict(mean=float(np.mean([x[m][g]['auroc'] for x in seed_metrics])),std=float(np.std([x[m][g]['auroc'] for x in seed_metrics],ddof=1))) for g in ['all','logical','structural']} for m in ['D0','D1','D2','B1','B2']}
    paired={}
    for first,second in [('A2','A1'),('B2','B1')]:
        x=df[(df.method==first)&(df.label!='structural_anomalies')].sort_values('path');y=df[(df.method==second)&(df.label!='structural_anomalies')].sort_values('path');labels=x.is_anomaly.to_numpy();a=x.score.to_numpy();b=y.score.to_numpy();rng=np.random.default_rng(2026);values=[]
        for _ in range(1000):
            ids=np.r_[rng.choice(np.flatnonzero(labels==0),sum(labels==0)),rng.choice(np.flatnonzero(labels==1),sum(labels==1))]
            values.append(roc_auc_score(labels[ids],a[ids])-roc_auc_score(labels[ids],b[ids]))
        paired[first+'-'+second]=dict(delta=metrics[first]['logical']['auroc']-metrics[second]['logical']['auroc'],ci95=np.quantile(values,[.025,.975]).tolist())
    save_json(ROOT/'outputs/metrics/statistical_analysis.json',dict(seed_aggregate=aggregate,paired_logical_bootstrap=paired))
    fig,ax=plt.subplots(figsize=(10,4.5));methods=['A0','A1','A2','B0','B1','B2'];x=np.arange(len(methods));width=.25
    for j,(g,color) in enumerate([('all','#9db6c9'),('logical','#69a499'),('structural','#c899a6')]):
        values=[100*metrics[m][g]['auroc'] for m in methods];bars=ax.bar(x+(j-1)*width,values,width,label=g,color=color);ax.bar_label(bars,fmt='%.1f',fontsize=8)
    ax.set(xticks=x,xticklabels=methods,ylabel='Image AUROC (%)',ylim=(0,105));ax.legend(ncol=3,frameon=False);save(fig,'main_comparison','Grouped image-level comparison')
    fig,axs=plt.subplots(2,2,figsize=(10,8))
    for row,group in enumerate(['logical_anomalies','structural_anomalies']):
        for m in ['A1','A2','B0','B2']:
            d=df[(df.method==m)&df.label.isin(['good',group])];fpr,tpr,_=roc_curve(d.is_anomaly,d.score);pr,re,_=precision_recall_curve(d.is_anomaly,d.score)
            axs[row,0].plot(fpr,tpr,label=m,color=COLORS[m]);axs[row,1].plot(re,pr,label=m,color=COLORS[m])
        axs[row,0].plot([0,1],[0,1],ls='--',color='#bbb');axs[row,0].set(xlabel='False positive rate',ylabel='True positive rate',title=group.replace('_',' ')+' ROC');axs[row,1].set(xlabel='Recall',ylabel='Precision',title='Precision–recall');axs[row,0].legend(frameon=False)
    fig.tight_layout();save(fig,'roc_pr','ROC and precision-recall by anomaly type')
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,m in zip(axs,['A2','B2']):
        values=[df[(df.method==m)&(df.label==lab)].score.to_numpy() for lab in ['good','logical_anomalies','structural_anomalies']]
        ax.boxplot(values,tick_labels=['normal','logical','structural'],showfliers=False);ax.axhline(cal['image_thresholds'][m],ls='--',color='#b85b66',label='validation threshold');ax.set(title=m,ylabel='Anomaly score');ax.legend(frameon=False,fontsize=8)
    fig.tight_layout();save(fig,'score_distributions','Fixed validation thresholds and score distributions')
    fig,ax=plt.subplots(figsize=(9,4));ms=['D0','D1','D2','B1','B2'];x=np.arange(len(ms))
    for j,g in enumerate(['logical','structural']):ax.bar(x+(j-.5)*.35,[100*aggregate[m][g]['mean'] for m in ms],.35,yerr=[100*aggregate[m][g]['std'] for m in ms],capsize=4,label=g,color=['#78aaa0','#bd94a4'][j])
    ax.set(xticks=x,xticklabels=ms,ylabel='Image AUROC (%)',ylim=(0,100),title='Three seeds: mean ± sample standard deviation');ax.legend(frameon=False);save(fig,'deep_ablation','Same-backbone ablation with random seed variation','outputs/metrics/statistical_analysis.json')
    fig,axs=plt.subplots(2,6,figsize=(18,6))
    for row,path in enumerate([DATA/'train/good/001.png',DATA/'test/logical_anomalies/000.png']):
        obs=extract(read_rgb(path));annotated=obs['rgb'].copy()
        for c in obs['components']:
            x,y,w,h=c['bbox'];cv2.rectangle(annotated,(x,y),(x+w,y+h),(20,220,100),1)
        panels=[obs['rgb'],obs['hsv'][:,:,0],obs['initial'],obs['orange'],annotated,obs['wire']]
        for j,(array,title) in enumerate(zip(panels,['RGB','HSV hue','Initial mask','Morphology','Body candidates','Wire mask'])):
            axs[row,j].imshow(array,cmap='gray' if array.ndim==2 else None);axs[row,j].axis('off');axs[row,j].set_title(title)
        axs[row,0].set_ylabel(path.parent.name)
    fig.tight_layout();save(fig,'traditional_process','Real normal and logical-anomaly intermediate images','src/traditional.py')
    samples=[]
    for label in ['good','logical_anomalies','structural_anomalies']:samples.extend(sorted((DATA/'test'/label).glob('*.png'))[:2])
    fig,axs=plt.subplots(len(samples),5,figsize=(15,2.05*len(samples)))
    for i,p in enumerate(samples):
        im=read_rgb(p,(512,256));union=np.zeros((850,1700),bool)
        for mask in (DATA/'ground_truth'/p.parent.name/p.stem).glob('*.png'):union|=np.array(Image.open(mask))>0
        short={'good':'N','logical_anomalies':'L','structural_anomalies':'S'}[p.parent.name]+'/'+p.stem
        axs[i,0].imshow(im);axs[i,0].set_ylabel(short,fontsize=14,rotation=0,labelpad=30,va='center');axs[i,1].imshow(im);axs[i,1].imshow(cv2.resize(union.astype('uint8'),(512,256),interpolation=cv2.INTER_NEAREST),cmap='Reds',vmin=0,vmax=1,alpha=cv2.resize(union.astype('float32'),(512,256))*.65)
        maps=np.load(EXP/'maps'/(p.parent.name+'_'+p.stem+'.npz'))
        for j,m in enumerate(['A2','B0','B2'],2):heat(axs[i,j],im,maps[m],m,cal)
        for ax in axs[i]:ax.set_xticks([]);ax.set_yticks([])
    for ax,title in zip(axs[0],['Input','Ground truth','A2','B0','B2']):ax.set_title(title,fontsize=18)
    fig.suptitle('Fixed first two IDs per class; heat / normal-validation q99, range 0–2',fontsize=18);fig.tight_layout();save(fig,'qualitative_comparison','Fixed test cases, same normalization and matched images')
    dino=joblib.load(ROOT/'outputs/checkpoints/dino_s42_k8_m512.joblib');fig,axs=plt.subplots(1,3,figsize=(12,3.5));p=DATA/'train/good/001.png';f=np.load(ROOT/'outputs/features/dino/train/good/001.npy').astype('float32');from src.deep import encode_structure
    labels,_,_=encode_structure(f,dino.kmeans);axs[0].imshow(read_rgb(p));axs[1].imshow(labels,cmap='tab10',vmin=0,vmax=9);axs[2].bar(range(8),np.bincount(labels.ravel(),minlength=8)/labels.size,color=plt.cm.tab10(np.arange(8)))
    axs[0].set_title('Normal RGB');axs[1].set_title('Learned visual clusters');axs[2].set(title='Cluster occupancy',xlabel='Visual cluster ID',ylabel='Patch fraction');axs[0].axis('off');axs[1].axis('off');fig.tight_layout();save(fig,'deep_components','Independent deep representation; clusters are not instance labels','outputs/features/dino/train/good/001.npy')
    selected=[]
    for method in ['A2','B2']:
        d=df[df.method==method];fp=d[(d.is_anomaly==0)&(d.prediction==1)].sort_values('score',ascending=False);fn=d[(d.is_anomaly==1)&(d.prediction==0)].sort_values('score')
        for kind,sub in [('false_positive',fp),('false_negative',fn)]:
            if len(sub):selected.append(dict(**sub.iloc[0].to_dict(),kind=kind))
    fig,axs=plt.subplots(len(selected),3,figsize=(10,2.5*len(selected)))
    records=[];config={int(x['pixel_value']):x['defect_name'] for x in json.loads((DATA/'defects_config.json').read_text())}
    for i,row in enumerate(selected):
        p=ROOT/row['path'];im=read_rgb(p,(512,256));obs=extract(read_rgb(p));maps=np.load(ROOT/row['map_path']);gt=np.zeros((850,1700),bool);names=[]
        for mask in (DATA/'ground_truth'/p.parent.name/p.stem).glob('*.png'):
            a=np.array(Image.open(mask));gt|=a>0;names.extend(config[int(v)] for v in np.unique(a) if v)
        axs[i,0].imshow(im);axs[i,0].set_title(row['method']+' '+row['kind']+' '+p.name,fontsize=9);axs[i,1].imshow(gt,cmap='gray');heat(axs[i,2],im,maps[row['method']],row['method'],cal)
        for ax in axs[i]:ax.axis('off')
        records.append(dict(path=row['path'],method=row['method'],kind=row['kind'],score=float(row['score']),threshold=float(row['threshold']),official_defect_names=names,observed_features=obs['features'].tolist()))
    fig.tight_layout();save(fig,'failure_cases','Score-ranked false positives and false negatives');save_json(ROOT/'outputs/metrics/failure_cases.json',records)
    fig,ax=plt.subplots(figsize=(11,4));x=np.arange(6);loc=json.loads((EXP/'localization_metrics.json').read_text())['results']
    for i,g in enumerate(['logical','structural']):ax.bar(x+(i-.5)*.35,[loc[g][m]['spro_auc05_reimplemented']*100 for m in ['A0','A1','A2','B0','B1','B2']],.35,label=g,color=['#78aaa0','#bd94a4'][i])
    ax.set(xticks=x,xticklabels=['A0','A1','A2','B0','B1','B2'],ylabel='sPRO AUC @ FPR≤5% (%)',title='Independent implementation, full-resolution masks, 4096-bin approximation',ylim=(0,100));ax.legend(frameon=False);save(fig,'localization_comparison','Localization evaluated separately from image detection','outputs/experiments/s42_k8_m512_t3/localization_metrics.json')
    sens=json.loads((ROOT/'outputs/extensions/sensitivity.json').read_text());fig,axs=plt.subplots(1,3,figsize=(12,3.5))
    for ax,key,points in [(axs[0],'clusters',[r for r in sens if r['family']=='deep' and r['bank']==512]),(axs[1],'bank',[r for r in sens if r['family']=='deep' and r['clusters']==8]),(axs[2],'kernel',[r for r in sens if r['family']=='traditional'])]:
        points=sorted(points,key=lambda r:r[key]);ax.plot([r[key] for r in points],[r['metrics']['logical']['auroc']*100 for r in points],'-o',color='#267e83');ax.set(xlabel=key,ylabel='Logical AUROC (%)',ylim=(50,100))
    fig.tight_layout();save(fig,'parameter_sensitivity','Prespecified parameter grid; primary configuration unchanged','outputs/extensions/sensitivity.json')
    robust=pd.read_csv(ROOT/'outputs/extensions/robustness_predictions.csv');fig,ax=plt.subplots(figsize=(10,4));kinds=['clean','brightness_0.8','brightness_1.2','shift_-8','shift_8'];x=np.arange(len(kinds))
    for i,m in enumerate(['A2','B0','B1','B2']):
        vals=[robust[(robust.method==m)&(robust.perturbation==k)].prediction.mean()*100 for k in kinds];ax.bar(x+(i-1.5)*.18,vals,.18,label=m,color=COLORS[m])
    ax.set(xticks=x,xticklabels=kinds,ylabel='Normal false-positive rate (%)',title='Fixed first 20 normal validation images; original-image horizontal shift ±8 px');ax.legend(frameon=False,ncol=4);save(fig,'robustness','Controlled imaging stress; these are normal images','outputs/extensions/robustness_predictions.csv')
    fig,ax=plt.subplots(figsize=(8,3));ax.axis('off')
    boxes=[(.02,.37,.16,.26,'RGB input'),(.26,.66,.23,.24,'HSV + morphology\ncomposition + relations'),(.26,.10,.23,.24,'DINOv2 / ResNet18\nnormal features'),(.60,.66,.19,.24,'Normal templates\nA0 / A1 / A2'),(.60,.10,.19,.24,'Local + structure\nB0 / B1 / B2'),(.84,.37,.14,.26,'Scores\nmaps\nevidence')]
    for x,y,w,h,text in boxes:ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.015',fc='#e5eff0',ec='#729b9d'));ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=9)
    for start,end in [((.18,.5),(.26,.78)),((.18,.5),(.26,.22)),((.49,.78),(.60,.78)),((.49,.22),(.60,.22)),((.79,.78),(.84,.5)),((.79,.22),(.84,.5))]:ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=12,color='#456477'))
    save(fig,'system_architecture','Implemented two independent algorithm branches','src/pipeline.py')
    save_json(FIG/'figure_manifest.json',registry)
    print('Generated',len(registry),'figures',flush=True)

if __name__=='__main__':
    from PIL import Image
    main()
