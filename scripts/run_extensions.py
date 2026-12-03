import os,sys,time,json
from pathlib import Path
os.environ['USE_TF']='0'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2,joblib,numpy as np,pandas as pd
from src.common import ROOT,files,read_rgb,save_json,seed_all,relative
from src.pipeline import Pipeline,robust_stats
from src.metrics import image_metrics

def summarize(paths,scores,threshold):
    out={}
    for g,labels in [('all',{'good','logical_anomalies','structural_anomalies'}),('logical',{'good','logical_anomalies'}),('structural',{'good','structural_anomalies'})]:
        ids=[i for i,p in enumerate(paths) if p.parent.name in labels]
        out[g]=image_metrics([int(paths[i].parent.name!='good') for i in ids],[scores[i] for i in ids],threshold)
    return out

def main():
    seed_all();out=ROOT/'outputs/extensions';out.mkdir(parents=True,exist_ok=True)
    val=files('validation');test=files('test')
    def feature(p):return np.load(ROOT/'outputs/features/dino'/p.parts[-3]/p.parent.name/(p.stem+'.npy')).astype('float32')
    vf=[feature(p) for p in val];tf=[feature(p) for p in test]
    sensitivity=[];predictions=[]
    for k,bank in ([] if os.environ.get('ROBUSTNESS_ONLY') else [(4,512),(8,512),(12,512),(8,256),(8,1024)]):
        model=joblib.load(ROOT/'outputs/checkpoints'/f'dino_s42_k{k}_m{bank}.joblib')
        vr=[model.predict_raw(f)[0] for f in vf];tr=[model.predict_raw(f)[0] for f in tf]
        stats={key:robust_stats([r[key] for r in vr]) for key in ['local','relation']}
        def score(r):return sum((r[key]-stats[key]['median'])/stats[key]['scale'] for key in stats)/2
        threshold=float(np.quantile([score(r) for r in vr],.95));scores=[score(r) for r in tr]
        result=summarize(test,scores,threshold);sensitivity.append(dict(family='deep',clusters=k,bank=bank,kernel=3,metrics=result))
        predictions.extend(dict(path=relative(p),kind='deep',config=f'k{k}_m{bank}',score=s,threshold=threshold) for p,s in zip(test,scores))
        print('Sensitivity deep',k,bank,flush=True)
    for kernel in ([] if os.environ.get('ROBUSTNESS_ONLY') else [1,3,5]):
        name='traditional' if kernel==3 else f'traditional_k{kernel}'
        model=joblib.load(ROOT/'outputs/checkpoints'/f'{name}.joblib')
        vs=[model.predict(read_rgb(p))[0]['A2'] for p in val];scores=[model.predict(read_rgb(p))[0]['A2'] for p in test]
        threshold=float(np.quantile(vs,.95));sensitivity.append(dict(family='traditional',kernel=kernel,metrics=summarize(test,scores,threshold)))
        predictions.extend(dict(path=relative(p),kind='traditional',config=f'kernel{kernel}',score=s,threshold=threshold) for p,s in zip(test,scores))
        print('Sensitivity traditional',kernel,flush=True)
    if sensitivity:
        save_json(out/'sensitivity.json',sensitivity);pd.DataFrame(predictions).to_csv(out/'sensitivity_predictions.csv',index=False)
    pipeline=Pipeline();pipeline.calibration=json.loads((ROOT/'outputs/experiments/s42_k8_m512_t3/calibration.json').read_text())
    robustness=[]
    for i,p in enumerate(val[:20]):
        rgb=read_rgb(p)
        variations={'clean':rgb,'brightness_0.8':np.clip(rgb.astype(float)*.8,0,255).astype('uint8'),
            'brightness_1.2':np.clip(rgb.astype(float)*1.2,0,255).astype('uint8')}
        for shift in [-8,8]:
            variations[f'shift_{shift}']=cv2.warpAffine(rgb,np.float32([[1,0,shift],[0,1,0]]),(rgb.shape[1],rgb.shape[0]),borderMode=cv2.BORDER_REFLECT)
        for kind,image in variations.items():
            r=pipeline.finish(pipeline.raw(image,None))
            for m in ['A2','B0','B1','B2']:
                robustness.append(dict(path=relative(p),perturbation=kind,method=m,score=r['scores'][m],prediction=int(r['decisions'][m]),threshold=pipeline.calibration['image_thresholds'][m]))
        if (i+1)%5==0:print('Robustness',i+1,20,flush=True)
    pd.DataFrame(robustness).to_csv(out/'robustness_predictions.csv',index=False)
    save_json(out/'robustness_summary.json',[dict(perturbation=k[0],method=k[1],n=len(v),normal_false_positive_rate=float(v.prediction.mean()),median_score=float(v.score.median())) for k,v in pd.DataFrame(robustness).groupby(['perturbation','method'])])

if __name__=='__main__':main()
