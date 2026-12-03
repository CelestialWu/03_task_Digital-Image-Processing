"""Full-resolution histogram approximation; independent sPRO reimplementation, not official-code output."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2,numpy as np,pandas as pd
from PIL import Image
from src.common import ROOT,DATA,save_json
from src.pipeline import METHODS
from src.metrics import histogram_curve,partial_area,saturation_overlap

def main():
    p=argparse.ArgumentParser();p.add_argument('--tag',default='s42_k8_m512_t3');p.add_argument('--bins',type=int,default=4096);a=p.parse_args()
    out=ROOT/'outputs/experiments'/a.tag;df=pd.read_csv(out/'predictions.csv');cal=json.loads((out/'calibration.json').read_text())
    unique=df[df.method=='A0'].to_dict('records');config={x['pixel_value']:x for x in json.loads((DATA/'defects_config.json').read_text())}
    maximum={m:0. for m in METHODS}
    for row in unique:
        with np.load(ROOT/row['map_path']) as data:
            for m in METHODS:maximum[m]=max(maximum[m],float(data[m].max()))
    def empty():return {m:dict(pos=np.zeros(a.bins),neg=np.zeros(a.bins),spro=np.zeros(a.bins+1),regions=0,tp=0,fp=0,fn=0) for m in METHODS}
    groups={g:empty() for g in ['all','logical','structural']};capped=[]
    for i,row in enumerate(unique):
        image_path=ROOT/row['path']
        with Image.open(image_path) as im:w,h=im.size
        masks=sorted((DATA/'ground_truth'/row['label']/image_path.stem).glob('*.png')) if row['label']!='good' else []
        union=np.zeros((h,w),bool);regions=[]
        for path in masks:
            mask=np.array(Image.open(path))
            for value in np.unique(mask):
                if value==0:continue
                if int(value) not in config:raise ValueError(f'Unknown mask label {value}')
                region=mask==value;union|=region;cfg=config[int(value)]
                sat=cfg['saturation_threshold']*(region.sum() if cfg['relative_saturation'] else 1)
                if sat>region.sum():capped.append(dict(path=str(path.relative_to(ROOT)),value=int(value),saturation=float(sat),area=int(region.sum())))
                regions.append((region,min(float(sat),float(region.sum()))))
        gs=['all','logical','structural'] if row['label']=='good' else ['all','logical' if row['label']=='logical_anomalies' else 'structural']
        with np.load(ROOT/row['map_path']) as data:
            for method in METHODS:
                heat=cv2.resize(data[method].astype('float32'),(w,h),interpolation=cv2.INTER_LINEAR)
                bins=np.minimum((np.clip(heat/max(maximum[method],1e-8),0,1)*(a.bins-1)).astype('int32'),a.bins-1)
                pos=np.bincount(bins[union],minlength=a.bins);neg=np.bincount(bins[~union],minlength=a.bins)
                spro=np.zeros(a.bins+1)
                for region,sat in regions:
                    rh=np.bincount(bins[region],minlength=a.bins)
                    spro+=saturation_overlap(np.r_[0,np.cumsum(rh[::-1])],sat)
                pred=heat>cal['pixel_thresholds'][method]
                tp=int((pred&union).sum());fp=int((pred&~union).sum());fn=int((~pred&union).sum())
                for group in gs:
                    d=groups[group][method];d['pos']+=pos;d['neg']+=neg;d['spro']+=spro;d['regions']+=len(regions);d['tp']+=tp;d['fp']+=fp;d['fn']+=fn
        if (i+1)%25==0:print('localization',i+1,len(unique),flush=True)
    results={}
    for group in groups:
        results[group]={}
        for method,d in groups[group].items():
            fpr=np.r_[0,np.cumsum(d['neg'][::-1])]/max(d['neg'].sum(),1)
            overlap=d['spro']/max(d['regions'],1)
            results[group][method]=dict(**histogram_curve(d['pos'],d['neg']),spro_auc05_reimplemented=partial_area(fpr,overlap),
                iou=float(d['tp']/max(d['tp']+d['fp']+d['fn'],1)),dice=float(2*d['tp']/max(2*d['tp']+d['fp']+d['fn'],1)),regions=d['regions'],
                pixel_threshold=cal['pixel_thresholds'][method])
    save_json(out/'localization_metrics.json',dict(protocol='Original 1700x850 masks, independent mask/value regions; full-resolution predictions; 4096-bin numerical approximation; NOT official evaluator output',
        bins=a.bins,fpr_limit=.05,saturation_caps=capped,results=results))
    print(json.dumps({g:{m:round(v['spro_auc05_reimplemented'],4) for m,v in ms.items()} for g,ms in results.items()}),flush=True)

if __name__=='__main__':main()
