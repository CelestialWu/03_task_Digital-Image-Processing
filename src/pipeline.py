import time
import cv2, joblib, numpy as np
from .common import ROOT, read_rgb
from .deep import Extractor, nearest_map

METHODS=['A0','A1','A2','B0','B1','B2','D0','D1','D2']
NAMES={'A0':'Median RGB template','A1':'Color and lever composition','A2':'Color composition + entry relations',
    'B0':'PatchCore-R18 variant','B1':'DINO local + cluster occupancy','B2':'DINO local + occupancy and relations',
    'D0':'DINO local only','D1':'DINO occupancy only','D2':'DINO occupancy and relations only'}

def robust_stats(values):
    values=np.asarray(values,dtype='float64')
    return dict(median=float(np.median(values)),scale=float(max(np.quantile(values,.75)-np.quantile(values,.25),1e-6)))

class Pipeline:
    def __init__(self,seed=42,clusters=8,bank=512,kernel=3):
        self.seed=seed;self.clusters=clusters;self.bank=bank;self.kernel=kernel
        self.tag=f's{seed}_k{clusters}_m{bank}_t{kernel}'
        tname='traditional' if kernel==3 else f'traditional_k{kernel}'
        self.traditional=joblib.load(ROOT/'outputs/checkpoints'/f'{tname}.joblib')
        self.deep=joblib.load(ROOT/'outputs/checkpoints'/f'dino_s{seed}_k{clusters}_m{bank}.joblib')
        self.resnet=joblib.load(ROOT/'outputs/checkpoints'/f'resnet_s42_m512.joblib')
        self.extractors={};self.calibration=None

    def get_feature(self,rgb,kind,path=None):
        if path is not None:
            p=ROOT/'outputs/features'/kind/path.parts[-3]/path.parent.name/(path.stem+'.npy')
            if p.exists():return np.load(p).astype('float32')
        if kind not in self.extractors:self.extractors[kind]=Extractor(kind)
        # Match the FP16 cache precision used during normal modelling/evaluation.
        return self.extractors[kind](rgb).astype('float16').astype('float32')

    def raw(self,rgb,path=None):
        timings={};start=time.perf_counter()
        scores,maps,obs,explanations=self.traditional.predict(rgb)
        timings['traditional_seconds']=time.perf_counter()-start
        start=time.perf_counter();df=self.get_feature(rgb,'dino',path);rf=self.get_feature(rgb,'resnet',path)
        timings['feature_seconds']=time.perf_counter()-start
        start=time.perf_counter();raw,dm,labels,evidence=self.deep.predict_raw(df)
        rm=nearest_map(rf,self.resnet['memory']);rs=float(np.sort(rm.ravel())[-max(1,rm.size//100):].mean())
        timings['deep_score_seconds']=time.perf_counter()-start
        return dict(scores=scores,maps=maps,deep_raw=raw,deep_maps=dm,resnet_score=rs,resnet_map=rm,
            obs=obs,explanations=explanations,labels=labels,deep_evidence=evidence,timings=timings)

    def calibrate(self,normal_validation_records):
        cal=dict(components={},map_scales={},image_thresholds={},pixel_thresholds={})
        for key in ['local','hist','relation']:
            cal['components'][key]=robust_stats([r['deep_raw'][key] for r in normal_validation_records])
            cal['map_scales'][key]=float(max(np.quantile(np.concatenate([r['deep_maps'][key].ravel() for r in normal_validation_records]),.99),1e-6))
        self.calibration=cal
        finished=[self.finish(r,thresholds=False) for r in normal_validation_records]
        for method in METHODS:
            cal['image_thresholds'][method]=float(np.quantile([r['scores'][method] for r in finished],.95))
            cal['pixel_thresholds'][method]=float(np.quantile(np.concatenate([r['maps'][method].ravel() for r in finished]),.99))
        cal['normal_validation_count']=len(finished)
        return cal

    def finish(self,r,thresholds=True):
        cal=self.calibration
        scores=r['scores'].copy();maps=r['maps'].copy()
        z={key:(value-cal['components'][key]['median'])/cal['components'][key]['scale'] for key,value in r['deep_raw'].items()}
        normalized_maps={key:r['deep_maps'][key]/cal['map_scales'][key] for key in r['deep_maps']}
        scores.update(B0=r['resnet_score'],B1=(z['local']+z['hist'])/2,B2=(z['local']+z['relation'])/2,
            D0=z['local'],D1=z['hist'],D2=z['relation'])
        maps.update(B0=r['resnet_map'],B1=(normalized_maps['local']+normalized_maps['hist'])/2,
            B2=(normalized_maps['local']+normalized_maps['relation'])/2,D0=normalized_maps['local'],D1=normalized_maps['hist'],D2=normalized_maps['relation'])
        result=dict(scores=scores,maps=maps,raw=r)
        if thresholds:result['decisions']={m:bool(scores[m]>cal['image_thresholds'][m]) for m in METHODS}
        return result
