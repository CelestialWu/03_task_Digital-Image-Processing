import argparse,csv,json,os,sys,time
from pathlib import Path
os.environ['USE_TF']='0'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2,joblib,numpy as np
from src.common import ROOT,DATA,files,read_rgb,save_json,sha256,seed_all,relative
from src.pipeline import Pipeline,METHODS,NAMES
from src.metrics import image_metrics

def write_rows(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=42);p.add_argument('--clusters',type=int,default=8);p.add_argument('--bank',type=int,default=512);p.add_argument('--kernel',type=int,default=3);p.add_argument('--calibrate-only',action='store_true');p.add_argument('--bootstrap',type=int,default=1000);a=p.parse_args()
    seed_all(a.seed);pipeline=Pipeline(a.seed,a.clusters,a.bank,a.kernel)
    out=ROOT/'outputs/experiments'/pipeline.tag;out.mkdir(parents=True,exist_ok=True)
    val=files('validation')
    if len(val)!=60:raise RuntimeError('Expected 60 mirrored validation images; audit changed count before proceeding')
    print('Calibrating',pipeline.tag,len(val),flush=True)
    val_raw=[pipeline.raw(read_rgb(path),path) for path in val]
    calibration=pipeline.calibrate(val_raw);save_json(out/'calibration.json',calibration)
    write_rows(out/'validation_scores.csv',[dict(path=relative(path),**pipeline.finish(r)['scores']) for path,r in zip(val,val_raw)])
    # Freeze all choices before the first test prediction. The lock also covers implementation hashes.
    code=[*sorted((ROOT/'src').glob('*.py')),*sorted((ROOT/'scripts').glob('*.py'))]
    lock=dict(config=json.loads((ROOT/'configs/experiment.json').read_text()),
        source_manifest_sha256=sha256(ROOT/'data/source_manifest.json'),
        code_hashes={relative(f):sha256(f) for f in code},
        statement='No test labels, masks, test image inspection, or test metrics used for model/threshold selection.')
    if not (ROOT/'configs/frozen_protocol.json').exists():save_json(ROOT/'configs/frozen_protocol.json',lock)
    save_json(out/'protocol.json',lock)
    if a.calibrate_only:return
    audit=json.loads((ROOT/'outputs/audit/dataset_audit.json').read_text())
    if audit['status']!='pass':raise RuntimeError('Dataset audit has unresolved errors')
    paths=files('test');rows=[];start=time.perf_counter()
    maps_dir=out/'maps';maps_dir.mkdir(exist_ok=True)
    for i,path in enumerate(paths):
        t=time.perf_counter();r=pipeline.finish(pipeline.raw(read_rgb(path),path));elapsed=time.perf_counter()-t
        key=path.parent.name+'_'+path.stem
        np.savez_compressed(maps_dir/(key+'.npz'),**r['maps'])
        evidence=dict(traditional=r['raw']['explanations'],deep=r['raw']['deep_evidence'])
        save_json(out/'evidence'/(key+'.json'),evidence)
        for m in METHODS:
            rows.append(dict(path=relative(path),label=path.parent.name,is_anomaly=int(path.parent.name!='good'),method=m,
                score=r['scores'][m],threshold=calibration['image_thresholds'][m],prediction=int(r['decisions'][m]),
                map_path=relative(maps_dir/(key+'.npz')),seconds_cached_all_methods=elapsed,**r['raw']['timings']))
        if (i+1)%25==0 or i==len(paths)-1:print(pipeline.tag,'test',i+1,len(paths),'seconds',round(time.perf_counter()-start,1),flush=True)
    write_rows(out/'predictions.csv',rows)
    summary={}
    for m in METHODS:
        summary[m]={}
        for group,positive in [('all',{'logical_anomalies','structural_anomalies'}),('logical',{'logical_anomalies'}),('structural',{'structural_anomalies'})]:
            select=[x for x in rows if x['method']==m and (x['label']=='good' or x['label'] in positive)]
            summary[m][group]=image_metrics([x['is_anomaly'] for x in select],[x['score'] for x in select],calibration['image_thresholds'][m],a.bootstrap)
    save_json(out/'image_metrics.json',summary)
    save_json(out/'run_log.json',dict(seed=a.seed,tag=pipeline.tag,test_images=len(paths),seconds=time.perf_counter()-start,
        includes_feature_extraction=False,metric_status='image metrics complete; localization evaluated separately',
        config_sha256=sha256(ROOT/'configs/experiment.json')))
    print(json.dumps({m:{g:round(summary[m][g]['auroc'],4) for g in summary[m]} for m in METHODS}),flush=True)

if __name__=='__main__':main()
