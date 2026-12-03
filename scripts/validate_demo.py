import json,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import requests,pandas as pd
from src.common import ROOT,DATA,save_json
base='http://127.0.0.1:8764'
for i in range(25):
    try:
        r=requests.get(base+'/samples',timeout=3);r.raise_for_status();break
    except requests.RequestException:
        if i==24:raise
        time.sleep(1)
df=pd.read_csv(ROOT/'outputs/experiments/s42_k8_m512_t3/predictions.csv');results=[]
for label in ['good','logical_anomalies','structural_anomalies']:
    p=DATA/'test'/label/'000.png';response=requests.post(base+'/predict',data=p.read_bytes(),timeout=60);response.raise_for_status();d=response.json()
    for method,obs in d['methods'].items():
        ref=df[(df.method==method)&(df.label==label)&df.path.str.endswith('/000.png')].iloc[0]
        difference=abs(float(ref.score)-obs['score'])
        if difference>1e-4 or int(obs['abnormal'])!=ref.prediction:raise AssertionError((label,method,difference))
        results.append(dict(label=label,method=method,absolute_score_difference=difference,prediction_matches=True))
    if not d['components'] or not d['clusters']:raise AssertionError('Missing real intermediate images')
    print(label,'passed',flush=True)
bad=requests.post(base+'/predict',data=b'invalid image',timeout=10)
if bad.status_code!=400:raise AssertionError('Invalid image must be rejected')
save_json(ROOT/'outputs/logs/demo_validation.json',dict(status='pass',cases=results,invalid_image_status=bad.status_code,
    precision='Online features quantized to the same FP16 cache precision; scores restored/computed in FP32'))
