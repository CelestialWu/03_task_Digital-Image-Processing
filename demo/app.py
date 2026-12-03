import base64,io,json,os,time
from pathlib import Path
os.environ['USE_TF']='0'
import cv2,numpy as np
from PIL import Image
from fastapi import FastAPI,Request,HTTPException
from fastapi.responses import HTMLResponse,Response
from src.common import ROOT,DATA,read_rgb,seed_all
from src.pipeline import Pipeline

seed_all();app=FastAPI(title='工业装配逻辑异常检测')
pipeline=Pipeline();pipeline.calibration=json.loads((ROOT/'outputs/experiments/s42_k8_m512_t3/calibration.json').read_text())
samples=[]
for label in ['good','logical_anomalies','structural_anomalies']:
    samples.extend(sorted((DATA/'test'/label).glob('*.png'))[:3])

def png(arr):
    b=io.BytesIO();Image.fromarray(arr.astype('uint8')).save(b,format='PNG');return base64.b64encode(b.getvalue()).decode()

def visualize(rgb,heat,method):
    image=cv2.resize(rgb,(850,425));heat=cv2.resize(heat,(850,425),interpolation=cv2.INTER_LINEAR)
    scale=max(pipeline.calibration['pixel_thresholds'][method],1e-6)
    colors=cv2.cvtColor(cv2.applyColorMap(np.uint8(np.clip(heat/scale/2,0,1)*255),cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB)
    alpha=np.clip(heat/scale,0,1)[...,None]*.60
    return png(image*(1-alpha)+colors*alpha)

@app.get('/',response_class=HTMLResponse)
def home():return (ROOT/'demo/index.html').read_text(encoding='utf8')

@app.get('/samples')
def list_samples():return [{'id':i,'name':f'{p.parent.name}/{p.name}'} for i,p in enumerate(samples)]

@app.get('/sample/{index}')
def sample(index:int):
    if index<0 or index>=len(samples):raise HTTPException(404)
    return Response(samples[index].read_bytes(),media_type='image/png')

@app.post('/predict')
async def predict(request:Request):
    content=await request.body()
    if len(content)>30_000_000:raise HTTPException(413,'图像超过30MB')
    start=time.perf_counter()
    try:
        with Image.open(io.BytesIO(content)) as im:rgb=np.array(im.convert('RGB'))
    except Exception:raise HTTPException(400,'无法解码图像')
    raw=pipeline.raw(rgb,None);result=pipeline.finish(raw)
    obs=raw['obs'];components=obs['rgb'].copy()
    for c in obs['components']:
        x,y,w,h=c['bbox'];cv2.rectangle(components,(x,y),(x+w,y+h),(40,220,120),1)
        cv2.putText(components,str(c['id']),(x,y-3),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1)
    cards={}
    for m in ['A2','B0','B1','B2']:
        cards[m]=dict(score=float(result['scores'][m]),threshold=pipeline.calibration['image_thresholds'][m],
            abnormal=result['decisions'][m],overlay=visualize(rgb,result['maps'][m],m))
    return dict(methods=cards,input=png(cv2.resize(rgb,(850,425))),components=png(cv2.resize(components,(850,425))),
        initial=png(cv2.resize(obs['initial']*255,(850,425))),morphology=png(cv2.resize(obs['orange']*255,(850,425))),
        clusters=png(cv2.resize(cv2.cvtColor(cv2.applyColorMap((raw['labels']*31).astype('uint8'),cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB),(850,425),interpolation=cv2.INTER_NEAREST)),
        counts=[int(obs['features'][0]),int(obs['features'][1])],evidence=raw['explanations']['A2'],deep_evidence=raw['deep_evidence'],
        seconds=time.perf_counter()-start,timings=raw['timings'],legend='热图值按各方法正常验证像素99%分位数归一化；共同显示范围0–2。')
