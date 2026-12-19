import os,sys,time,json
from pathlib import Path
os.environ['USE_TF']='0'
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np,torch
from src.common import ROOT,files,read_rgb,save_json,seed_all,relative
from src.pipeline import Pipeline
from src.deep import Extractor,nearest_map

def main():
    seed_all();p=Pipeline();dino=Extractor('dino');resnet=Extractor('resnet');rows=[]
    for i,path in enumerate(files('validation')[:32]):
        start=time.perf_counter();rgb=read_rgb(path);read=time.perf_counter()-start
        t=time.perf_counter();p.traditional.predict(rgb);a=time.perf_counter()-t
        t=time.perf_counter();f=dino(rgb);p.deep.predict_raw(f);b=time.perf_counter()-t
        t=time.perf_counter();f=resnet(rgb);nearest_map(f,p.resnet['memory']);c=time.perf_counter()-t
        if i>=2:rows.append(dict(path=relative(path),read_seconds=read,A2_seconds=a,B2_seconds=b,B0_seconds=c))
    summary={k:dict(mean_ms=float(np.mean([r[k] for r in rows])*1000),median_ms=float(np.median([r[k] for r in rows])*1000),p95_ms=float(np.quantile([r[k] for r in rows],.95)*1000)) for k in ['read_seconds','A2_seconds','B2_seconds','B0_seconds']}
    save_json(ROOT/'outputs/metrics/benchmark.json',dict(device='CPU',torch_threads=torch.get_num_threads(),warmup=2,measured_images=len(rows),includes_model_loading=False,
        A2_scope='Shared traditional extraction and A0/A1/A2 scoring',B2_scope='RGB preprocessing + DINO + codebook/structure/local scoring',
        parameter_counts=dict(dino=sum(x.numel() for x in dino.model.parameters()),resnet=sum(x.numel() for x in resnet.model.parameters())),summary=summary,rows=rows))
    print(summary,flush=True)

if __name__=='__main__':main()
