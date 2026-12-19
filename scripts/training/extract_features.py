import argparse, os, sys, time
from pathlib import Path
os.environ['USE_TF']='0'
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from src.common import ROOT,files,read_rgb,save_json,seed_all,relative,sha256
from src.deep import Extractor

def main():
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['dino','resnet'],default='dino');p.add_argument('--split',nargs='+',default=['train','validation','test']);a=p.parse_args()
    seed_all();model=Extractor(a.kind);rows=[];start=time.perf_counter()
    for split in a.split:
        paths=files(split)
        for i,path in enumerate(paths):
            dest=ROOT/'outputs/features'/a.kind/split/path.parent.name/(path.stem+'.npy');dest.parent.mkdir(parents=True,exist_ok=True)
            t=time.perf_counter()
            if not dest.exists():np.save(dest,model(read_rgb(path)).astype('float16'))
            rows.append(dict(path=relative(path),feature=relative(dest),seconds=time.perf_counter()-t))
            if (i+1)%25==0 or i==len(paths)-1:print(a.kind,split,i+1,len(paths),'elapsed',round(time.perf_counter()-start,1),flush=True)
    save_json(ROOT/f'outputs/logs/features_{a.kind}_{"_".join(a.split)}.json',dict(kind=a.kind,input_size=[448,224],patch_grid=[32,16],frozen=True,seconds=time.perf_counter()-start,rows=rows))

if __name__=='__main__':main()
