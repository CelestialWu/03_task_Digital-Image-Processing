import argparse, json, os, sys, time
from pathlib import Path
os.environ['USE_TF']='0'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import joblib, numpy as np
from src.common import ROOT,files,read_rgb,save_json,seed_all,sha256,relative
from src.traditional import Traditional,FEATURE_NAMES
from src.deep import DeepNormal,coreset

def load_features(kind,split):
    paths=files(split)
    return np.stack([np.load(ROOT/'outputs/features'/kind/split/p.parent.name/(p.stem+'.npy')).astype('float32') for p in paths])

def main():
    p=argparse.ArgumentParser();p.add_argument('--method',choices=['traditional','dino','resnet'],required=True);p.add_argument('--seed',type=int,default=42);p.add_argument('--clusters',type=int,default=8);p.add_argument('--bank',type=int,default=512);p.add_argument('--kernel',type=int,default=3);a=p.parse_args()
    seed_all(a.seed);start=time.perf_counter(); train=files('train')
    expected=[x for x in json.loads((ROOT/'data/source_manifest.json').read_text())['files'] if '/train/good/' in x['path'] and x['path'].endswith('.png')]
    if len(train)!=len(expected):raise RuntimeError('Training download incomplete')
    if a.method=='traditional':
        model=Traditional().fit([read_rgb(x) for x in train],a.kernel);name='traditional' if a.kernel==3 else f'traditional_k{a.kernel}'
        import pandas as pd
        df=pd.DataFrame(model.features,columns=FEATURE_NAMES);df.insert(0,'path',[relative(x) for x in train]);df.to_csv(ROOT/'outputs/metrics/normal_component_features.csv',index=False)
    elif a.method=='dino':
        model=DeepNormal().fit(load_features('dino','train'),a.seed,a.clusters,a.bank)
        name=f'dino_s{a.seed}_k{a.clusters}_m{a.bank}'
    else:
        model=dict(memory=coreset(load_features('resnet','train'),a.bank,a.seed));name=f'resnet_s{a.seed}_m{a.bank}'
    dest=ROOT/'outputs/checkpoints'/f'{name}.joblib';dest.parent.mkdir(parents=True,exist_ok=True);joblib.dump(model,dest,compress=3)
    save_json(ROOT/'outputs/logs'/f'fit_{name}.json',dict(method=a.method,seed=a.seed,clusters=a.clusters,bank=a.bank,
        kernel=a.kernel,training_images=len(train),train_paths=[relative(p) for p in train],
        seconds=time.perf_counter()-start,checkpoint=relative(dest),checkpoint_sha256=sha256(dest),
        config_sha256=sha256(ROOT/'configs/experiment.json')))
    print(name,len(train),'seconds',round(time.perf_counter()-start,2),flush=True)

if __name__=='__main__':main()
