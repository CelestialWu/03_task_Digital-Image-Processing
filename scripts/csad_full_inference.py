import sys,time,json,csv,hashlib,argparse
from pathlib import Path
import numpy as np, torch,timm
from PIL import Image
from torchvision import transforms
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'work/third_party/CSAD'))
# All encoder weights are contained in the official state dictionary.
create=timm.create_model
def offline_model(name,*args,**kwargs):
    kwargs['pretrained']=False
    if name.startswith('hf_hub:'): name='wide_resnet50_2.tv2_in1k'
    return create(name,*args,**kwargs)
timm.create_model=offline_model
from models.onnx_model import CSAD_ONNX
out=ROOT/'outputs/csad_full';out.mkdir(exist_ok=True,parents=True)
parser=argparse.ArgumentParser()
parser.add_argument('--category', choices=['breakfast_box','juice_bottle','screw_bag','splicing_connectors'])
parser.add_argument('--threads',type=int,default=4)
args=parser.parse_args()
torch.set_num_threads(args.threads)
torch.set_num_interop_threads(1)
transform=transforms.Compose([transforms.Resize((256,256),interpolation=Image.Resampling.BILINEAR),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
for cat in ([args.category] if args.category else ['breakfast_box','juice_bottle','screw_bag','splicing_connectors']):
    ckpt=ROOT/'work/third_party/CSAD/ckpt/pytorch_models'/f'{cat}.pth'
    sd=torch.load(ckpt,map_location='cpu',weights_only=True)
    model=CSAD_ONNX(dim=512,num_classes=sd['segmentor.fc2.conv3.weight'].shape[0]);model.load_state_dict(sd,strict=True);model.eval()
    print(cat,'strict load OK',flush=True)
    paths=sorted((ROOT/'data/raw'/cat/'validation').rglob('*.png'))+sorted((ROOT/'data/raw'/cat/'test').rglob('*.png'))
    predfile=out/f'{cat}_predictions.csv'
    rows=[]
    if predfile.exists():
        with predfile.open(encoding='utf8') as f:
            for row in csv.DictReader(f):
                for key in ['CSAD','PH','LGST']: row[key]=float(row[key])
                rows.append(row)
    done={r['path'] for r in rows}
    print('resume',len(done),'threads',args.threads,flush=True)
    start=time.time();first=True
    # Capture the official branch outputs without changing forward computation.
    ph=[]
    handle=model.patch_hist_detector.register_forward_hook(lambda m,i,o:ph.append(o.detach().cpu()))
    for n,p in enumerate(paths):
        if p.relative_to(ROOT).as_posix() in done: continue
        x=transform(Image.open(p).convert('RGB')).unsqueeze(0)
        with torch.inference_mode(): score=model(x).item()
        raw=ph.pop().item();phscore=(raw-model.patch_hist_mean.item())/model.patch_hist_std.item()
        rows.append(dict(path=p.relative_to(ROOT).as_posix(),split=p.relative_to(ROOT/'data/raw'/cat).parts[0],kind=p.parent.name,CSAD=score,PH=phscore,LGST=score-phscore))
        if n%5==0 or first:print(cat,n,len(paths),round(time.time()-start,1),flush=True)
        if first:
            with torch.inference_mode():
                repeat=model(x).item()
            ph.clear();assert abs(repeat-score)<1e-6
            first=False
        temp=predfile.with_suffix('.tmp')
        with temp.open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        temp.replace(predfile)
    handle.remove();metrics={}
    for group in ['logical_anomalies','structural_anomalies']:
        subset=[r for r in rows if r['split']=='test' and r['kind'] in ['good',group]]
        metrics[group]={key:roc_auc_score([r['kind']!='good' for r in subset],[r[key] for r in subset]) for key in ['CSAD','PH','LGST']}
    (out/f'{cat}_metrics.json').write_text(json.dumps({'metrics':metrics,'n':len(rows),'weight_sha256':hashlib.sha256(ckpt.read_bytes()).hexdigest(),'seconds':time.time()-start},indent=2))
    print(cat,metrics,flush=True)
