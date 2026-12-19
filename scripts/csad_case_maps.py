from pathlib import Path
import sys,json,argparse
import torch,timm,numpy as np,pandas as pd
from PIL import Image
from torchvision import transforms
R=Path('.').resolve();sys.path.insert(0,str(R/'work/third_party/CSAD'))
create=timm.create_model
def offline(name,*a,**kw):
 kw['pretrained']=False
 return create('wide_resnet50_2.tv2_in1k' if name.startswith('hf_hub:') else name,*a,**kw)
timm.create_model=offline
from models.onnx_model import CSAD_ONNX
torch.set_num_threads(2);torch.set_num_interop_threads(1)
tr=transforms.Compose([transforms.Resize((256,256),interpolation=Image.Resampling.BILINEAR),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])]);O=R/'outputs/csad_full';cases=pd.read_csv(O/'case_manifest.csv');checks=[]
parser=argparse.ArgumentParser();parser.add_argument('--category');args=parser.parse_args()
if args.category:cases=cases[cases.category==args.category]
for cat,q in cases.groupby('category',sort=False):
 sd=torch.load(R/f'work/third_party/CSAD/ckpt/pytorch_models/{cat}.pth',map_location='cpu',weights_only=True);m=CSAD_ONNX(512,sd['segmentor.fc2.conv3.weight'].shape[0]);m.load_state_dict(sd);m.eval();cache={}
 hooks=[m.segmentor.register_forward_hook(lambda mo,i,o:cache.update(seg=o.detach())),m.teacher.register_forward_hook(lambda mo,i,o:cache.update(teacher=o.detach())),m.local_st.register_forward_hook(lambda mo,i,o:cache.update(local=o[0].detach(),global_=o[1].detach())),m.autoencoder.register_forward_hook(lambda mo,i,o:cache.update(ae=o.detach()))]
 for _,row in q.iterrows():
  if (O/'cases'/f'{Path(row.figure).stem}_official_maps.npz').exists():continue
  with torch.inference_mode():score=m(tr(Image.open(R/row.path).convert('RGB')).unsqueeze(0)).item()
  diff=abs(score-row.CSAD);assert diff<1e-3,(cat,row.path,diff)
  teacher=(cache['teacher']-m.teacher_mean)/m.teacher_std
  local=(teacher-cache['local']).square().mean(1);glob=(cache['global_']-cache['ae']).square().mean(1)
  amap=.1*(local-m.q_st_start)/(m.q_st_end-m.q_st_start)+.1*(glob-m.q_ae_start)/(m.q_ae_end-m.q_ae_start)
  fn=Path(row.figure).stem;np.savez_compressed(O/'cases'/f'{fn}_official_maps.npz',seg=cache['seg'].argmax(1)[0].cpu().numpy(),lgst=amap[0].detach().cpu().numpy())
  checks.append(dict(path=row.path,score_difference=diff));print(cat,fn,diff,flush=True)
 for h in hooks:h.remove()
(O/f'case_inference_verification_{args.category or "all"}.json').write_text(json.dumps(checks,indent=2))
