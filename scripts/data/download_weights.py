from pathlib import Path
import requests,concurrent.futures,hashlib,json
base='https://huggingface.co/facebook/dinov2-small/resolve/ed25f3a31f01632728cabb09d1542f84ab7b0056/'
ROOT=Path(__file__).resolve().parents[2]
out=ROOT/'data/weights/dinov2-small';out.mkdir(parents=True,exist_ok=True)
EXPECTED={'config.json':'1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d','preprocessor_config.json':'14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828','model.safetensors':'ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1'}
def f(name):
 for i in range(5):
  try:
   p=out/name
   if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==EXPECTED[name]:return
   r=requests.get(base+name,timeout=(20,60),stream=True);r.raise_for_status()
   with p.with_suffix('.part').open('wb') as fh:
    for chunk in r.iter_content(1024*1024):fh.write(chunk)
   actual=hashlib.sha256(p.with_suffix('.part').read_bytes()).hexdigest()
   if actual!=EXPECTED[name]:raise ValueError('Weight checksum mismatch')
   p.with_suffix('.part').replace(p);print(name,p.stat().st_size,actual,flush=True);return
  except Exception as e:print(name,type(e).__name__,flush=True)
 raise RuntimeError(name)
list(concurrent.futures.ThreadPoolExecutor(3).map(f,['config.json','model.safetensors','preprocessor_config.json']))
p=ROOT/'data/weights/resnet18-f37072fd.pth'
if not p.exists() or not hashlib.sha256(p.read_bytes()).hexdigest().startswith('f37072fd'):
 r=requests.get('https://download.pytorch.org/models/resnet18-f37072fd.pth',timeout=(20,120));r.raise_for_status()
 if not hashlib.sha256(r.content).hexdigest().startswith('f37072fd'):raise ValueError('ResNet checksum mismatch')
 p.write_bytes(r.content)
manifest={name:dict(url=base+name,sha256=expected) for name,expected in EXPECTED.items()}
manifest['resnet18']=dict(url='https://download.pytorch.org/models/resnet18-f37072fd.pth',sha256=hashlib.sha256(p.read_bytes()).hexdigest())
(ROOT/'data/weights_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
