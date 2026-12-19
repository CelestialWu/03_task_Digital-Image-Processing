from pathlib import Path
import hashlib,json,sys,concurrent.futures,importlib.metadata,platform
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.v2_data import audit_category
import cv2,PIL,torch
R=Path(__file__).resolve().parents[1];O=R/'outputs/acceptance'
items=[]
for p in (R/'data').glob('source_manifest*.json'):
 m=json.loads(p.read_text())
 items.extend((m['prefix'],x) for x in m['files'] if x['type']=='file')
def verify(item):
 c,x=item;p=R/'data/raw'/x['path']
 b=p.read_bytes()
 digest=hashlib.sha256(b).hexdigest() if 'lfs' in x else hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
 expected=x['lfs']['oid'] if 'lfs' in x else x['oid']
 assert len(b)==x['size'] and digest==expected,x['path']
 return len(b)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool: sizes=list(pool.map(verify,items))
out=dict(files_verified=len(items),bytes=sum(sizes),official_archive_verified=False,categories={c:audit_category(c) for c in ['breakfast_box','juice_bottle','screw_bag','splicing_connectors']})
assert all(not x['missing_masks'] for x in out['categories'].values())
(O/'data_integrity.json').write_text(json.dumps(out,indent=2))
env=dict(python=sys.version,executable=sys.executable,platform=platform.platform(),actual_modules=dict(opencv=cv2.__version__,pillow=PIL.__version__,torch=torch.__version__),metadata={x:importlib.metadata.version(x) for x in ['numpy','scipy','scikit-learn','scikit-image','httpx','opencv-python-headless','Pillow']},cuda=torch.cuda.is_available(),note='module and package metadata may differ due to existing environment; original requirements retained separately')
(O/'environment.json').write_text(json.dumps(env,indent=2))
print('verified',len(items),'data files')

