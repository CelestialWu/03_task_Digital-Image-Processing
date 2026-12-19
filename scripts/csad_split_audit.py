from pathlib import Path
import json,csv,hashlib,collections
from PIL import Image
R=Path('.');out=R/'outputs/csad_full';counts={};dups=[]
for cat in ['breakfast_box','juice_bottle','screw_bag','splicing_connectors']:
 seen={};co=collections.Counter()
 for p in sorted((R/'data/raw'/cat).rglob('*.png')):
  rel=p.relative_to(R/'data/raw'/cat)
  if rel.parts[0] not in ['train','validation','test']:continue
  co['/'.join(rel.parts[:2])]+=1
  with Image.open(p) as im:
   im=im.convert('RGB');h=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
  if h in seen:dups.append([str(p),seen[h]])
  seen[h]=str(p)
 counts[cat]=dict(co)
 print(cat,dict(co),flush=True)
a={'counts':counts,'decoded_pixel_duplicates':dups,'official_archive_byte_verification':False,'official_checkpoint_training_manifest_available':False,'official_training_code_selects_checkpoint_on_test_auc':True,'source':'work/third_party/CSAD/CSAD.py lines 488-537','interpretation':'No local pixel duplicates does not establish disjointness from official checkpoint training images. Official code uses test AUROC for checkpoint selection; checkpoint history unavailable.'}
(out/'split_audit.json').write_text(json.dumps(a,indent=2),encoding='utf8')
