"""Check actual image inference against saved B1 predictions."""
import sys,json,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from fastapi.testclient import TestClient
from demo.app_v2 import app
from src.common import ROOT
client=TestClient(app);checks=[]
for cat in ['breakfast_box','juice_bottle','screw_bag','splicing_connectors']:
 with (ROOT/'outputs/v2'/cat/'experiment/predictions.csv').open(encoding='utf-8-sig') as f:
  rows=[r for r in csv.DictReader(f) if r['method']=='B1']
 for split in ['test_good','logical','structural']:
  ref=next(r for r in rows if r['split']==split)
  r=client.post('/api/analyze',params=dict(category=cat,split=split,stem=ref['stem']))
  assert r.status_code==200,r.text[:200]
  d=r.json();score=d['scores']['B1']['score'];expected=float(ref['score'])
  assert abs(score-expected)<1e-5,(cat,split,score,expected)
  assert d['verdict']['status']==('NG' if int(ref['prediction']) else 'OK')
  assert d['verdict']['method']=='B1'
  assert d['verdict']['primary_threshold']==d['scores']['B1']['threshold']
  assert d['heat_b2'] and d['heat_c2']
  checks.append(dict(category=cat,split=split,stem=ref['stem'],difference=abs(score-expected),verdict=d['verdict']['status']))
 print(cat,'3 images verified',flush=True)
bad=client.post('/api/analyze',params=dict(category='breakfast_box'),content=b'not an image')
assert bad.status_code==400
(ROOT/'outputs/v4/results/demo_verification.json').write_text(json.dumps(dict(checks=checks,invalid_image_status=bad.status_code),indent=2))

