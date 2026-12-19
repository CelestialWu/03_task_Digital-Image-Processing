from pathlib import Path
import json,re,hashlib,importlib.metadata as meta
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

R=Path(__file__).resolve().parents[2];O=R/'outputs/csad_full'
t=pd.read_csv(O/'comparison_predictions.csv');assert len(t)==1258 and t.path.nunique()==1258
assert np.isfinite(t[['score','PH','LGST','CSAD']].to_numpy()).all()
assert np.allclose(t.PH+t.LGST,t.CSAD,atol=1e-8)
metric_checks=0
for c in t.category.unique():
    a=pd.read_csv(O/f'{c}_predictions.csv');v=a[a.split=='validation'];q=t[t.category==c]
    expected=json.loads((O/f'{c}_metrics.json').read_text())['metrics']
    for k in ['CSAD','PH','LGST']:
        assert np.allclose(q[k+'_threshold'],v[k].quantile(.95))
        assert (q[k+'_pred']==(q[k]>q[k+'_threshold'])).all()
        for group in ['logical_anomalies','structural_anomalies']:
            u=q[q.kind.isin(['good',group])]
            assert abs(roc_auc_score(u.kind!='good',u[k])-expected[group][k])<1e-12
            metric_checks+=1
cases=pd.read_csv(O/'case_manifest.csv');assert len(cases)==16
scores={}
for log in O.glob('case_maps*.log'):
    for line in log.read_text(encoding='utf8',errors='replace').splitlines():
        match=re.match(r'\S+\s+(\w+_\d+)\s+([\deE.+-]+)$',line)
        if match:scores[match[1]]=float(match[2])
for _,row in cases.iterrows():
    f=R/row.figure
    maps=np.load(f.with_name(f.stem+'_official_maps.npz'))
    assert maps['seg'].shape==(256,256) and np.isfinite(maps['lgst']).all()
    assert f.with_name(f.stem+'_evidence.png').exists()
    assert f.stem in scores and scores[f.stem]<1e-3
provenance=json.loads((O/'provenance.json').read_text())
archive=Path.home()/'Downloads/pytorch_models.zip'
if archive.exists():
    h=hashlib.sha256()
    with archive.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    provenance['zip_sha256']=h.hexdigest()
provenance['environment']={p:meta.version(p) for p in ['torch','torchvision','timm','numpy','scikit-learn','Pillow']}
(O/'provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf8')
checks={'test_paths':1258,'inference_rows_including_validation':1494,'metric_checks':metric_checks,'cases':16,'case_max_score_difference':max(scores.values()),'local_pixel_duplicate_pairs':len(json.loads((O/'split_audit.json').read_text())['decoded_pixel_duplicates']),'official_checkpoint_training_manifest_verified':False,'official_archive_byte_verified':False}
(O/'integration_audit.json').write_text(json.dumps(checks,indent=2),encoding='utf8');print(json.dumps(checks,indent=2))
