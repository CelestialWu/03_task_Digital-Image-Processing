"""Audit raw files; no learned parameters, no test appearance inspection by default."""
import argparse, collections, csv, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.common import ROOT, DATA, files, save_json, sha256, relative

def montage(paths, target, title):
    canvas = Image.new('RGB', (1400, 80 + 220*((len(paths)+3)//4)), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((20,20), title, fill='black')
    for i,p in enumerate(paths):
        x,y=(i%4)*350,80+(i//4)*220
        with Image.open(p) as im:
            canvas.paste(im.convert('RGB').resize((340,170)), (x,y))
        draw.text((x+5,y+176), '/'.join(p.parts[-3:]), fill='black')
    canvas.save(target, dpi=(300,300))

def audit(include_test=False):
    out=ROOT/'outputs/audit'; out.mkdir(parents=True,exist_ok=True)
    rows=[]; errors=[]; hashes=collections.defaultdict(list); used_masks=set(); multi=[]
    counts=collections.Counter(); dimensions=collections.Counter()
    for split in ['train','validation','test']:
        for p in files(split):
            label=p.parent.name
            masks=sorted((DATA/'ground_truth'/label/p.stem).glob('*.png')) if split=='test' and label!='good' else []
            row=dict(path=relative(p),split=split,label=label,mask_paths=json.dumps([relative(m) for m in masks]),mask_count=len(masks))
            try:
                with Image.open(p) as im:
                    im.load(); arr=np.asarray(im); row.update(width=im.width,height=im.height,mode=im.mode,channels=len(im.getbands()),sha256=sha256(p))
                ph=hashlib.sha256(arr.tobytes()).hexdigest(); hashes[ph].append(relative(p))
                dimensions[f'{row["width"]}x{row["height"]}:{row["mode"]}']+=1
                if split!='test' and label!='good': errors.append(f'Non-normal training/validation: {p}')
                if split=='test' and label!='good' and not masks: errors.append(f'Missing masks: {relative(p)}')
                if len(masks)>1: multi.append(relative(p))
                for m in masks:
                    used_masks.add(m)
                    with Image.open(m) as mi:
                        ma=np.asarray(mi); mi.load()
                        if mi.size != (row['width'],row['height']): errors.append(f'Mask dimension mismatch: {relative(m)}')
                        if not ma.any(): errors.append(f'Empty anomaly mask: {relative(m)}')
            except Exception as e: errors.append(f'{relative(p)}: {type(e).__name__}: {e}')
            rows.append(row); counts[(split,label)]+=1
    for m in (DATA/'ground_truth').rglob('*.png'):
        if m not in used_masks: errors.append(f'Orphan mask: {relative(m)}')
    dup=[v for v in hashes.values() if len(v)>1]
    cross=[v for v in dup if len({Path(x).parts[-3] for x in v})>1]
    if cross: errors.append(f'Cross-split decoded duplicates: {len(cross)}')
    if not rows: errors.append('No dataset images found')
    with (out/'dataset_manifest.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['path','split','label','mask_paths','mask_count','width','height','mode','channels','sha256']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    with (out/'dataset_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['split','label','count']);w.writerows([(*k,v) for k,v in sorted(counts.items())])
    manifest=ROOT/'data/source_manifest.json'
    expected=json.loads(manifest.read_text())['files'] if manifest.exists() else []
    absent=[x['path'] for x in expected if not (DATA/Path(x['path']).relative_to('splicing_connectors')).exists()]
    if absent: errors.append(f'Source files not yet downloaded: {len(absent)}')
    result=dict(status='pass' if not errors else 'fail',image_count=len(rows),mask_count=len(used_masks),
        dimensions=dict(dimensions),counts={'/'.join(k):v for k,v in counts.items()},
        duplicate_groups=dup,cross_split_duplicates=cross,multi_mask_images=multi,
        errors=errors,missing_source_files=absent,
        paper_counts=dict(train_good=354,validation_good=59,test_good=119,test_logical=108,test_structural=85),
        source_manifest_sha256=sha256(manifest) if manifest.exists() else None)
    save_json(out/'dataset_audit.json',result)
    if rows:
        fig,ax=plt.subplots(figsize=(9,4));labels=['/'.join(k) for k in counts]
        bars=ax.bar(labels,list(counts.values()),color=['#6c91bb','#88b8b0','#adbb86','#dba280','#a998bb'][:len(counts)])
        ax.bar_label(bars);ax.set_ylabel('Image count');ax.tick_params(axis='x',rotation=20);fig.tight_layout();fig.savefig(out/'dataset_overview.png',dpi=300);plt.close(fig)
        normal=files('train'); ids=np.linspace(0,len(normal)-1,min(24,len(normal)),dtype=int)
        montage([normal[i] for i in ids],out/'normal_assembly_modes.png','Normal training images only - no test-dependent design')
        if include_test:
            if not (ROOT/'configs/frozen_protocol.json').exists(): raise RuntimeError('Freeze protocol before test visualization')
            samples=[]
            for label in ['good','logical_anomalies','structural_anomalies']:
                samples.extend(sorted((DATA/'test'/label).glob('*.png'))[:4])
            montage(samples,out/'dataset_examples.png','Frozen-model test examples: fixed first four IDs per class')
    print(json.dumps(result,ensure_ascii=True,indent=2)[:6000])
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--include-test-examples',action='store_true');a=p.parse_args()
    raise SystemExit(0 if audit(a.include_test_examples)['status']=='pass' else 1)
