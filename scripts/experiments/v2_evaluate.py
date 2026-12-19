"""Calibrate and evaluate V2 + V1 baselines on one LOCO category."""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ['USE_TF'] = '0'
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np

from src.common import ROOT, relative, save_json, seed_all
from src.metrics import image_metrics
from src.v2_data import SPLITS, category_dir, files, masks_for
from src.v2_pipeline import V1_METHODS, V2_METHODS, V2Pipeline

MAP_METHODS = ['T2', 'C0', 'D0', 'B2', 'F_mean']


def load_records(cat, split, pipeline):
    d = ROOT / 'outputs/v2' / cat / 'features' / split
    out = []
    for p in sorted(d.glob('*.npz')):
        z = np.load(p)
        prepared = dict(can=z['can'], mcan=z['mask'].astype(bool),
                        meta=json.loads(str(z['meta'])), info=json.loads(str(z['info'])))
        rec = pipeline.raw(prepared=prepared, fcan=z['dino_can'].astype(np.float32),
                           fraw=z['dino_raw'].astype(np.float32),
                           rraw=z['resnet_raw'].astype(np.float32))
        out.append((p.stem, rec))
    return out


def write_rows(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--category', required=True)
    p.add_argument('--bootstrap', type=int, default=1000)
    p.add_argument('--calibrate-only', action='store_true')
    a = p.parse_args()
    seed_all(42)
    cat = a.category
    pipe = V2Pipeline(cat)
    out = ROOT / 'outputs/v2' / cat / 'experiment'
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    val = load_records(cat, 'validation', pipe)
    print(f'{cat}: calibrating on {len(val)} normal validation images', flush=True)
    cal = pipe.calibrate([r for _, r in val])
    save_json(out / 'calibration.json', cal)
    write_rows(out / 'validation_scores.csv',
               [dict(stem=s, **pipe.finish(r)['scores']) for s, r in val])
    if a.calibrate_only:
        return

    rows = []
    maps_dir = out / 'maps'
    maps_dir.mkdir(exist_ok=True)
    (out / 'evidence').mkdir(exist_ok=True)
    all_methods = V2_METHODS + V1_METHODS
    for split in ('test_good', 'logical', 'structural'):
        recs = load_records(cat, split, pipe)
        print(f'{cat}/{split}: {len(recs)}', flush=True)
        for i, (stem, rec) in enumerate(recs):
            r = pipe.finish(rec)
            src = files(cat, split)[i]
            key = split + '_' + stem
            maps = {m: r['maps'][m].astype(np.float16) for m in MAP_METHODS if m in r['maps']}
            np.savez_compressed(maps_dir / (key + '.npz'), **maps)
            ev = dict(traditional=rec['trad']['explanation'],
                      deep=rec['deep']['explanation'],
                      traditional_components=rec['trad']['components'],
                      deep_components=rec['deep']['components'],
                      meta=rec['prepared']['meta'])
            save_json(out / 'evidence' / (key + '.json'), ev)
            for m in all_methods:
                rows.append(dict(stem=stem, split=split, path=relative(src),
                                 label=src.parent.name, is_anomaly=int(src.parent.name != 'good'),
                                 method=m, score=r['scores'][m],
                                 threshold=cal['thresholds'][m],
                                 prediction=int(r['decisions'][m]),
                                 map_path=relative(maps_dir / (key + '.npz'))))
    write_rows(out / 'predictions.csv', rows)

    summary = {}
    for m in all_methods:
        summary[m] = {}
        for group, positive in [('all', {'logical_anomalies', 'structural_anomalies'}),
                                ('logical', {'logical_anomalies'}),
                                ('structural', {'structural_anomalies'})]:
            sel = [x for x in rows if x['method'] == m and
                   (x['label'] == 'good' or x['label'] in positive)]
            summary[m][group] = image_metrics([x['is_anomaly'] for x in sel],
                                              [x['score'] for x in sel],
                                              cal['thresholds'][m], a.bootstrap)
    save_json(out / 'image_metrics.json', summary)
    save_json(out / 'run_log.json', dict(
        category=cat, test_images=len({x['path'] for x in rows}),
        seconds=time.perf_counter() - start, methods=all_methods,
        statement='Calibration used normal validation only; test labels/masks '
                  'were used only for the final evaluation.'))
    print(json.dumps({m: {g: round(summary[m][g]['auroc'] or 0, 4) for g in summary[m]}
                      for m in ['T2', 'C2', 'B2', 'D0', 'F_mean']}), flush=True)


if __name__ == '__main__':
    main()
