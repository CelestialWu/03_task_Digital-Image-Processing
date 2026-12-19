"""Independent ablation for module 1: same backbone/model, only normalisation on/off.

Raw path : V1 DeepNormal fitted on raw 448x224 DINO features (V2 checkpoint).
Canon path: same DeepNormal class fitted on canonicalised DINO features.
Both use B2 = (z_local + z_relation)/2, calibrated on normal validation.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ['USE_TF'] = '0'
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2
import joblib
import numpy as np

from src.common import ROOT, save_json, seed_all
from src.deep import DeepNormal
from src.v2_data import files, read_rgb
from src.v2_pipeline import V2Pipeline, robust_stats
from scripts.experiments.v2_robustness import CONDITIONS, perturb

B2 = 'B2'


def fit_canon_model(cat):
    d = ROOT / 'outputs/v2' / cat / 'features' / 'train'
    tr = np.stack([np.load(p)['dino_can'].astype(np.float32) for p in sorted(d.glob('*.npz'))])
    d = ROOT / 'outputs/v2' / cat / 'features' / 'validation'
    va = np.stack([np.load(p)['dino_can'].astype(np.float32) for p in sorted(d.glob('*.npz'))])
    model = DeepNormal().fit(tr, seed=42, k=8, bank=512)
    recs = [model.predict_raw(f) for f in va]
    cal = {k: robust_stats([r[0][k] for r in recs]) for k in ['local', 'hist', 'relation']}
    scores = []
    for r in recs:
        raw = r[0]
        z = {k: (raw[k] - cal[k]['median']) / cal[k]['scale'] for k in raw}
        scores.append((z['local'] + z['relation']) / 2)
    thr = float(np.quantile(scores, .95))
    return model, cal, thr


def score_canon(model, cal, feat):
    raw = model.predict_raw(feat)[0]
    z = {k: (raw[k] - cal[k]['median']) / cal[k]['scale'] for k in raw}
    return (z['local'] + z['relation']) / 2


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--category', required=True)
    p.add_argument('--n', type=int, default=20)
    a = p.parse_args()
    seed_all(42)
    cat = a.category
    pipe = V2Pipeline(cat)
    pipe.load_calibration(json.loads((ROOT / 'outputs/v2' / cat / 'experiment' /
                                      'calibration.json').read_text()))
    model, cal, thr_canon = fit_canon_model(cat)
    thr_raw = pipe.calibration['thresholds']['B2']
    rows = []
    for path in files(cat, 'validation')[:a.n]:
        rgb = read_rgb(path)
        for kind, value in CONDITIONS:
            im = rgb if kind == 'original' else perturb(rgb, kind, value)
            # raw path (deep branch only; B2 does not use ResNet)
            f_raw = pipe._extractor('dino')(im)
            s_raw = pipe.base_v1.deep.predict_raw(f_raw)[0]
            c = pipe.calibration['v1']['components']
            z = {k: (s_raw[k] - c[k]['median']) / c[k]['scale'] for k in s_raw}
            raw_b2 = (z['local'] + z['relation']) / 2
            # canonical path
            prep = pipe.prepare(im)
            f_can = pipe._extractor('dino')(prep['can'])
            can_b2 = score_canon(model, cal, f_can)
            rows.append(dict(condition=kind, value=value, raw=float(raw_b2),
                             canon=float(can_b2),
                             raw_ng=bool(raw_b2 > thr_raw), canon_ng=bool(can_b2 > thr_canon)))
        print('done', len(rows) // len(CONDITIONS), flush=True)
    summary = {}
    for c in ['raw', 'canon']:
        summary[c] = {}
        for kind, value in CONDITIONS:
            sel = [r for r in rows if r['condition'] == kind and r['value'] == value]
            summary[c][f'{kind}_{value}'] = dict(
                fpr=float(np.mean([r[c + '_ng'] for r in sel])),
                mean_score=float(np.mean([r[c] for r in sel])))
    save_json(ROOT / 'outputs/v2' / cat / 'experiment' / 'canon_ablation.json',
              dict(category=cat, n_images=a.n, threshold_raw=thr_raw,
                   threshold_canon=thr_canon, summary=summary, records=rows))
    print(json.dumps({k: {c: round(v['fpr'], 2) for c, v in s.items()} for k, s in summary.items()},
                     indent=2))


if __name__ == '__main__':
    main()
