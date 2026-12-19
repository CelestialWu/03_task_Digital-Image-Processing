"""Imaging-perturbation stress test for V1 vs V2 (module 1 validation).

Applies translation, brightness, rotation and scale changes to normal
validation images and reports the false-positive rate at the calibrated
threshold.  These are stress tests on normal validation images, not a
synthetic-anomaly benchmark.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ['USE_TF'] = '0'
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cv2
import numpy as np

from src.common import ROOT, save_json, seed_all
from src.v2_data import files, read_rgb
from src.v2_pipeline import V2Pipeline

METHODS = ['T2', 'C2', 'B2', 'D0', 'F_mean']


def perturb(rgb, kind, value):
    h, w = rgb.shape[:2]
    if kind == 'shift_x':
        M = np.float32([[1, 0, value], [0, 1, 0]])
        return cv2.warpAffine(rgb, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    if kind == 'shift_y':
        M = np.float32([[1, 0, 0], [0, 1, value]])
        return cv2.warpAffine(rgb, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    if kind == 'brightness':
        return np.clip(rgb.astype(np.float32) * value, 0, 255).astype(np.uint8)
    if kind == 'rotate':
        M = cv2.getRotationMatrix2D((w / 2, h / 2), value, 1.0)
        return cv2.warpAffine(rgb, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    if kind == 'scale':
        M = cv2.getRotationMatrix2D((w / 2, h / 2), 0, value)
        return cv2.warpAffine(rgb, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    raise ValueError(kind)


CONDITIONS = [('original', 0), ('shift_x', -8), ('shift_x', 8), ('shift_y', -8),
              ('brightness', 0.8), ('brightness', 1.2), ('rotate', -3), ('rotate', 3),
              ('scale', 0.95), ('scale', 1.05)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--category', required=True)
    p.add_argument('--n', type=int, default=20)
    a = p.parse_args()
    seed_all(42)
    cat = a.category
    pipe = V2Pipeline(cat)
    cal = json.loads((ROOT / 'outputs/v2' / cat / 'experiment' / 'calibration.json').read_text())
    pipe.load_calibration(cal)
    paths = files(cat, 'validation')[:a.n]
    records = []
    for i, path in enumerate(paths):
        rgb = read_rgb(path)
        for kind, value in CONDITIONS:
            im = rgb if kind == 'original' else perturb(rgb, kind, value)
            r = pipe.finish(pipe.raw(im))
            records.append(dict(stem=path.stem, condition=kind, value=value,
                                scores={m: float(r['scores'][m]) for m in METHODS},
                                decisions={m: bool(r['scores'][m] > cal['thresholds'][m])
                                           for m in METHODS}))
        if (i + 1) % 5 == 0:
            print('stress', i + 1, len(paths), flush=True)
    summary = {}
    for m in METHODS:
        summary[m] = {}
        for kind, value in CONDITIONS:
            sel = [r for r in records if r['condition'] == kind and r['value'] == value]
            summary[m][f'{kind}_{value}'] = dict(
                fpr=float(np.mean([r['decisions'][m] for r in sel])),
                mean_score=float(np.mean([r['scores'][m] for r in sel])),
                n=len(sel))
    save_json(ROOT / 'outputs/v2' / cat / 'experiment' / 'robustness.json',
              dict(category=cat, n_images=len(paths), conditions=CONDITIONS,
                   methods=METHODS, summary=summary, records=records))
    print(json.dumps({m: {c: round(v['fpr'], 3) for c, v in summary[m].items()}
                      for m in ['C2', 'B2', 'F_mean']}, indent=2))


if __name__ == '__main__':
    main()
