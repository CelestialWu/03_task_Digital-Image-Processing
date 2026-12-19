"""Run CSAD's official Patch-Histogram key module on our composition maps.

Why this module: the full CSAD checkpoint is an 842 MB Google-Drive bundle and
the download repeatedly failed with SSL/timeout on this network.  The Patch
Histogram branch, however, is self-contained PyTorch code in the official repo
(models/onnx_model.py::FixedPatchClassDetector), so it can be run as-is.

Protocol (follows CSAD's load_torch_model / forward):
  * seg map: our merged component label map -> 256x256 one-hot (K classes + bg)
  * hist / patch_hist via the official static methods
  * Mahalanobis params fitted on normal TRAIN maps
  * score normalisation by trimmed (0.2-0.8) normal VALIDATION scores
  * test score = z(hist) + z(patch_hist)
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ['USE_TF'] = '0'
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'work/third_party/CSAD'))
import cv2
import joblib
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.common import ROOT, save_json, seed_all
from models.onnx_model import FixedPatchClassDetector

SPLITS = ['train', 'validation', 'test_good', 'logical', 'structural']
NC = 9  # 8 codebook labels + background


def onehot_map(label_map):
    m = label_map.copy()
    m[m < 0] = 8
    m = cv2.resize(m.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST)
    out = np.zeros((NC, 256, 256), np.float32)
    out[m, np.arange(256)[:, None], np.arange(256)[None, :]] = 1.0
    return out


def collect(cat, split, segmenter):
    d = ROOT / 'outputs/v2' / cat / 'features' / split
    hists, patch = [], []
    stems = []
    for p in sorted(d.glob('*.npz')):
        z = np.load(p)
        lm, comps, _ = segmenter.segment(z['can'], z['mask'].astype(bool),
                                         z['dino_can'].astype(np.float32))
        x = torch.from_numpy(onehot_map(lm))[None]
        h = FixedPatchClassDetector.histogram(x).squeeze(-1).numpy()
        ph = FixedPatchClassDetector.patch_histogram(x).squeeze(-1).numpy()
        hists.append(h[0]); patch.append(ph[0]); stems.append(p.stem)
    return np.stack(hists), np.stack(patch), stems


def mahal(u, mean, invcov):
    delta = u - mean
    return float(np.sqrt(max(delta.T @ invcov @ delta, 0.0)))


def fit_params(H, P):
    hm = H.mean(0); pm = P.mean(0)
    hi = np.linalg.pinv(np.cov(H, rowvar=False) + 1e-3 * np.eye(H.shape[1]))
    pi = np.linalg.pinv(np.cov(P, rowvar=False) + 1e-3 * np.eye(P.shape[1]))
    return hm, hi, pm, pi


def raw_scores(H, P, hm, hi, pm, pi):
    dh = np.array([mahal(h, hm, hi) for h in H])
    dp = np.array([mahal(p, pm, pi) for p in P])
    return dh, dp


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--category', required=True)
    a = p.parse_args()
    seed_all(42)
    cat = a.category
    t0 = time.perf_counter()
    deep = joblib.load(ROOT / 'outputs/v2' / cat / 'checkpoints' / 'deep.joblib')
    seg = deep.segmenter
    data = {}
    for s in SPLITS:
        data[s] = collect(cat, s, seg)
        print(cat, s, len(data[s][0]), round(time.perf_counter() - t0, 1), flush=True)

    Htr, Ptr, _ = data['train']
    hm, hi, pm, pi = fit_params(Htr, Ptr)
    dh_va, dp_va = raw_scores(*data['validation'][:2], hm, hi, pm, pi)
    # CSAD trims the 20%-80% band before mean/std
    def norm_stats(v):
        q, r = np.quantile(v, .2), np.quantile(v, .8)
        vv = v[(v > q) & (v < r)]
        if len(vv) < 2:
            vv = v
        return float(np.mean(vv)), float(max(np.std(vv), 1e-3))
    hm_va, hs_va = norm_stats(dh_va)
    pm_va, ps_va = norm_stats(dp_va)

    scores, rows = {}, []
    for s in ['test_good', 'logical', 'structural']:
        H, P, stems = data[s]
        dh, dp = raw_scores(H, P, hm, hi, pm, pi)
        sc = (dh - hm_va) / hs_va + (dp - pm_va) / ps_va
        scores[s] = sc
        for stem, v, a_, b_ in zip(stems, sc, dh, dp):
            rows.append(dict(stem=stem, split=s, score=float(v),
                             hist_score=float(a_), patch_hist_score=float(b_)))
    path = ROOT / 'outputs/v2' / cat / 'experiment' / 'csad_ph_predictions.csv'
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    y_log = [0] * len(scores['test_good']) + [1] * len(scores['logical'])
    y_str = [0] * len(scores['test_good']) + [1] * len(scores['structural'])
    res = dict(
        category=cat,
        module='CSAD models/onnx_model.py::FixedPatchClassDetector (official code)',
        input='our merged composition map, 256x256 one-hot, 9 classes',
        logical=float(roc_auc_score(y_log, list(scores['test_good']) + list(scores['logical']))),
        structural=float(roc_auc_score(y_str, list(scores['test_good']) + list(scores['structural']))),
        seconds=time.perf_counter() - t0,
        note='Full CSAD checkpoint download failed (Google Drive SSL/timeout); only the key module was run.')
    save_json(ROOT / 'outputs/v2' / cat / 'experiment' / 'csad_ph.json', res)
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
