"""Module-2 diagnostic probe (V2.1).

Questions:
  1. merge ablation: no merge (tau=0), partial (0.15), full (0.30);
  2. dual-layer feature: fine K=8 cluster occupancy + merged component C0.

Purpose: test the *explanation* of the negative result, not tune on test labels.
Breakfast/juice test sets were already analysed in V2, so these numbers are
exploratory.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ['USE_TF'] = '0'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

from src.common import ROOT, save_json, seed_all
from src.deep import DeepNormal, encode_structure
from src.v2_components import Segmenter, component_attributes, describe
from src.v2_model import CompositionModel

SPLITS = ['train', 'validation', 'test_good', 'logical', 'structural']


def load_split(cat, split):
    d = ROOT / 'outputs/v2' / cat / 'features' / split
    items, fcan = [], []
    for p in sorted(d.glob('*.npz')):
        z = np.load(p)
        items.append((z['can'], z['mask'].astype(bool), json.loads(str(z['meta']))))
        fcan.append(z['dino_can'].astype(np.float32))
    return items, np.stack(fcan)


def c0_descriptors(seg, items, feats):
    out, names, counts = [], None, []
    for (can, mask, meta), f in zip(items, feats):
        lm, comps, _ = seg.segment(can, mask, f)
        attrs = component_attributes(can, lm, comps, 8)
        d, names, _ = describe(attrs, lm, meta, 8)
        out.append(d)
        counts.append(len(comps))
    return np.stack(out), names, float(np.mean(counts))


def fine_occupancy(model, feats):
    out = []
    for f in feats:
        _, hist, rel = encode_structure(f, model.kmeans)
        out.append(np.r_[hist, rel[:64]])  # global + 2x4 occupancy
    return np.stack(out)


def auc(normal, pos):
    y = [0] * len(normal) + [1] * len(pos)
    return float(roc_auc_score(y, list(normal) + list(pos)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--category', required=True)
    a = p.parse_args()
    seed_all(42)
    cat = a.category
    t0 = time.perf_counter()
    data = {s: load_split(cat, s) for s in SPLITS}
    print(cat, {s: len(v[0]) for s, v in data.items()}, flush=True)
    deep_model = joblib.load(ROOT / 'outputs/v2' / cat / 'checkpoints' / 'deep.joblib')
    out = dict(category=cat, protocol='exploratory: test sets already analysed in V2',
               merge_ablation={}, dual={})

    for tau in [0.0, 0.15, 0.30]:
        seg = Segmenter(k=8, merge_cost=tau)
        seg.centroids = deep_model.segmenter.centroids
        descs, names, ncomp = {}, None, {}
        for s in SPLITS:
            items, feats = data[s]
            d, names, n = c0_descriptors(seg, items, feats)
            descs[s] = d
            ncomp[s] = n
        m = CompositionModel().fit(descs['train'], names)
        sc = {s: np.array([m.score(d)['c0'] for d in descs[s]]) for s in SPLITS}
        res = dict(logical=auc(sc['test_good'], sc['logical']),
                   structural=auc(sc['test_good'], sc['structural']),
                   mean_components=ncomp)
        out['merge_ablation'][f'tau_{tau}'] = res
        print('tau', tau, {k: (round(v, 4) if isinstance(v, float) else v)
                           for k, v in res.items()}, flush=True)

    fine_model = DeepNormal().fit(data['train'][1], seed=42, k=8, bank=512)
    add = {s: fine_occupancy(fine_model, data[s][1]) for s in SPLITS}
    seg = Segmenter(k=8, merge_cost=0.30)
    seg.centroids = deep_model.segmenter.centroids
    descs, names = {}, None
    for s in SPLITS:
        d, names, _ = c0_descriptors(seg, data[s][0], data[s][1])
        descs[s] = d
    for label, use_fine in [('c0_only', False), ('c0_plus_fine', True)]:
        D = {s: np.c_[descs[s], add[s]] if use_fine else descs[s] for s in SPLITS}
        n = names + [f'fine[{i}]' for i in range(add['train'].shape[1])] if use_fine else names
        m = CompositionModel().fit(D['train'], n)
        sc = {s: np.array([m.score(d)['c0'] for d in D[s]]) for s in SPLITS}
        out['dual'][label] = dict(logical=auc(sc['test_good'], sc['logical']),
                                  structural=auc(sc['test_good'], sc['structural']))
        print(label, out['dual'][label], flush=True)

    out['seconds'] = time.perf_counter() - t0
    save_json(ROOT / 'outputs/v2' / cat / 'experiment' / 'module2_probe.json', out)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
