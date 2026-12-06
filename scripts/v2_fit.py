"""Fit V2 models (traditional + deep) and the V1 raw deep baselines per category."""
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

from src.common import ROOT, relative, save_json, seed_all, sha256
from src.deep import DeepNormal, coreset
from src.v2_data import category_dir, files
from src.v2_deep import DeepV2
from src.v2_traditional import TraditionalV2

FEAT = ROOT / 'outputs/v2'


def load(cat, split, with_path=False):
    d = FEAT / cat / 'features' / split
    paths = sorted(d.glob('*.npz'))
    items, fcan, fraw, rraw, names = [], [], [], [], []
    for p in paths:
        z = np.load(p)
        items.append((z['can'], z['mask'].astype(bool), json.loads(str(z['meta']))))
        fcan.append(z['dino_can'].astype(np.float32))
        fraw.append(z['dino_raw'].astype(np.float32))
        rraw.append(z['resnet_raw'].astype(np.float32))
        names.append(p.stem)
    return items, np.stack(fcan), np.stack(fraw), np.stack(rraw), names


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--category', required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--k', type=int, default=8)
    p.add_argument('--proto', type=int, default=24)
    p.add_argument('--bank', type=int, default=512)
    p.add_argument('--superpixels', type=int, default=160)
    a = p.parse_args()
    seed_all(a.seed)
    cat = a.category
    start = time.perf_counter()
    items, fcan, fraw, rraw, names = load(cat, 'train')
    print(f'{cat}: train {len(items)}', flush=True)
    ck = FEAT / cat / 'checkpoints'
    ck.mkdir(parents=True, exist_ok=True)

    trad = TraditionalV2(k=4, seed=a.seed, n_proto=a.proto).fit(items)
    joblib.dump(trad, ck / 'traditional.joblib', compress=3)
    print('traditional fitted', round(time.perf_counter() - start, 1), flush=True)

    deep = DeepV2(k=a.k, seed=a.seed, n_proto=a.proto,
                  n_superpixels=a.superpixels).fit(fcan, items, names)
    joblib.dump(deep, ck / 'deep.joblib', compress=3)
    print('deep fitted', round(time.perf_counter() - start, 1), flush=True)

    v1 = DeepNormal().fit(fraw, seed=a.seed, k=a.k, bank=a.bank)
    joblib.dump(v1, ck / 'v1_deep.joblib', compress=3)
    mem = coreset(rraw, a.bank, a.seed)
    joblib.dump(mem, ck / 'v1_resnet.joblib', compress=3)
    print('v1 baselines fitted', round(time.perf_counter() - start, 1), flush=True)

    save_json(ROOT / 'outputs/logs' / f'v2_fit_{cat}.json', dict(
        category=cat, seed=a.seed, k=a.k, proto=a.proto, bank=a.bank,
        superpixels=a.superpixels, train_images=len(items),
        seconds=time.perf_counter() - start,
        checkpoints={x.name: sha256(x) for x in ck.glob('*.joblib')}))
    print('done', round(time.perf_counter() - start, 1), flush=True)


if __name__ == '__main__':
    main()
