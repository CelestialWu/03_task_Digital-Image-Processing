"""Localization evaluation for V2 methods (independent sPRO reimplementation).

Protocol copied from the V1 evaluator so the two are comparable: original
1700x850 masks, independent mask/value regions, full-resolution predictions,
4096-bin numerical approximation.  NOT official MVTec evaluator output.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cv2
import numpy as np
import pandas as pd
from PIL import Image

from src.common import ROOT, save_json
from src.metrics import histogram_curve, partial_area, saturation_overlap
from src.v2_data import category_dir

METHODS = ['T2', 'C0', 'D0', 'B2', 'F_mean']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--category', required=True)
    p.add_argument('--bins', type=int, default=4096)
    a = p.parse_args()
    cat = a.category
    out = ROOT / 'outputs/v2' / cat / 'experiment'
    df = pd.read_csv(out / 'predictions.csv')
    cal = json.loads((out / 'calibration.json').read_text())
    cfg_path = category_dir(cat) / 'defects_config.json'
    config = {}
    if cfg_path.exists():
        config = {int(x['pixel_value']): x for x in json.loads(cfg_path.read_text())}

    unique = df[df.method == 'T2'].to_dict('records')
    maximum = {m: 0.0 for m in METHODS}
    for row in unique:
        with np.load(ROOT / row['map_path']) as data:
            for m in METHODS:
                if m in data:
                    maximum[m] = max(maximum[m], float(data[m].max()))

    def empty():
        return {m: dict(pos=np.zeros(a.bins), neg=np.zeros(a.bins), spro=np.zeros(a.bins + 1),
                        regions=0, tp=0, fp=0, fn=0) for m in METHODS}

    groups = {g: empty() for g in ['all', 'logical', 'structural']}
    capped = []
    for i, row in enumerate(unique):
        image_path = ROOT / row['path']
        with Image.open(image_path) as im:
            w, h = im.size
        masks = []
        if row['label'] != 'good':
            d = category_dir(cat) / 'ground_truth' / row['label'] / image_path.stem
            masks = sorted(d.glob('*.png')) if d.exists() else []
        union = np.zeros((h, w), bool)
        regions = []
        for path in masks:
            mask = np.array(Image.open(path).convert('L'))
            for value in np.unique(mask):
                if value == 0:
                    continue
                region = mask == value
                union |= region
                if int(value) in config:
                    cfg = config[int(value)]
                    sat = cfg['saturation_threshold'] * (region.sum() if cfg['relative_saturation'] else 1)
                    if sat > region.sum():
                        capped.append(dict(path=str(path.relative_to(ROOT)), value=int(value)))
                    regions.append((region, min(float(sat), float(region.sum()))))
                else:
                    regions.append((region, float(region.sum())))
        gs = ['all', 'logical', 'structural'] if row['label'] == 'good' else \
            ['all', 'logical' if row['label'] == 'logical_anomalies' else 'structural']
        with np.load(ROOT / row['map_path']) as data:
            for method in METHODS:
                if method not in data:
                    continue
                heat = cv2.resize(data[method].astype('float32'), (w, h), interpolation=cv2.INTER_LINEAR)
                bins = np.minimum((np.clip(heat / max(maximum[method], 1e-8), 0, 1) * (a.bins - 1)).astype('int32'), a.bins - 1)
                pos = np.bincount(bins[union], minlength=a.bins)
                neg = np.bincount(bins[~union], minlength=a.bins)
                spro = np.zeros(a.bins + 1)
                for region, sat in regions:
                    rh = np.bincount(bins[region], minlength=a.bins)
                    spro += saturation_overlap(np.r_[0, np.cumsum(rh[::-1])], sat)
                thr = cal['pixel_thresholds'].get(method) if method != 'F_mean' else \
                    cal['pixel_thresholds']['C2']
                pred = heat > thr
                tp = int((pred & union).sum()); fp = int((pred & ~union).sum()); fn = int((~pred & union).sum())
                for group in gs:
                    d = groups[group][method]
                    d['pos'] += pos; d['neg'] += neg; d['spro'] += spro
                    d['regions'] += len(regions); d['tp'] += tp; d['fp'] += fp; d['fn'] += fn
        if (i + 1) % 25 == 0:
            print('localization', i + 1, len(unique), flush=True)

    results = {}
    for group in groups:
        results[group] = {}
        for method, d in groups[group].items():
            fpr = np.r_[0, np.cumsum(d['neg'][::-1])] / max(d['neg'].sum(), 1)
            overlap = d['spro'] / max(d['regions'], 1)
            results[group][method] = dict(
                **histogram_curve(d['pos'], d['neg']),
                spro_auc05_reimplemented=partial_area(fpr, overlap),
                iou=float(d['tp'] / max(d['tp'] + d['fp'] + d['fn'], 1)),
                dice=float(2 * d['tp'] / max(2 * d['tp'] + d['fp'] + d['fn'], 1)),
                regions=d['regions'])
    save_json(out / 'localization_metrics.json', dict(
        protocol='Original masks, independent regions; V2 maps warped from canonical '
                 '448x224; 4096-bin approximation; independent sPRO; NOT official output',
        bins=a.bins, fpr_limit=.05, saturation_caps=capped, results=results))
    print(json.dumps({g: {m: round(v['spro_auc05_reimplemented'], 4) for m, v in ms.items()}
                      for g, ms in results.items()}), flush=True)


if __name__ == '__main__':
    main()
