"""V2 qualitative figures: foreground, canonical frame, composition map,
relation graph, anomaly heatmaps and normal/abnormal comparisons."""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ['USE_TF'] = '0'
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from src.common import ROOT, seed_all
from src.v2_data import files, read_rgb
from src.v2_pipeline import V2Pipeline

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

PALETTE = np.array([
    [230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200],
    [245, 130, 48], [145, 30, 180], [70, 240, 240], [240, 50, 230],
])


def load_cached(pipe, cat, split, stem):
    p = ROOT / 'outputs/v2' / cat / 'features' / split / (stem + '.npz')
    if p.exists():
        z = np.load(p)
        return dict(can=z['can'], mcan=z['mask'].astype(bool),
                    meta=json.loads(str(z['meta'])), info=json.loads(str(z['info'])),
                    fcan=z['dino_can'].astype(np.float32),
                    fraw=z['dino_raw'].astype(np.float32),
                    rraw=z['resnet_raw'].astype(np.float32))
    folder = {'test_good': 'good', 'logical': 'logical_anomalies',
              'structural': 'structural_anomalies'}[split]
    rgb = read_rgb(ROOT / 'data/raw' / cat / 'test' / folder / (stem + '.png'))
    prepared = pipe.prepare(rgb)
    return dict(can=prepared['can'], mcan=prepared['mcan'], meta=prepared['meta'],
                info=prepared['info'],
                fcan=pipe._extractor('dino')(prepared['can']),
                fraw=pipe._extractor('dino')(prepared['rgb']),
                rraw=pipe._extractor('resnet')(prepared['rgb']))


def composition_rgb(label_map, k=8):
    out = np.zeros((*label_map.shape, 3), np.uint8)
    for i in range(k):
        out[label_map == i] = PALETTE[i % len(PALETTE)]
    out[label_map < 0] = 40
    return out


def overlay(can, mask, color=(0, 255, 0), alpha=0.45):
    out = can.copy().astype(np.float32)
    out[mask] = (1 - alpha) * out[mask] + alpha * np.array(color)
    return out.astype(np.uint8)


def heat_rgb(can, heat, alpha=0.55):
    h = heat.astype(np.float32)
    h = (h - h.min()) / max(h.max() - h.min(), 1e-6)
    cm = cv2.applyColorMap((h * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    return ((1 - alpha) * can + alpha * cm).astype(np.uint8)


def relation_figure(can, comps):
    fig, ax = plt.subplots(figsize=(4.48, 2.24), dpi=200)
    ax.imshow(can)
    ax.set_axis_off()
    if comps:
        pts = np.array([c['centroid'] for c in comps], float)
        d = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
        np.fill_diagonal(d, np.inf)
        for i in range(len(pts)):
            order = np.argsort(d[i])[:2]
            for j in order:
                if i < j:
                    ax.plot([pts[i, 0], pts[j, 0]], [pts[i, 1], pts[j, 1]],
                            color='white', lw=1.2, alpha=0.8, zorder=2)
        for c in comps:
            ax.add_patch(Circle(c['centroid'], radius=max(6, np.sqrt(c['area']) / 6),
                                facecolor=PALETTE[c['label']] / 255, edgecolor='white',
                                lw=1.0, alpha=0.85, zorder=3))
    fig.tight_layout(pad=0)
    fig.canvas.draw()
    arr = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return arr


def make_case_figure(pipe, cat, split, stem, out_path):
    rec0 = load_cached(pipe, cat, split, stem)
    prepared = dict(can=rec0['can'], mcan=rec0['mcan'], meta=rec0['meta'], info=rec0['info'])
    rec = pipe.raw(prepared=prepared, fcan=rec0['fcan'], fraw=rec0['fraw'], rraw=rec0['rraw'])
    r = pipe.finish(rec)
    can = rec0['can']
    lm = rec['deep']['label_map']
    comps = rec['deep']['components']
    comp_img = (0.55 * can + 0.45 * composition_rgb(lm)).astype(np.uint8)
    rel = relation_figure(can, comps)
    panels = [
        ('原图', can),
        ('前景掩膜', overlay(can, rec0['mcan'])),
        ('元件组成图', comp_img),
        ('元件关系图', rel),
        ('C2 异常热图', heat_rgb(can, r['maps']['C2'])),
        ('B2 基线热图', heat_rgb(can, cv2.resize(r['maps']['B2'], (can.shape[1], can.shape[0])))),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 5.2), dpi=200)
    for ax, (title, img) in zip(axes.ravel(), panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=12)
        ax.set_axis_off()
    fig.tight_layout(pad=0.5)
    fig.savefig(out_path, bbox_inches='tight', dpi=200)
    plt.close(fig)
    return dict(path=str(out_path), scores={k: float(v) for k, v in r['scores'].items()},
                components=len(comps), labels=sorted({c['label'] for c in comps}))


def make_category_grid(cat, out_path, per=1):
    splits = [('test_good', '正常'), ('logical', '逻辑异常'), ('structural', '结构异常')]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), dpi=180)
    for ax, (split, title) in zip(axes, splits):
        ps = files(cat, split)[:1]
        if ps:
            ax.imshow(cv2.resize(read_rgb(ps[0]), (448, 224)))
        ax.set_title(title, fontsize=12)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches='tight', dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--category', required=True)
    p.add_argument('--per', type=int, default=1)
    a = p.parse_args()
    seed_all(42)
    cat = a.category
    outdir = ROOT / 'outputs/v2' / cat / 'figures'
    outdir.mkdir(parents=True, exist_ok=True)
    pipe = V2Pipeline(cat)
    cal_path = ROOT / 'outputs/v2' / cat / 'experiment' / 'calibration.json'
    if cal_path.exists():
        pipe.load_calibration(json.loads(cal_path.read_text()))
    make_category_grid(cat, outdir / 'category_grid.png', per=a.per)
    info = []
    for split, tag in [('test_good', 'normal'), ('logical', 'logical'), ('structural', 'structural')]:
        for pth in files(cat, split)[:a.per]:
            info.append(make_case_figure(pipe, cat, split, pth.stem,
                                         outdir / f'case_{tag}_{pth.stem}.png'))
    (outdir / 'cases.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
