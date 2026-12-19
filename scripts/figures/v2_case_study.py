"""Representative success/failure cases with ground-truth masks (V2.1).

For each category pick one logical anomaly that the component model scores
highly (success) and one that it misses (failure), then render:
original + GT contour, composition map, C0 heat, C2 heat.
"""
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
import pandas as pd
from PIL import Image

from src.common import ROOT
from src.v2_data import category_dir, masks_for, read_rgb
from src.v2_pipeline import V2Pipeline

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
PALETTE = np.array([[230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200],
                    [245, 130, 48], [145, 30, 180], [70, 240, 240], [240, 50, 230]])


def composition_rgb(lm):
    out = np.zeros((*lm.shape, 3), np.uint8)
    for i in range(len(PALETTE)):
        out[lm == i] = PALETTE[i]
    out[lm < 0] = 30
    return out


def heat_rgb(can, heat):
    h = heat.astype(np.float32)
    h = (h - h.min()) / max(h.max() - h.min(), 1e-6)
    cm = cv2.applyColorMap((h * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    return (0.45 * can + 0.55 * cm).astype(np.uint8)


def gt_mask(cat, path):
    ms = masks_for(cat, path)
    if not ms:
        return None, []
    with Image.open(path) as im:
        w, h = im.size
    union = np.zeros((h, w), bool)
    names = []
    cfg = {x['pixel_value']: x['defect_name']
           for x in json.loads((category_dir(cat) / 'defects_config.json').read_text())}
    for p in ms:
        m = np.array(Image.open(p).convert('L'))
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        for v in np.unique(m):
            if v:
                union |= m == v
                names.append(cfg.get(int(v), str(v)))
    return union, sorted(set(names))


def draw_gt(img, mask):
    out = img.copy()
    m = cv2.resize(mask.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (255, 40, 40), 2)
    return out


def main():
    for cat in ['splicing_connectors', 'screw_bag', 'breakfast_box', 'juice_bottle']:
        pipe = V2Pipeline(cat)
        cal = ROOT / 'outputs/v2' / cat / 'experiment' / 'calibration.json'
        pipe.load_calibration(json.loads(cal.read_text()))
        df = pd.read_csv(ROOT / 'outputs/v2' / cat / 'experiment' / 'predictions.csv',
                         dtype={'stem': str})
        c0 = df[(df.method == 'C0') & (df.label == 'logical_anomalies')].sort_values('score')
        picks = [('失败（低分）', c0.iloc[0]), ('成功（高分）', c0.iloc[-1])]
        for tag, row in picks:
            path = ROOT / row['path']
            rgb = read_rgb(path)
            raw = pipe.raw(rgb)
            r = pipe.finish(raw)
            can = raw['prepared']['can']
            gtm, names = gt_mask(cat, path)
            work = cv2.resize(rgb, (448, 224))
            gt_img = draw_gt(work, gtm) if gtm is not None else work
            comp = (0.5 * can + 0.5 * composition_rgb(raw['deep']['label_map'])).astype(np.uint8)
            panels = [('原图 + GT 标注', gt_img), ('元件组成图', comp),
                      ('C0 热图', heat_rgb(can, r['maps']['C0'])),
                      ('C2 热图', heat_rgb(can, r['maps']['C2']))]
            fig, axes = plt.subplots(1, 4, figsize=(15, 2.8), dpi=180)
            for ax, (t, img) in zip(axes, panels):
                ax.imshow(img); ax.set_title(t, fontsize=10); ax.set_axis_off()
            fig.suptitle(f"{cat} · {tag} · {'/'.join(names) if names else 'n/a'} · "
                         f"C0={row['score']:.2f}", fontsize=11)
            fig.tight_layout()
            out = ROOT / 'outputs/v2' / cat / 'figures' / f'case_study_{tag[:2]}.png'
            fig.savefig(out, bbox_inches='tight', dpi=180)
            plt.close(fig)
            print('saved', out, 'C0', round(row['score'], 3), names, flush=True)


if __name__ == '__main__':
    main()
