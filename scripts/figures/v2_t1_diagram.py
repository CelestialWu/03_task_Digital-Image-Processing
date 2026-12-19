"""Figure for the course-knowledge mapping of the generic traditional branch T1."""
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

from src.common import ROOT
from src.v2_components import component_attributes
from src.v2_data import files, read_rgb
from src.v2_pipeline import V2Pipeline

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

PALETTE = np.array([[230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200],
                    [245, 130, 48], [145, 30, 180], [70, 240, 240], [240, 50, 230]])


def main():
    cat = 'splicing_connectors'
    pipe = V2Pipeline(cat)
    cal = ROOT / 'outputs/v2' / cat / 'experiment' / 'calibration.json'
    if cal.exists():
        pipe.load_calibration(json.loads(cal.read_text()))
    rgb = read_rgb(files(cat, 'logical')[0])
    p = pipe.prepare(rgb)
    can, mask, meta = p['can'], p['mcan'], p['meta']
    lm, comps = pipe.trad.quantizer.label_map(can, mask)
    attrs = component_attributes(can, lm, comps, pipe.trad.k)
    trad_pred, _ = pipe.trad.predict(can, mask, meta)

    comp_img = np.zeros((*lm.shape, 3), np.uint8)
    for i in range(pipe.trad.k):
        comp_img[lm == i] = PALETTE[i]
    comp_img[lm < 0] = 30
    blend = (0.5 * can + 0.5 * comp_img).astype(np.uint8)

    contour = can.copy()
    for c in attrs:
        x, y, w, h = c['bbox']
        cv2.rectangle(contour, (x, y), (x + w, y + h), (40, 220, 120), 1)
        cx, cy = int(c['centroid'][0]), int(c['centroid'][1])
        cv2.circle(contour, (cx, cy), 3, (255, 255, 255), -1)
    attrs_img = contour.copy()
    for c in attrs:
        cx, cy = int(c['centroid'][0]), int(c['centroid'][1])
        cv2.putText(attrs_img, f"L{c['label']} A{c['area']}", (max(0, cx - 20), max(10, cy - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1, cv2.LINE_AA)
    fg = can.copy().astype(np.float32)
    fg[mask] = 0.5 * fg[mask] + 0.5 * np.array([0, 255, 0])
    heat = trad_pred['heats']['T1'].astype(np.float32)
    heat = (heat - heat.min()) / max(heat.max() - heat.min(), 1e-6)
    heat_rgb = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    heat_img = (0.5 * can + 0.5 * heat_rgb).astype(np.uint8)

    panels = [('① 规范化产品', can), ('② 前景掩膜', fg.astype(np.uint8)),
              ('③ LAB 颜色量化 K=4', blend), ('④ 形态学 + 连通域', contour),
              ('⑤ 区域属性（标签/面积）', attrs_img), ('⑥ T1 异常热图', heat_img)]
    fig, axes = plt.subplots(2, 3, figsize=(13, 5.4), dpi=200)
    for ax, (title, img) in zip(axes.ravel(), panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=12)
        ax.set_axis_off()
    fig.tight_layout(pad=0.5)
    out = ROOT / 'outputs/v2/figures/fig_t1_pipeline.png'
    fig.savefig(out, bbox_inches='tight', dpi=200)
    plt.close(fig)
    print('saved', out, 'components', len(comps))
    print(json.dumps([dict(label=c['label'], area=c['area'],
                           bbox=c['bbox'], centroid=[round(v, 1) for v in c['centroid']])
                      for c in attrs], ensure_ascii=False)[:800])


if __name__ == '__main__':
    main()
