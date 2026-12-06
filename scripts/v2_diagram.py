"""Concept diagrams for the V2 report: technical roadmap and V1/V2 architecture."""
import os
import sys
from pathlib import Path

os.environ['USE_TF'] = '0'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.common import ROOT

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
OUT = ROOT / 'outputs/v2/figures'
OUT.mkdir(parents=True, exist_ok=True)


def box(ax, x, y, w, h, text, color='#e8f0fe', edge='#3b6ea5'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.012,rounding_size=0.02',
                                facecolor=color, edgecolor=edge, linewidth=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=10, wrap=True)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=12,
                                 color='#555', linewidth=1.2))


def roadmap():
    fig, ax = plt.subplots(figsize=(12, 3.6), dpi=200)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    stages = [
        ('局部外观建模\nPatchCore / PaDiM', '正常 patch 记忆库\n最近邻距离', '#e8f0fe'),
        ('全局上下文\nGCAD / MVTec LOCO', '局部 + 全局双分支\n整图关系', '#fff4e5'),
        ('元件级表示\nComAD / CSAD / SALAD', '元件分割 / 组成图\n元件关系', '#e6f4ea'),
        ('本项目 V2', '前景规范化 + 组成图\n显式关系 + kNN', '#fce8e6'),
    ]
    w, h, gap = 0.21, 0.42, 0.035
    for i, (title, detail, color) in enumerate(stages):
        x = 0.02 + i * (w + gap)
        box(ax, x, 0.34, w, h, title, color)
        ax.text(x + w / 2, 0.20, detail, ha='center', va='center', fontsize=9, color='#444')
        if i < len(stages) - 1:
            arrow(ax, x + w + 0.004, 0.55, x + w + gap - 0.004, 0.55)
    ax.text(0.5, 0.92, '工业异常检测的技术发展：从局部外观到元件级关系', ha='center', fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_roadmap.png', bbox_inches='tight')
    plt.close(fig)


def architecture():
    fig, ax = plt.subplots(figsize=(13, 6.2), dpi=200)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    ax.text(0.25, 0.95, 'V1：整图视觉簇关系', ha='center', fontsize=13)
    ax.text(0.75, 0.95, 'V2：前景规范化 + 元件组成图 + 显式关系', ha='center', fontsize=13)

    v1 = [
        (0.03, 0.72, '原图 1700×850'),
        (0.03, 0.55, 'DINOv2 patch 特征'),
        (0.03, 0.38, 'KMeans K=8 视觉簇'),
        (0.03, 0.21, '簇占比 / 2×4 分区 / 质心差'),
        (0.03, 0.04, '正常模板 L1 → D1/D2/B2'),
    ]
    for i, (x, y, t) in enumerate(v1):
        box(ax, x, y, 0.44, 0.12, t, '#e8f0fe')
        if i:
            arrow(ax, x + 0.22, y + 0.145, x + 0.22, v1[i - 1][1] - 0.005)

    v2 = [
        (0.53, 0.78, '原图'),
        (0.53, 0.63, '前景掩膜 + 产品规范化'),
        (0.53, 0.48, 'SLIC 超像素 + 凝聚合并 → 组成图'),
        (0.53, 0.33, '元件属性 + 元件关系 → 297 维描述子'),
        (0.53, 0.18, '正常样本库 kNN → C0/C1/C2'),
        (0.53, 0.03, '与传统分支融合 → F'),
    ]
    for i, (x, y, t) in enumerate(v2):
        box(ax, x, y, 0.44, 0.11, t, '#e6f4ea')
        if i:
            arrow(ax, x + 0.22, y + 0.125, x + 0.22, v2[i - 1][1] - 0.005)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_architecture.png', bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    roadmap()
    architecture()
    print('diagrams saved')
