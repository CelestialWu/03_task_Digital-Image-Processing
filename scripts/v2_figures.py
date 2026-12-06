"""Quantitative V2 figures: cross-category AUROC, ablations, robustness."""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ['USE_TF'] = '0'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common import ROOT
from src.v2_data import CATEGORIES

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
NAMES = {'T0': '传统模板', 'T1': '传统组成', 'T2': '传统关系', 'C0': '元件组成',
         'C1': '元件几何', 'C2': '元件关系', 'B0': 'PatchCore-R18', 'B2': 'V1深度关系',
         'D0': '局部深度', 'F_mean': '传统+元件融合', 'F_max': '最大融合',
         'F_all': '三分支融合', 'F_deep': '深度集成'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--categories', nargs='*', default=list(CATEGORIES))
    a = p.parse_args()
    df = pd.read_csv(ROOT / 'outputs/v2/summary/image_metrics.csv')
    cats = [c for c in a.categories if c in set(df.category)]
    out = ROOT / 'outputs/v2/figures'
    out.mkdir(parents=True, exist_ok=True)

    # 1. cross-category comparison
    methods = ['T2', 'C0', 'B2', 'F_mean', 'F_all']
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=200)
    for ax, group, title in [(axes[0], 'logical', '逻辑异常'), (axes[1], 'structural', '结构异常')]:
        w = 0.8 / len(methods)
        for i, m in enumerate(methods):
            vals = []
            for c in cats:
                r = df[(df.category == c) & (df.method == m) & (df.group == group)]
                vals.append(float(r.auroc.iloc[0]) if len(r) else np.nan)
            ax.bar(np.arange(len(cats)) + i * w - 0.4 + w / 2, vals, width=w,
                   label=NAMES.get(m, m))
        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels([CATEGORIES[c] for c in cats], fontsize=10)
        ax.set_ylim(0.4, 1.0)
        ax.set_ylabel('AUROC')
        ax.set_title(f'{title}：各方法图像级 AUROC')
        ax.axhline(0.5, color='gray', lw=0.7, ls='--')
        ax.legend(fontsize=8, ncol=2)
        ax.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / 'fig_cross_category.png', bbox_inches='tight')
    plt.close(fig)

    # 2. ablation
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), dpi=200)
    for ax, trio, title in [(axes[0], ['T0', 'T1', 'T2'], '传统分支消融'),
                            (axes[1], ['C0', 'C1', 'C2'], '深度元件分支消融')]:
        w = 0.8 / 2
        for i, group in enumerate(['logical', 'structural']):
            vals = []
            for m in trio:
                sub = df[(df.method == m) & (df.group == group)]
                vals.append(float(sub.auroc.mean()) if len(sub) else np.nan)
            ax.bar(np.arange(3) + i * w - 0.4 + w / 2, vals, width=w,
                   label='逻辑异常' if group == 'logical' else '结构异常')
        ax.set_xticks(range(3))
        ax.set_xticklabels([NAMES[m] for m in trio])
        ax.set_ylim(0.4, 1.0)
        ax.set_ylabel('跨类别平均 AUROC')
        ax.set_title(title)
        ax.legend(fontsize=9)
        ax.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / 'fig_ablation.png', bbox_inches='tight')
    plt.close(fig)

    # 3. robustness
    rob_cats = []
    for c in cats:
        pth = ROOT / 'outputs/v2' / c / 'experiment' / 'robustness.json'
        if pth.exists():
            rob_cats.append((c, json.loads(pth.read_text())))
    if rob_cats:
        cols = 2
        rows = int(np.ceil(len(rob_cats) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 4.2 * rows),
                                 dpi=200, squeeze=False)
        for idx, (c, r) in enumerate(rob_cats):
            ax = axes[idx // cols][idx % cols]
            primary = 'C0' if 'C0' in r['summary'] else 'C2'
            conds = [f"{k.split('_')[0]}:{k.split('_')[-1]}" for k in r['summary'][primary]]
            for m, style in [(primary, 'o-'), ('B2', 's--'), ('F_mean', '^-')]:
                vals = [r['summary'][m][k]['fpr'] for k in r['summary'][m]]
                ax.plot(range(len(vals)), vals, style, label=NAMES.get(m, m), lw=1.6)
            ax.set_xticks(range(len(conds)))
            ax.set_xticklabels(conds, rotation=45, ha='right', fontsize=8)
            ax.set_ylim(-0.02, 1.02)
            ax.set_ylabel('正常验证图像误报率')
            ax.set_title(f'{CATEGORIES[c]}：成像扰动下的误报率')
            ax.legend(fontsize=8)
            ax.grid(alpha=0.25)
        for idx in range(len(rob_cats), rows * cols):
            axes[idx // cols][idx % cols].set_axis_off()
        fig.tight_layout()
        fig.savefig(out / 'fig_robustness.png', bbox_inches='tight')
        plt.close(fig)
    print('figures saved to', out)


if __name__ == '__main__':
    main()
