"""Aggregate V2 per-category results into tables (CSV / Markdown / JSON)."""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ['USE_TF'] = '0'
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pandas as pd

from src.common import ROOT, save_json
from src.v2_data import CATEGORIES, audit_category

NAMES = {
    'T0': '传统模板', 'T1': '传统组成', 'T2': '传统关系',
    'C0': '元件组成', 'C1': '元件几何', 'C2': '元件关系',
    'B0': 'PatchCore-R18', 'B1': 'V1局部+组成', 'B2': 'V1局部+关系',
    'D0': '局部深度', 'D1': 'V1组成', 'D2': 'V1关系',
    'F_mean': '传统+元件融合', 'F_max': '最大值融合', 'F_all': '三分支融合', 'F_deep': '深度集成',
    'F_w30': '偏深度融合', 'F_w70': '偏传统融合',
}
ORDER = ['T0', 'T1', 'T2', 'C0', 'C1', 'C2', 'B0', 'D0', 'B1', 'B2', 'D1', 'D2',
         'F_mean', 'F_max', 'F_all', 'F_deep']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--categories', nargs='*', default=list(CATEGORIES))
    a = p.parse_args()
    out = ROOT / 'outputs/v2/summary'
    out.mkdir(parents=True, exist_ok=True)
    rows, loc_rows, audit = [], [], {}
    available = []
    for cat in a.categories:
        metrics_path = ROOT / 'outputs/v2' / cat / 'experiment' / 'image_metrics.json'
        if not metrics_path.exists():
            continue
        available.append(cat)
        audit[cat] = audit_category(cat)
        met = json.loads(metrics_path.read_text())
        for m, groups in met.items():
            for g, v in groups.items():
                rows.append(dict(category=cat, method=m, method_name=NAMES.get(m, m),
                                 group=g, auroc=v['auroc'], ap=v['ap'], fpr=v['fpr'],
                                 recall=v['recall'], f1=v['f1'], threshold=v['threshold']))
        loc_path = ROOT / 'outputs/v2' / cat / 'experiment' / 'localization_metrics.json'
        if loc_path.exists():
            loc = json.loads(loc_path.read_text())['results']
            for g, methods in loc.items():
                for m, v in methods.items():
                    loc_rows.append(dict(category=cat, method=m, method_name=NAMES.get(m, m),
                                         group=g, spro=v['spro_auc05_reimplemented'],
                                         pixel_auroc=v['pixel_auroc'], iou=v['iou']))
    df = pd.DataFrame(rows)
    df.to_csv(out / 'image_metrics.csv', index=False)
    loc = pd.DataFrame(loc_rows)
    loc.to_csv(out / 'localization_metrics.csv', index=False)

    # Markdown table per category (logical / structural)
    lines = []
    for cat in available:
        lines.append(f'### {cat}（{CATEGORIES[cat]}）\n')
        sub = df[df.category == cat]
        piv = sub.pivot_table(index='method', columns='group', values='auroc')
        present = [m for m in ORDER if m in piv.index]
        lines.append('| 方法 | 逻辑异常 AUROC | 结构异常 AUROC | 全部异常 AUROC |')
        lines.append('|---|---:|---:|---:|')
        for m in present:
            r = piv.loc[m]
            lines.append(f'| {NAMES.get(m, m)} ({m}) | {r.get("logical", float("nan")):.4f} '
                         f'| {r.get("structural", float("nan")):.4f} | {r.get("all", float("nan")):.4f} |')
        lines.append('')
    # cross-category mean
    if len(available) > 1:
        lines.append('### 跨类别均值\n')
        lines.append('| 方法 | 逻辑异常 AUROC 均值 | 结构异常 AUROC 均值 |')
        lines.append('|---|---:|---:|')
        mean = df.groupby(['method', 'group'])['auroc'].mean().unstack()
        for m in [m for m in ORDER if m in mean.index]:
            lines.append(f'| {NAMES.get(m, m)} ({m}) | {mean.loc[m].get("logical", float("nan")):.4f} '
                         f'| {mean.loc[m].get("structural", float("nan")):.4f} |')
    (out / 'tables.md').write_text('\n'.join(lines), encoding='utf-8')
    save_json(out / 'audit.json', audit)
    save_json(out / 'summary.json', dict(categories=available, audit=audit,
                                         n_rows=len(df)))
    print('\n'.join(lines))
    print('saved to', out)


if __name__ == '__main__':
    main()
