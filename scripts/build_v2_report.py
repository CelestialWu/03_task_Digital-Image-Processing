"""Assemble the V2 report: inject tables and render DOCX."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import ROOT
from src.v2_data import CATEGORIES

REPORT = ROOT / 'deliverables/report_v2/report_v2.md'
OUT_MD = ROOT / 'deliverables/report_v2/实验四_工业逻辑异常检测报告_V2.md'
OUT_DOCX = ROOT / 'deliverables/report_v2/实验四_工业逻辑异常检测报告_V2.docx'


def robustness_table():
    lines = []
    for cat, name in CATEGORIES.items():
        p = ROOT / 'outputs/v2' / cat / 'experiment' / 'robustness.json'
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        methods = [m for m in ['C2', 'C0', 'B2', 'F_mean'] if m in r['summary']]
        lines.append(f'**{name}（{cat}）**：20 张正常验证图，报告误报率。\n')
        lines.append('| 条件 | ' + ' | '.join(methods) + ' |')
        lines.append('|---|' + '---:|' * len(methods))
        for cond in r['summary'][methods[0]]:
            row = [f"{cond.replace('_', ' ')}"]
            for m in methods:
                row.append(f"{r['summary'][m][cond]['fpr']:.2f}")
            lines.append('| ' + ' | '.join(row) + ' |')
        lines.append('')
    return '\n'.join(lines)


def localization_table():
    lines = []
    for cat, name in CATEGORIES.items():
        p = ROOT / 'outputs/v2' / cat / 'experiment' / 'localization_metrics.json'
        if not p.exists():
            continue
        r = json.loads(p.read_text())['results']
        lines.append(f'**{name}（{cat}）**\n')
        lines.append('| 方法 | 逻辑 sPRO@FPR5% | 逻辑像素 AUROC | 结构 sPRO@FPR5% | 结构像素 AUROC |')
        lines.append('|---|---:|---:|---:|---:|')
        for m in ['T2', 'C0', 'D0', 'B2', 'F_mean']:
            if m not in r['logical']:
                continue
            lines.append(f"| {m} | {r['logical'][m]['spro_auc05_reimplemented']:.3f} | "
                         f"{r['logical'][m]['pixel_auroc']:.3f} | "
                         f"{r['structural'][m]['spro_auc05_reimplemented']:.3f} | "
                         f"{r['structural'][m]['pixel_auroc']:.3f} |")
        lines.append('')
    return '\n'.join(lines)


def canon_table():
    lines = []
    for cat, name in CATEGORIES.items():
        p = ROOT / 'outputs/v2' / cat / 'experiment' / 'canon_ablation.json'
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        lines.append(f'**{name}（{cat}）**：20 张正常验证图，B2 分数，报告误报率。\n')
        lines.append('| 条件 | 原始输入 | 规范化输入 |')
        lines.append('|---|---:|---:|')
        for cond in r['summary']['raw']:
            lines.append(f"| {cond.replace('_', ' ')} | "
                         f"{r['summary']['raw'][cond]['fpr']:.2f} | "
                         f"{r['summary']['canon'][cond]['fpr']:.2f} |")
        lines.append('')
    return '\n'.join(lines)


def main():
    text = REPORT.read_text(encoding='utf-8')
    tables = (ROOT / 'outputs/v2/summary/tables.md').read_text(encoding='utf-8')
    text = text.replace('{{TABLES}}', tables)
    text = text.replace('{{ROBUSTNESS}}', robustness_table())
    text = text.replace('{{LOCALIZATION}}', localization_table())
    text = text.replace('{{CANON}}', canon_table())
    OUT_MD.write_text(text, encoding='utf-8')
    print('wrote', OUT_MD)
    from scripts.md2docx import main as md2docx
    md2docx(str(OUT_MD), str(OUT_DOCX), str(ROOT))
    print('wrote', OUT_DOCX)


if __name__ == '__main__':
    main()
