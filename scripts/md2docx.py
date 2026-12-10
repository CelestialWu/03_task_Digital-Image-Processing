"""Minimal Markdown -> DOCX converter for the V2 report.

Supports: #/##/### headings, paragraphs with **bold**, unordered lists,
pipe tables, images with captions, horizontal rules as page breaks.
"""
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor


def clean_inline(text):
    return text.replace('`', '')


def add_bold_runs(par, text):
    text = clean_inline(text)
    for i, part in enumerate(re.split(r'(\*\*[^*]+\*\*)', text)):
        if not part:
            continue
        if part.startswith('**') and part.endswith('**'):
            run = par.add_run(part[2:-2])
            run.bold = True
        else:
            par.add_run(part)


def main(md_path, out_path, root):
    root = Path(root)
    doc = Document()
    style = doc.styles['Normal']
    style.font.name = '宋体'
    style.font.size = Pt(10.5)
    style.paragraph_format.line_spacing = 1.35
    style.paragraph_format.space_after = Pt(4)

    lines = Path(md_path).read_text(encoding='utf-8').splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue
        if line.strip() == '---':
            doc.add_page_break()
            i += 1
            continue
        m = re.match(r'^(#{1,3})\s+(.*)$', line)
        if m:
            level = len(m.group(1))
            doc.add_heading(m.group(2).strip(), level=0 if level == 1 else level - 0)
            i += 1
            continue
        if line.startswith('|') and i + 1 < len(lines) and set(lines[i + 1].replace('|', '').strip()) <= set('-: '):
            header = [c.strip() for c in line.strip('|').split('|')]
            i += 2
            rows = []
            while i < len(lines) and lines[i].startswith('|'):
                rows.append([c.strip() for c in lines[i].strip('|').split('|')])
                i += 1
            table = doc.add_table(rows=1, cols=len(header))
            table.style = 'Light Grid Accent 1'
            for j, h in enumerate(header):
                cell = table.rows[0].cells[j]
                cell.text = ''
                add_bold_runs(cell.paragraphs[0], h)
                for run in cell.paragraphs[0].runs:
                    run.font.size = Pt(9)
                    run.bold = True
            for row in rows:
                cells = table.add_row().cells
                for j, val in enumerate(row[:len(header)]):
                    cells[j].text = ''
                    add_bold_runs(cells[j].paragraphs[0], val)
                    for run in cells[j].paragraphs[0].runs:
                        run.font.size = Pt(9)
            doc.add_paragraph()
            continue
        m = re.match(r'^!\[([^\]]*)\]\(([^)]+)\)\s*$', line.strip())
        if m:
            caption, rel = m.group(1), m.group(2)
            img = (root / rel).resolve()
            if img.exists():
                doc.add_picture(str(img), width=Cm(16.5))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                cap = doc.add_paragraph(caption)
                cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in cap.runs:
                    run.italic = True
                    run.font.size = Pt(9)
                    run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
            else:
                doc.add_paragraph(f'[缺少图片：{rel}]')
            i += 1
            continue
        if line.startswith(('- ', '* ')):
            while i < len(lines) and lines[i].startswith(('- ', '* ')):
                par = doc.add_paragraph(style='List Bullet')
                add_bold_runs(par, lines[i][2:].strip())
                i += 1
            continue
        m = re.match(r'^(\d+)\.\s+(.*)$', line)
        if m:
            par = doc.add_paragraph()
            par.paragraph_format.left_indent = Cm(0.6)
            add_bold_runs(par, f'{m.group(1)}. {m.group(2)}')
            i += 1
            continue
        if line.startswith('> '):
            par = doc.add_paragraph()
            par.paragraph_format.left_indent = Cm(0.6)
            run = par.add_run(clean_inline(line[2:]))
            run.italic = True
            run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
            i += 1
            continue
        par = doc.add_paragraph()
        add_bold_runs(par, line.strip())
        i += 1
    doc.save(out_path)
    print('saved', out_path)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else '.')
