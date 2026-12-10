"""Build the V2 presentation (16:9) with python-pptx."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

from src.common import ROOT

OUT = ROOT / 'deliverables/presentation_v2/实验四_工业逻辑异常检测汇报_V2.pptx'
OUT.parent.mkdir(parents=True, exist_ok=True)
FIG = ROOT / 'outputs/v2/figures'

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
TITLE = prs.slide_layouts[0]
DARK = RGBColor(0x1f, 0x2a, 0x37)
ACCENT = RGBColor(0x1f, 0x6f, 0xeb)
GRAY = RGBColor(0x55, 0x5f, 0x6d)


def add_title(text, sub=None):
    s = prs.slides.add_slide(TITLE)
    s.shapes.title.text = text
    s.shapes.title.text_frame.paragraphs[0].font.size = Pt(32)
    if sub:
        s.placeholders[1].text = sub
        for p in s.placeholders[1].text_frame.paragraphs:
            p.font.size = Pt(16)
            p.font.color.rgb = GRAY
    return s


def bullets(title, items, size=18):
    s = prs.slides.add_slide(BLANK)
    tb = s.shapes.add_textbox(Inches(0.7), Inches(0.45), Inches(11.9), Inches(0.8))
    p = tb.text_frame.paragraphs[0]
    p.text = title
    p.font.size = Pt(28); p.font.bold = True; p.font.color.rgb = DARK
    body = s.shapes.add_textbox(Inches(0.8), Inches(1.45), Inches(11.8), Inches(5.6))
    tf = body.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        par.text = '• ' + item
        par.font.size = Pt(size)
        par.font.color.rgb = GRAY
        par.space_after = Pt(10)
    return s


def image_slide(title, img, caption=None, left=0.7, top=1.35, width=11.9):
    s = prs.slides.add_slide(BLANK)
    tb = s.shapes.add_textbox(Inches(0.7), Inches(0.4), Inches(11.9), Inches(0.8))
    p = tb.text_frame.paragraphs[0]
    p.text = title
    p.font.size = Pt(26); p.font.bold = True; p.font.color.rgb = DARK
    if img.exists():
        s.shapes.add_picture(str(img), Inches(left), Inches(top), width=Inches(width))
    if caption:
        cb = s.shapes.add_textbox(Inches(0.7), Inches(6.85), Inches(11.9), Inches(0.5))
        cp = cb.text_frame.paragraphs[0]
        cp.text = caption
        cp.font.size = Pt(12); cp.font.color.rgb = GRAY
    return s


def table_slide(title, header, rows, size=12):
    s = prs.slides.add_slide(BLANK)
    tb = s.shapes.add_textbox(Inches(0.7), Inches(0.4), Inches(11.9), Inches(0.8))
    p = tb.text_frame.paragraphs[0]
    p.text = title
    p.font.size = Pt(26); p.font.bold = True; p.font.color.rgb = DARK
    shape = s.shapes.add_table(len(rows) + 1, len(header), Inches(0.7), Inches(1.35),
                               Inches(11.9), Inches(0.4 * (len(rows) + 1)))
    table = shape.table
    for j, h in enumerate(header):
        cell = table.cell(0, j)
        cell.text = h
        for par in cell.text_frame.paragraphs:
            par.font.size = Pt(size); par.font.bold = True
    for i, row in enumerate(rows, 1):
        for j, v in enumerate(row):
            cell = table.cell(i, j)
            cell.text = str(v)
            for par in cell.text_frame.paragraphs:
                par.font.size = Pt(size)
    return s


# ---- slides ----
add_title('面向工业装配场景的逻辑异常检测与可解释定位',
          'V2：前景规范化 · 元件组成图 · 显式关系 · 四场景验证\n数字图像处理 实验四')

bullets('研究问题', [
    '工业质检不只关心“有没有划痕”，还关心“零件数量、颜色、位置、组合关系对不对”。',
    '后者叫逻辑异常：局部纹理完全正常，但整体结构不符合规则。',
    '只用正常样本建模，是产线上最现实的设定。',
    'V1 只做了接线连接器；V2 扩展到四个类别，并尝试把“视觉簇”升级为“元件组成图”。',
])

bullets('V1 的三个具体问题', [
    '场景单一：传统特征为接线连接器定制，不能说明能迁移到其他产品。',
    '深度方案怕拍摄变化：正常图左移 8 像素，误报率从 5% 升到 40%；旋转 3° 时接近 100%。',
    '视觉簇不等于物理元件：KMeans 簇可能混入背景和不同零件的相似区域。',
])

image_slide('技术路线：从局部外观到元件级关系', FIG / 'fig_roadmap.png',
            '借鉴 CSAD(BMVC 2024) 的元件分割 + Patch Histogram，SALAD(ICCV 2025) 的 composition map。')

table_slide('先进开源方法：CSAD 实际引入记录',
            ['项目', '内容'],
            [['仓库 / 提交', 'Tokichan/CSAD · d46cf85（Apache-2.0）'],
             ['完整权重', 'Google Drive 842 MB，多轮 SSL/超时，未跑通'],
             ['实际运行', '官方 FixedPatchClassDetector（Patch Histogram 分支）'],
             ['输入适配', '我们的组成图 → 256×256 one-hot（8 类+背景）'],
             ['结论', 'PH 分数 ≈ 我们的 C0 kNN，瓶颈在表示层']],
            size=12)

table_slide('CSAD-PH vs 我们的元件组成（逻辑 AUROC）',
            ['类别', 'CSAD-PH', '我们的 C0', 'V1 B2'],
            [['早餐盒', '0.811', '0.812', '0.950'],
             ['果汁瓶', '0.731', '0.769', '0.849'],
             ['螺丝袋', '0.582', '0.575', '0.600']],
            size=13)

image_slide('V1 与 V2 的算法结构', FIG / 'fig_architecture.png',
            '传统与深度两条路线都保留；元件模型是深度路线内部的升级，融合是额外方案。')

bullets('模块一：前景提取与产品规范化', [
    '边界背景建模：LAB 色度 + HSV 饱和度 + 背景距离，三个经典线索取并集。',
    '不做开运算：导线只有 2–3 像素宽，开运算会整条删掉。',
    '按前景包围盒缩放并平移到 448×224，建立产品自身坐标系。',
    '保留包围盒宽高比与面积占比，真实尺寸异常仍可检测。',
    '目标：整体平移、旋转、尺度变化不再被当成异常。',
])

bullets('模块二：元件组成图与显式关系', [
    'SLIC 超像素 + 相邻区域凝聚合并：特征相似且颜色相似才合并。',
    '合并让“一条连续导线”保持为一个区域，而不是被码本切成几段。',
    '元件属性：标签、面积、质心、颜色、紧致度、边界接触。',
    '元件关系：标签对的位移、距离、面积比、邻接比例。',
    '297 维描述子 + 正常样本库 kNN；C0/C1/C2 为组成、几何、关系三级消融。',
])

image_slide('组成图与关系图示例（接线连接器）',
            ROOT / 'outputs/v2/splicing_connectors/figures/case_logical_000.png',
            '左：原图/前景/组成图；右：关系图/C2 热图/B2 基线热图。')

bullets('模块三：传统与深度融合', [
    '通用传统分支：LAB 颜色量化 + 形态学 + 连通域 + 同一描述子（T0/T1/T2）。',
    '在正常验证集上分别标定 T2、C0 的中位数与 IQR。',
    'F_mean = (z_T + z_D)/2；F_all = (z_T + z_C0 + z_B2)/3。',
    '部署阈值取正常验证集 95% 分位；不用测试标签挑权重。',
])

table_slide('四个工业场景（MVTec LOCO AD）',
            ['类别', 'train', 'validation', 'test good', 'logical', 'structural'],
            [['接线连接器', 360, 60, 119, 108, 85],
             ['螺丝袋', 360, 60, 122, 137, 82],
             ['早餐盒', 351, 62, 102, 83, 90],
             ['果汁瓶', 335, 54, 94, 142, 94]])

image_slide('多场景结果：逻辑异常与结构异常', FIG / 'fig_cross_category.png',
            'V1 深度关系 B2 仍是最强基线；元件组成 C0 并未全面超过它。')

table_slide('跨类别平均 AUROC（节选）',
            ['方法', '逻辑异常', '结构异常'],
            [['传统模板 T0', '0.625', '0.554'],
             ['通用传统组成 T1', '0.735', '0.676'],
             ['元件组成 C0', '0.711', '0.586'],
             ['元件关系 C2', '0.620', '0.550'],
             ['V1 局部+关系 B2', '0.801', '0.828'],
             ['三分支融合 F_all', '0.805', '0.786']],
            size=13)

image_slide('分支消融：元件抽象损失了什么', FIG / 'fig_ablation.png',
            'C0→C1→C2 逐级下降：当前分割质量下，几何与关系描述子主要引入噪声。')

table_slide('负向结果补充验证：合并程度 vs 双层特征',
            ['类别 / 指标', 'τ=0', 'τ=0.15', 'τ=0.30', 'C0+细粒度'],
            [['早餐盒 逻辑', '0.819', '0.826', '0.812', '0.841'],
             ['果汁瓶 逻辑', '0.753', '0.737', '0.769', '0.809'],
             ['早餐盒 结构', '0.576', '0.607', '0.564', '0.647'],
             ['果汁瓶 结构', '0.612', '0.610', '0.702', '0.655']],
            size=12)

bullets('补充验证说明了什么', [
    '合并程度的影响很小且随类别变化：不是 C0 与 B2 相差 9 个百分点的主因。',
    '把细粒度视觉簇与元件描述子拼接，两个类别的逻辑异常都稳定提升（+2.9 / +4.0）。',
    '说明“丢掉细粒度组成”是真实损失来源；但剩余差距来自元件表示本身（无端点、无局部纹理）。',
    '探索性实验：测试集已在 V2 分析过，不用于重新选参。',
])

table_slide('逐类型分析：C0 在接线连接器上的适用边界',
            ['异常类型', '单类 AUC', '解释'],
            [['颜色错误 / 污染 / 反插', '0.86–0.97', '组成或属性明显改变'],
             ['导线未插入 / 断裂', '0.62–0.68', '组成统计变化小'],
             ['夹口未闭合 / 连接器断裂', '0.57–0.62', '局部几何/纹理'],
             ['导线位置错误', '0.41', '需要端点级关系'],
             ],
            size=13)

image_slide('成像鲁棒性：模块一的主要收益', FIG / 'fig_robustness.png',
            '接线连接器 −8 像素：B2 误报 40% → 元件模型 5%；旋转 3°：B2 80–100% → 5–10%。')

# module-1 independent ablation (same model, only normalisation on/off)
import json as _json
_rows = []
for _cat in ['breakfast_box', 'juice_bottle']:
    _p = ROOT / 'outputs/v2' / _cat / 'experiment' / 'canon_ablation.json'
    if _p.exists():
        _r = _json.loads(_p.read_text())
        def _f(key):
            return f"{_r['summary']['raw'][key]['fpr']:.2f} / {_r['summary']['canon'][key]['fpr']:.2f}"
        _rows.append([_cat, _f('shift_x_-8'), _f('rotate_3'), _f('scale_0.95')])
if _rows:
    table_slide('模块一归因：同模型，只切换是否规范化（原始 / 规范化 误报率）',
                ['类别', '水平 −8px', '旋转 3°', '尺度 0.95'], _rows, size=12)

bullets('为什么元件模型没有超过 V1 基线', [
    '合并把 K=8 的细组成压到约 3 个有效标签，损失判别细节；细标签 D1 平均 0.765 > C0 0.711。',
    '关系描述子 140 维，而每张图只有 4–8 个元件，估计不稳定。',
    '码本标签不是语义实例：透明袋、反光金属、标签文字都会让区域漂移。',
    '结论：元件抽象换来鲁棒性与可解释性，但当前实现下损失了精度。',
])

bullets('定位与可解释性', [
    '图像级判定与像素级定位是两件事：D0 定位最好，元件热图更“可读”但不够精确。',
    '热图来源：最近正常样本的描述子偏差 → 语义标签 → 元件像素 → 高斯平滑。',
    '解释项给出具体维度，例如“area[2] 比参考大 3.2 个标准化单位”。',
    '诚实说明：语义标签不是物理零件，关系不是电气连接。',
])

image_slide('交互演示：四类别真实推理', ROOT / 'outputs/v2/splicing_connectors/figures/category_grid.png',
            '选择类别 → 选择样本或上传 → 返回组成图、关系图、热图、分数、元件表与异常原因。')

bullets('结论', [
    '逻辑异常检测的瓶颈在表示层：元件是否真被分出来、关系是否真被表达。',
    '前景规范化带来明确的鲁棒性收益，是 V2 最扎实的改进。',
    '元件组成模型在颜色/污染/反插类异常上很强，在位置/局部破损上很弱。',
    '显式关系在当前离线码本分割下主要是噪声；需要更可靠的实例与端点表示。',
    '没有一种方法在所有场景最好；融合应按场景选择分支。',
])

bullets('后续方向', [
    '用 SAM/MobileSAM 或轻量分割网络替代码本合并，得到可靠元件实例。',
    '为接线连接器设计端点级关系，而不是区域级统计。',
    '螺丝袋等小目标提高分辨率或使用专门的小目标检测。',
    '亮度归一化，解决传统分支与融合对曝光的敏感性。',
    '在独立采集数据上验证，而不是继续使用已分析过的测试集。',
])

prs.save(OUT)
print('saved', OUT, 'slides', len(prs.slides))
