"""Build the report and slides from measured JSON/CSV and generated figures.
Run with the bundled document Python runtime.
"""
from pathlib import Path
import json,re,csv,os
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
from pptx import Presentation
from pptx.util import Inches as PI,Pt as PP
from pptx.dml.color import RGBColor as PC
from PIL import Image

ROOT=Path(__file__).resolve().parents[1];DEL=ROOT/'deliverables';FIG=ROOT/'outputs/figures';EXP=ROOT/'outputs/experiments/s42_k8_m512_t3'
M=json.loads((EXP/'image_metrics.json').read_text());STAT=json.loads((ROOT/'outputs/metrics/statistical_analysis.json').read_text());LOC=json.loads((EXP/'localization_metrics.json').read_text())['results'];BENCH=json.loads((ROOT/'outputs/metrics/benchmark.json').read_text())
for name in ['report','presentation','guides']:(DEL/name).mkdir(parents=True,exist_ok=True)
def pct(v):return f'{v*100:.2f}'
def metric_rows(group):return [[m,pct(M[m][group]['auroc']),pct(M[m][group]['ap']),pct(M[m][group]['precision']),pct(M[m][group]['recall']),pct(M[m][group]['f1'])] for m in ['A0','A1','A2','B0','B1','B2']]

PAGES=[]
def page(title,paragraphs=(),figure=None,caption=None,table=None,code=None):PAGES.append(dict(title=title,paragraphs=list(paragraphs),figure=figure,caption=caption,table=table,code=code))
page('面向工业装配场景的逻辑异常检测与可解释定位方法研究',[
    '以工业接线连接器质量检测为例',
    'Logical Anomaly Detection and Explainable Localization for Industrial Assembly Inspection',
    '北京交通大学人工智能专业《数字图像处理》实验四',
    '姓名：________　学号：________',
    '组队形式：个人　成员贡献比例：本人100%',
    '实验与整理日期：2026年12月3日',
    '本报告对应真实数据、冻结模型、逐样本预测和可运行演示系统。项目根目录保留完整任务书、代码、配置、数据来源、运行日志与结果生成脚本。'],
    'system_architecture.png','已实现的两条独立技术路线与统一输出。')
page('摘要与研究问题',[
    f'针对工业装配中元件外观正常但组合不符合约束的问题，本项目构建传统图像处理与深度视觉特征两套独立检测方案。传统方案通过HSV分割、形态学、连通域和正常多模板学习数量属性及接入位置，深度方案结合冻结DINOv2视觉簇组成、空间关系与局部特征记忆。基于360张正常训练、60张正常验证和312张测试图像，传统完整方案的逻辑异常AUROC为{pct(M["A2"]["logical"]["auroc"])}%，深度完整方案三种随机种子的均值为{pct(STAT["seed_aggregate"]["B2"]["logical"]["mean"])}%。消融显示显式接入关系改善传统方案的逻辑异常排序，而深度关系融合的增益受随机性、定位扩散及成像变化影响，需要分别评价图像检测与定位。项目实现可解释证据输出和实时演示，并保存了可复现的数据、配置及预测记录。',
    '关键词：工业异常检测；逻辑异常；数字图像处理；元件关系；深度视觉特征。',
    '个人贡献比例：本人100%。本项目采用单人组队，课程要求的小组讨论照片不适用。',
    'RQ1：颜色、形态学和几何统计能否提取可用的元件属性？RQ2：局部深度特征对逻辑异常和结构异常的表现是否不同？RQ3：组成与空间关系是否带来独立收益？RQ4：检测结果能否回溯到图像区域和具体统计证据？RQ5：正常成像变化会造成多少误报？',
    '后续章节依次说明相关工作、数据协议、两套算法、受控实验和系统实现。研究假设与实测结论以冻结前协议及运行记录为界。'])
page('第一章　应用背景与任务定义',[
    '工业质量检查既要识别划伤、破损等局部外观变化，也要检查零件数量、类型与装配位置是否符合要求。一个局部外观正常的零件放错位置，可能仍能匹配正常特征库中的某个局部，因此仅分析局部纹理不一定能识别整件产品的组合错误[1–2]。',
    '课程PPT课题6以包装生产线质量检测为背景。本项目依据允许自主选题的要求，进一步研究工业装配逻辑异常；接线连接器与导线的图像关系是实际研究对象，不把本任务等同于瓶颈、瓶肩与液位之间的几何判定。',
    '输入为单张RGB图像I，输出为图像异常分数S(I)、验证阈值下的正常/异常判定、空间异常图H(I)及证据E(I)。定位和解释用于说明分数依据：哪个元件候选、哪项颜色或几何统计与正常参考不同。',
    '训练设定为正常样本单类建模。训练阶段不使用目标测试异常、异常掩膜或人工元件标签；公开预训练模型的外部视觉知识单独记录。“正常样本训练”不等于模型从未接触任何外部数据。',
    '业务约束由独立官方说明和正常训练图像确定。可见导线端部与连接器相邻可以作为视觉证据，但RGB图像不能确认电气导通。解释必须保持在可观察层面。'],
    'system_architecture.png','总体流程：输入、两条独立算法、统一检测与证据输出。')
page('第二章　相关工作与路线选择',[
    'PatchCore将正常局部深度特征压缩成代表性记忆库，以最近邻距离计算异常图[2]。本项目选择轻量ResNet18变体作为通用局部深度对照，并增加同一DINOv2骨干上的局部消融，分别控制骨干差异与关系模块差异。',
    'GCAD在提出LOCO数据集时强调全局逻辑约束[1]。ComAD利用自监督视觉特征构建元件组成表示，其官方勘误明确特征来自最后Transformer block[4]。CSAD组合无监督元件分割、Patch Histogram和局部/全局学生教师分支，说明全局占比与分区统计能够补充局部外观[3]。',
    'SALAD进一步学习组成图分布，而不只对组成图计算固定直方图描述[5]。2026年LogiCo公开了元件级与patch级联合重建代码；作者记录其为ECCV2026接收，最终出版社条目在本轮调研中未独立核实。其DINOv3权重获取与训练链作为后续复现条件单列。',
    '本机PyTorch为CPU版本，冻结DINOv2-S/14特征提取已实测可运行，因此采用任务书路线二：自主实现正常视觉码本、组成统计和空间关系，而不把轻量实现称为CSAD精确复现[3,6]。',
    '本项目的算法贡献定位为可复现的双路线系统、关系消融及证据分析。视觉簇、局部记忆、空间统计与验证融合都有已有研究基础；是否改善当前任务由实验回答。VLM文献作为后续方向，不替代两套主体方案。详细比较与一手链接见docs/literature_review.md。'])
page('第三章　数据来源、审计与正常装配模式',[
    '使用MVTec LOCO AD的Splicing Connectors类别[1]。官方端点在本机出现TLS连接失败，实际从HF镜像Rafa612/mvtec_loco获取，固定revision839fee8178c10d2e50afddc671238ba85d9975d9，并核验每个文件的Git或LFS哈希。许可为CC BY-NC-SA4.0。',
    '审计得到732张1700×850 RGB图像及193张对应异常掩膜。未发现损坏文件、缺失或孤立掩膜、解码后重复或跨划分重复。镜像正常训练/验证数为360/60，论文为354/59；本报告采用实际镜像协议，测试各类数量与论文一致，未按未知编号删除额外图像。',
    '正常观察显示左右连接器可平移和小幅旋转，导线可弯曲。橙色夹口与彩色导线在灰色网格背景上具有颜色可分性。算法从训练集估计2/2、3/3、5/5三种正常夹口模式，各120张；该结果是几何估计统计，不作为人工标注的计数准确率。'],
    str(ROOT/'outputs/audit/normal_assembly_modes.png'),'固定间隔抽取的正常训练样本；允许多个合法模式。',
    (['划分','实际数量','用途'],[['训练正常','360','模板、记忆、码本'],['验证正常','60','标定与阈值'],['测试正常','119','正常对照'],['测试逻辑异常','108','逻辑检测'],['测试结构异常','85','结构检测']]))
page('第四章　传统方案：分割与元件特征',[
    '图像保持2:1比例缩放到512×256，经3×3中值滤波后转换HSV。色相表达颜色类别，饱和度抑制近灰背景，亮度下限去除极暗像素。橙色候选采用H∈[4,18]、S>140、V>100，并以左右ROI减少中间导线干扰。阈值依据正常训练样本确定。',
    '3×3椭圆结构元素执行开运算：A∘B=(A⊖B)⊕B，用于消除小碎片；导线掩膜采用闭运算连接细小断裂。连通域面积过滤阈值为35像素。参数敏感性另比较1/3/5结构元素，不将所有预处理机械叠加。',
    '连通域提供面积、质心和外接框；夹口基部相连，使一个橙色连通域可能对应整个连接器。直接连通域计数在正常开发阶段全部得到1/1，外侧投影又受到高光孔洞干扰，因此最终以堆栈高度除以正常观察的约25.5像素节距估计夹口类型。',
    '红、黄、蓝导线通过独立HSV范围提取，在中间ROI统计颜色占比、面积、连通域数及水平覆盖率。相对接入高度为导线端部中位y减去连接器框顶端，再除以框高；缺少观测时使用-1并保留证据，不能凭空补成正常值。'],
    'traditional_process.png','正常与逻辑异常图像的颜色空间、初始掩膜、形态学、候选框及导线区域。')
page('第四章　传统方案：正常结构、评分与定位',[
    '特征向量φ(I)包含左右夹口数估计、左右橙色面积、三种线色占比、导线面积，以及两端相对接入高度、导线候选连通域数和水平覆盖率。面积除以图像面积，相对位置除以局部框高度。',
    '正常参考集合T保留全部正常训练样本的联合特征，避免把多种合法结构压成单个均值。各维距离使用正常训练标准差并设尺度下限，防止近恒定特征产生不稳定放大。',
    'A1对前8维数量/属性计算平均标准化绝对差，再取正常模板最小值。A2对前8维与后4维分别平均，并在同一个参考模板上求和后取最小值，保留属性与关系的联合合法性。公式为S_A2(I)=min_t[d_count(φ(I),t)+d_relation(φ(I),t)]。',
    '定位依据匹配正常模板与观测语义支持的差异。数量/面积差异映射到左右连接器，导线和接入差异映射到中间区域；缺失区域采用正常参考支持。局部差异经高斯平滑形成连续图。解释保留观测值、参考值和标准化差异，不能直接把分数异常解释为某种已确认物理原因。',
    '核心实现对应src/traditional.py的extract与Traditional.predict。中值滤波抑制孤立颜色点，开运算清理候选，连通域得到几何表示，多模板距离完成从像素处理到结构判定的闭环。'],
    figure='relation_visualization.png',caption='可观察的两端相对接入位置及差矩阵；虚线表达视觉关系，不代表已确认电气连接。',
    code='dif = abs(train_features - observed_features) / scale\ncount = dif[:, :8].mean(axis=1)\nrelation = dif[:, 8:].mean(axis=1)\nreference = (count + relation).argmin()\nscore = (count + relation)[reference]')
page('第五章　深度方案：冻结视觉特征与局部记忆',[
    '主深度表示采用facebook/dinov2-small，固定权重revisioned25f3a31f01632728cabb09d1542f84ab7b0056，包含22056576个参数。输入448×224，ViT-S/14输出16×32个384维patch token，冻结全部参数，不进行目标数据微调[6]。',
    'RGB预处理遵循ImageNet均值和标准差；patch特征L2归一化。为使离线与在线一致，特征按FP16精度缓存后恢复FP32计算。特征图坐标(x,y)对应原图相对区域[(x/32,y/16),((x+1)/32,(y+1)/16)]，连续异常图经双线性插值映射回原图。',
    '局部正常记忆采用固定种子抽取至多16000个候选，以24维高斯随机投影中的最远点贪心选择512个代表向量。像素patch异常分数s(p)=min_m||f(p)−m||₂，图像局部分数为最高约1%patch距离的平均。投影只用于选样，最终距离在原384维空间计算。',
    'B0采用ImageNet预训练ResNet18的layer2与layer3，3×3局部池化后对齐、拼接，并自适应平均到16×32网格，使用同类记忆评分。其骨干、归一化、候选池与聚合方式不同于PatchCore论文原配置，名称始终标为PatchCore-R18变体[2]。',
    'D0为同一DINOv2骨干的局部基线。B1/B2的消融比较基于D0控制骨干，不能仅将DINOv2与ResNet18差异归因于关系建模。'],
    'deep_architecture.png','已实现的深度局部记忆、视觉码本、关系与验证融合。')
page('第五章　深度方案：组成、空间关系与解释',[
    '在正常patch特征上使用MiniBatchKMeans学习K=8个共享视觉簇，不使用传统掩膜或元件标签。每张图像形成簇占比直方图h、2×4分区占比，以及各簇质心和成对质心差向量r。这里的簇是视觉特征分区，不保证一簇对应一个元件，也不是物理实例计数。',
    '组成距离d_h为标准化直方图绝对差的均值；空间距离d_r为标准化关系向量绝对差的均值。D1取min_t d_h；D2取min_t(d_h+d_r)，并保留对应正常参考索引。尺度由正常训练统计与固定下限确定。',
    '正常验证分数分别以median和IQR标定：z=(s−median_val)/max(IQR_val,10⁻⁶)。B1=(z_local+z_hist)/2，B2=(z_local+z_relation)/2。全部融合权重在冻结前固定，不以测试最优结果重新设权。',
    '定位将簇占比差映射到观测簇区域，缺失簇使用匹配正常参考区域，并叠加分区占比差。局部图和结构图按正常验证像素分位数缩放后融合。图像排序的融合有效性与热图空间可靠性分别检验，不能由其中一个推断另一个。'],
    'deep_components.png','同一正常图像的DINOv2视觉簇和占比；簇编号不赋予未验证的元件语义。')
page('第六章　实验协议、指标与运行环境',[
    '训练、验证、测试角色沿用原始目录。正常训练样本拟合特征、模板和码本；60张正常验证图像确定分数尺度及最终95%图像阈值；测试时严格大于阈值判异常。全体、逻辑、结构三组分别与相同119张正常测试图比较。',
    '图像AUROC评价排序，AP描述PR曲线积分；Precision=TP/(TP+FP)，Recall=TP/(TP+FN)，F1=2TP/(2TP+FP+FN)，FPR=FP/(FP+TN)，FNR=FN/(FN+TP)。部署式指标使用验证阈值，不用测试F1-max选部署阈值。',
    '图像AUROC的95%区间来自分层bootstrap1000次；A2对A1及B2对B1使用配对采样比较。深度主实验运行42、123、2026三个种子，报告样本标准差；传统确定性结果只报告一次。三个种子共享数据，随机性统计不代替跨数据集泛化评价。',
    '定位使用原始1700×850掩膜，每张PNG每个非零编码保留为独立区域；sPRO=min(|P∩A|/s,1)后按区域平均，积分FPR≤0.05并归一化。官方评价包在本机未获取成功，实际为独立重实现，使用4096-bin数值近似，表格均明确标识；像素AUROC/AP同为全分辨率直方图近似。',
    '运行环境为Windows、Python3.12.8、PyTorch2.9.1+cpu、torchvision0.24.1+cpu、OpenCV4.10.0和约32GB内存。CPU实验使用6个Torch线程，模型加载与预热不计入推理基准。环境快照、哈希及冻结前协议存于outputs/logs与configs。'])
page('第六章　主要图像级检测结果',[
    '下表为seed42主配置，全部数值为百分比。论文中的其他类别或其他监督条件结果不混入本表。AUROC、AP衡量连续分数，后三列使用正常验证阈值。',
    f'逻辑异常方面，A2的AUROC为{pct(M["A2"]["logical"]["auroc"])}%，较A1提高8.16个百分点；配对bootstrap增量区间为[3.52,13.33]个百分点。这支持当前场景中接入位置、连通性与覆盖统计对逻辑约束的作用。',
    f'结构异常方面，B0的AUROC为{pct(M["B0"]["structural"]["auroc"])}%，高于A2的{pct(M["A2"]["structural"]["auroc"])}%。A2更偏向组成和几何关系，小型局部破损可能保持这些统计近似正常。局部深度记忆对结构缺陷提供互补证据。'],
    'main_comparison.png','按异常类型分组的主实验AUROC。',
    (['方法','逻辑AUROC','逻辑AP','Precision','Recall','F1'],metric_rows('logical')))
page('第六章　阈值检测与误报漏报',[
    f'A2在逻辑组检出99/108张异常，漏检9张；119张正常测试图中误报16张，FPR={pct(M["A2"]["logical"]["fpr"])}%。B2检出58/108张逻辑异常，误报9张正常图。B0检出18/108张逻辑异常，误报7张。完整混淆矩阵和结构组记录见逐样本CSV与image_metrics.json。',
    '验证集95%分位数不保证任意测试分布恰有5%误报。60张正常验证图决定阈值，正常测试产品的构型和成像分布变化仍可能提高误报；高AUROC与高部署召回也不是同一性质。',
    '图中各方法使用原始连续分数与固定验证阈值。选择性展示最大值或按测试集重调阈值会掩盖真正的部署行为，因此本项目同时保存分数分布、PR曲线和阈值混淆统计。'],
    'score_distributions.png','正常、逻辑、结构分数分布及验证阈值；箱线图隐藏离群点仅用于显示主体分布，指标使用全部样本。',
    (['方法','正常TN','正常FP','逻辑TP','逻辑FN','结构TP','结构FN'],[[m,str(M[m]['logical']['tn']),str(M[m]['logical']['fp']),str(M[m]['logical']['tp']),str(M[m]['logical']['fn']),str(M[m]['structural']['tp']),str(M[m]['structural']['fn'])] for m in ['A2','B0','B1','B2']]))
page('第六章　深度消融与参数敏感性',[
    'D0/D1/D2分别隔离局部外观、全局组成、组成加空间关系；B1/B2再与同一局部项融合。B2三种子逻辑AUROC为79.46%±0.92%，B1为78.56%±0.45%；关系融合平均增加约0.89个百分点。',
    'seed42的B2相对B1增加1.31个百分点，配对95%区间为[−0.82,3.60]个百分点，包含零。结果支持存在改善趋势，但当前样本和实现不能建立稳定增益结论；这与传统方案较大的关系增益形成有意义的对照。',
    '参数分析预先指定K=4/8/12、记忆规模256/512/1024，以及传统结构元素1/3/5。主配置保持K8、memory512、kernel3。参数图用于说明依赖性，没有根据测试最高值重新选择最终配置。单纯增加簇数或记忆规模不等于理解装配关系。'],
    'deep_ablation.png','深度消融三个种子的均值与样本标准差。',
    (['方法','逻辑AUROC均值','标准差','结构AUROC均值'],[[m,pct(STAT['seed_aggregate'][m]['logical']['mean']),pct(STAT['seed_aggregate'][m]['logical']['std']),pct(STAT['seed_aggregate'][m]['structural']['mean'])] for m in ['D0','D1','D2','B1','B2']]))
page('第六章　定位评价与代表性结果',[
    '以下为独立sPRO重实现、FPR≤5%、4096-bin数值近似，不标为官方评价器输出。A2逻辑sPRO AUC为74.02%，B0为41.58%，B2为37.86%。B2图像排序改善没有自动转化成更精确定位；组成和空间统计可能把差异扩散到整个视觉簇区域。',
    '缺失物体、多个可解释位置和关系错误存在标注歧义，因此单纯IoU/Dice不充分。报告保留原始区域的饱和阈值，并额外保存像素AUROC、AP、IoU和Dice。原图像素级评价不把多个区域先合并为单个sPRO区域。',
    '定性图固定每类前两个ID，不以检测成功与否筛选。输入、真值、A2、B0、B2逐行对应；所有热图按各自正常验证q99缩放，共同显示范围0–2，不对每张测试图单独增强。'],
    'localization_comparison.png','图像级和定位级指标分开报告。',
    (['方法','逻辑sPRO AUC','结构sPRO AUC','全部sPRO AUC'],[[m,pct(LOC['logical'][m]['spro_auc05_reimplemented']),pct(LOC['structural'][m]['spro_auc05_reimplemented']),pct(LOC['all'][m]['spro_auc05_reimplemented'])] for m in ['A0','A1','A2','B0','B1','B2']]))
page('第六章　定性对比与错误证据',[
    'logical_anomalies/000.png的官方缺陷名为cable_cut，A2在该图上判为正常，B0和B2判为异常。不能因其外观看似局部损伤而重命名官方异常大类；本轮始终使用原始目录分组。该案例说明宏观颜色、类型和端点高度可接近正常，而局部外观特征仍提供差异证据。',
    '按分数选取的错误案例显示，A2最大正常误报good/098.png的左接入位置观测缺失为−1、水平覆盖率约0.866；可见分割失败会被关系距离放大。结构异常014.png被A2漏检，官方标注为broken_connector，其宏观特征仍接近正常。',
    'B2最大逻辑漏检106.png标注为wrong_cable_location，左右接入位置统计约0.28与0.71，传统显式关系能观察到差异，但粗粒度视觉簇与分区表示没有充分区分这类连接关系。错误证据用于后续研究设计，本轮测试后未据此修改模型。'],
    'failure_cases.png','固定规则选取：A2和B2各自分数最高的正常误报与分数最低的异常漏报。')
page('第六章　成像鲁棒性与效率',[
    '在正常验证集固定前20张上施加亮度0.8/1.2与原图水平平移±8像素，阈值保持不变；这些图像仍然是正常样本。该实验量化成像敏感性，不代替未知现场分布的独立测试。',
    'A2在本组平移条件下保持约5%误报；深度组成融合在−8像素平移下的误报约40%，说明视觉簇分区会受网格背景和patch采样位置影响。占比与相对关系的表示仍包含成像位置偏差，需要在后续独立协议中研究对齐或实例级表示。',
    f'CPU效率基准预热2张、测量30张，单独记录图像读取与处理。A2共享传统流程平均{BENCH["summary"]["A2_seconds"]["mean_ms"]:.1f}ms，B0平均{BENCH["summary"]["B0_seconds"]["mean_ms"]:.1f}ms，B2平均{BENCH["summary"]["B2_seconds"]["mean_ms"]:.1f}ms；均不含模型加载。页面冷启动第一次加载模型耗时另计，不与稳定推理混用。'],
    'robustness.png','固定20张正常图像的误报压力测试。',
    (['环节','均值ms','中位ms','P95 ms'],[[k]+[f'{BENCH["summary"][k][v]:.1f}' for v in ['mean_ms','median_ms','p95_ms']] for k in ['read_seconds','A2_seconds','B0_seconds','B2_seconds']]))
page('第七章　系统实现与实际演示',[
    '演示系统采用本地FastAPI与原生HTML，调用同一Pipeline对象。支持固定样本和上传图像，实时显示原图、元件候选、初始掩膜、形态学、DINO视觉簇、四种方法的分数/阈值/判断，以及正常参考差异证据。',
    '浏览器已完成逻辑异常000.png的端到端检测，并保存实际截图。该图传统方案漏检、深度方案检出，界面如实呈现不同判断；截图不是预先替换算法结果的静态播放。HTTP上传接口另做正常、逻辑、结构样本及非法输入检查。',
    '项目根目录运行.venv/Scripts/python.exe scripts/run_demo.py，浏览器打开http://127.0.0.1:8764。服务仅监听本机回环地址。原始分数、阈值、结构化JSON和耗时均来自实际计算，视觉解释不通过语言模型补写。',
    '源代码按common、traditional、deep、pipeline和metrics分工；scripts统一数据、提取、建模、评价、拓展、图表和交付生成。数据与大权重不进入Git，来源和下载命令进入版本控制。路径以项目根目录解析，迁移后重建虚拟环境即可复用数据、模型和结果。'],
    'demo_screenshot.png','实际页面截图（缩放展示）；原始完整截图见outputs/figures。')
page('第八章　研究结论与后续实验方向',[
    '本项目建立了真实正常样本训练的传统视觉与深度视觉双路线系统，在统一数据和验证阈值下比较逻辑与结构异常。传统颜色和几何先验适合当前固定视角接线场景；显式接入关系使逻辑AUROC由86.13%提高至94.30%，同时结构异常表现需要局部外观补充。',
    '深度方案独立学习视觉码本及空间表示，能够在不使用传统掩膜的条件下完成检测与热图输出。三个种子的关系融合均值有小幅改善，但配对区间包含零，且定位和成像压力测试揭示出粗粒度统计的具体失效模式。关系模块的价值应由稳定收益及定位证据共同支持。',
    '后续最直接的问题是实例级元件与端点匹配：将颜色簇面积推进到真实元件数量，将固定分区推进到连接器局部坐标中的端点关系。应在新的开发集上确定模块，再以未参与设计的测试协议验证，避免把本轮失败样本反复当开发标签。',
    '研究层次依次为：双方案实现；统一评价与证据定位；关系建模及消融、鲁棒性；跨类别和未知逻辑异常。VLM可在视觉算法给出证据后协助表达与核验，不能替代可验证的视觉关系提取。完整不足与后续验收要求集中列于《局限与后续验证清单》。',
    'AI辅助说明：Codex用于资料检索整理、程序开发、实验执行检查和材料初稿。单人组队贡献比例按照课程组织形式填写；提交者需核实个人信息并掌握算法原理、实测结论及现场演示。未生成或虚构腾讯会议录制记录。'])
page('附录A　关键实现与复现入口',[
    '局部距离计算避免构造“patch×bank×channel”大张量。对归一化向量使用||x−m||²≈2−2xᵀm，负舍入误差截断到零；输出网格随后双线性映射回原图。代码输入为patch特征与正常记忆，输出为每个patch的距离。',
    '视觉簇组成通过正常KMeans的predict获得，直方图除以patch数；空间质心除以网格宽高，避免图像分辨率直接改变坐标量纲。缺失簇质心使用显式缺失值，成对差对缺失情况单独置零，不能假装观测到元件。',
    '主要命令顺序：download_data.py → inspect_dataset.py → download_weights.py → extract_features.py → fit_models.py → run_experiment.py → evaluate_localization.py → run_extensions.py → generate_figures.py → run_demo.py。README和run_all.ps1提供完整参数，不能把仅运行演示等同重新训练。',
    '核心检查涵盖空候选、严格阈值、饱和区域、像素坐标映射和coreset随机性。对正常开发失败的计数方法保留决策记录，使从问题理解到方案修正的过程可追溯。'],
    code='x = feature.reshape(-1, channels)\nsquared = maximum(2 - 2 * x @ memory.T, 0)\npatch_score = sqrt(squared.min(axis=1))\nimage_score = mean(top_1_percent(patch_score))\n\nz = (score - validation_median) / max(validation_IQR, 1e-6)\nthreshold = quantile(validation_fused_scores, 0.95)\nprediction = test_fused_score > threshold')
REFS=[
'[1] BERGMANN P, BATZNER K, FAUSER M, et al. Beyond Dents and Scratches: Logical Constraints in Unsupervised Anomaly Detection and Localization[J]. International Journal of Computer Vision, 2022,130:947–969. DOI:10.1007/s11263-022-01578-9.',
'[2] ROTH K, PEMULA L, ZEPEDA J, et al. Towards Total Recall in Industrial Anomaly Detection[C]//CVPR. 2022:14318–14328. https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html',
'[3] HSIEH Y H, LAI S H. CSAD: Unsupervised Component Segmentation for Logical Anomaly Detection[C]//BMVC. 2024. https://bmvc2024.org/proceedings/854/',
'[4] LIU T, LI B, DU X, et al. Component-aware anomaly detection framework for adjustable and logical industrial visual inspection[J]. Advanced Engineering Informatics,2023,58:102161. https://github.com/liutongkun/ComAD',
'[5] FUČKA M, ZAVRTANIK V, SKOČAJ D. SALAD—Semantics-Aware Logical Anomaly Detection[C]//ICCV.2025:21843–21852. https://openaccess.thecvf.com/content/ICCV2025/html/Fucka_SALAD_--_Semantics-Aware_Logical_Anomaly_Detection_ICCV_2025_paper.html',
'[6] OQUAB M, DARCET T, MOUTAKANNI T, et al. DINOv2: Learning Robust Visual Features Without Supervision[J]. Transactions on Machine Learning Research,2024. https://arxiv.org/abs/2304.07193',
'[7] BATZNER K, HECKLER L, KÖNIG R. EfficientAD: Accurate Visual Anomaly Detection at Millisecond-Level Latencies[C]//WACV.2024. https://arxiv.org/abs/2303.14535',
'[8] ZHANG X, XU M, ZHOU X. LogiCo: A Unified Framework for Logical and Structural Anomaly Detection[EB/OL].2026. https://arxiv.org/abs/2606.28688. 作者记录为ECCV2026接收，见https://github.com/cnulab/LogiCo。']
page('附录B　固定测试样本的定位对比',[
    '每个测试大类固定前两个ID，输入、真值和三种方法逐行对应。热图使用正常验证尺度，统一显示0–2。原始300DPI图可在outputs/figures/qualitative_comparison.png查看。'],
    'qualitative_comparison.png','固定样本的检测和定位对比，包含未成功检出的样本。')
page('参考文献',REFS)

def clean(text):
    # User's persistent typography: no spaces between Chinese and Latin/digits.
    text=re.sub(r'([\u4e00-\u9fff])\s+([A-Za-z0-9])',r'\1\2',text)
    return re.sub(r'([A-Za-z0-9])\s+([\u4e00-\u9fff])',r'\1\2',text).strip()

def doc_style(doc):
    sec=doc.sections[0];sec.page_width=Inches(8.5);sec.page_height=Inches(11);sec.top_margin=sec.bottom_margin=Inches(.8);sec.left_margin=sec.right_margin=Inches(.85)
    for n in ['Normal','Title','Heading 1','Heading 2','Caption']:
        st=doc.styles[n];st.font.name='Times New Roman';st.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'宋体');st.font.color.rgb=RGBColor(0,0,0)
        st.font.size=Pt(12 if n=='Normal' else 18 if n=='Title' else 16 if n=='Heading 1' else 11 if n=='Caption' else 14)
        st.font.italic=False;st.font.underline=False
        for border in st.element.xpath('.//w:pBdr'):border.getparent().remove(border)
        fonts=st.element.get_or_add_rPr().rFonts
        if fonts is not None:
            for attr in ['asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme']:fonts.attrib.pop(qn('w:'+attr),None)
        for flag in ['autoSpaceDE','autoSpaceDN']:
            element=OxmlElement('w:'+flag);element.set(qn('w:val'),'0');st.element.get_or_add_pPr().append(element)
        st.paragraph_format.space_after=Pt(6);st.paragraph_format.line_spacing=1.1
    doc.styles['Heading 1'].paragraph_format.keep_with_next=True
    foot=sec.footer.paragraphs[0];foot.alignment=WD_ALIGN_PARAGRAPH.CENTER
    field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');foot._p.append(field)

def image(doc,path,max_height=3.5):
    path=Path(path)
    with Image.open(path) as im:w,h=im.size
    width=min(6.5,max_height*w/h)
    p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.space_before=Pt(8);p.paragraph_format.keep_with_next=True;p.add_run().add_picture(str(path),width=Inches(width))

def build_report():
    doc=Document();doc_style(doc);md=[]
    for i,pg in enumerate(PAGES):
        if i:doc.add_page_break();md.append('\n<!-- PAGE -->\n')
        doc.add_heading(pg['title'],0 if i==0 else 1);md.append('# '+pg['title'])
        for t in pg['paragraphs']:doc.add_paragraph(clean(t));md.append(clean(t)+'\n')
        if pg['table']:
            headers,rows=pg['table'];table=doc.add_table(rows=1,cols=len(headers));table.style='Table Grid'
            for j,v in enumerate(headers):table.rows[0].cells[j].text=v
            for row in rows:
                for cell,value in zip(table.add_row().cells,row):cell.text=str(value)
            for row in table.rows:
                for cell in row.cells:
                    for p in cell.paragraphs:
                        p.paragraph_format.space_after=Pt(3)
                        for run in p.runs:run.font.size=Pt(10)
            header=table.rows[0]._tr.get_or_add_trPr();repeat=OxmlElement('w:tblHeader');repeat.set(qn('w:val'),'true');header.append(repeat)
            md.extend(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])
        if pg['figure']:
            path=Path(pg['figure']);path=path if path.is_absolute() else FIG/path
            image(doc,path,6.5 if pg['title'].startswith('附录B') else 2.6 if pg['table'] else 3.2 if i not in [0,16] else 3.6)
            doc.add_paragraph(clean(pg['caption'] or ''),'Caption');md.append(f'![{pg["caption"]}]({Path(os.path.relpath(path,DEL/"report")).as_posix()})')
        if pg['code']:
            p=doc.add_paragraph();p.paragraph_format.line_spacing=1
            r=p.add_run(pg['code']);r.font.size=Pt(10);r.font.name='Times New Roman';md.append('```python\n'+pg['code']+'\n```')
    path=DEL/'report/实验四_工业逻辑异常检测报告.docx';doc.save(path);(DEL/'report/report.md').write_text('\n\n'.join(md),encoding='utf8')
    portable=[]
    for pg in PAGES:
        entry=pg.copy()
        if entry['figure'] and Path(entry['figure']).is_absolute():entry['figure']=Path(entry['figure']).relative_to(ROOT).as_posix()
        portable.append(entry)
    (DEL/'report/report_sections.json').write_text(json.dumps(portable,ensure_ascii=False,indent=2),encoding='utf8')
    return path

SLIDES=[
('工业装配逻辑异常检测','从局部外观到元件组成与空间关系','system_architecture.png','以Splicing Connectors为例。个人组队，成员贡献100%。介绍两条算法路线和真实实验。'),
('问题：零件正常，装配也可能异常','数量、属性、接入位置共同决定合法结构',str(ROOT/'outputs/audit/dataset_examples.png'),'结构异常关注外观变化，逻辑异常关注组合。举例同类型端子错位、导线接入位置不一致。'),
('研究问题与实验逻辑','传统显式关系与深度表示分别能解决什么？','system_architecture.png','RQ1元件提取，RQ2局部方法局限，RQ3关系增益，RQ4证据定位，RQ5鲁棒性。'),
('相关工作与方法选择','PatchCore → ComAD / CSAD → 组成与关系建模','literature_map.png','说明采用冻结DINOv2的自主轻量路线，借鉴已有研究，不把本实现称为CSAD精确复现。'),
('真实数据与可复现协议','360训练 + 60验证 + 312测试；193异常掩膜',str(ROOT/'outputs/audit/dataset_overview.png'),'实际镜像多6训练和1验证，测试数量与论文一致。逐文件哈希、无损坏和跨划分重复。'),
('正常产品存在多个合法模式','2/2、3/3、5/5夹口几何模式，各120张',str(ROOT/'outputs/audit/normal_assembly_modes.png'),'展示颜色、形状和位置变化。数量来自算法几何估计，不是人工计数准确率。'),
('传统图像处理流程','HSV → 形态学 → 候选几何 → 多模板比较','traditional_process.png','解释中值滤波、HSV、开闭运算和连通域。夹口底部相连，不能直接把连通域数当实例数。'),
('传统关系建模','数量属性A1；加入接入位置与连通性得到A2','relation_visualization.png','正常多模板保留联合合法模式；缺少端部观测使用缺失标志，不自动补正常。'),
('深度局部记忆','预训练特征 + coreset + 最近邻距离','deep_architecture.png','介绍DINOv2 patch与ResNet18基线。冻结全部参数，正常样本建模仍属于深度学习特征方案。'),
('深度组成与空间关系','全局簇占比、分区占比、质心差向量','deep_components.png','视觉簇不是物理实例数。B1局部加组成，B2局部加组成与关系，验证集标定再融合。'),
('评价协议','正常验证阈值；逻辑与结构分组评价','roc_pr.png','AUROC排序与阈值F1分别报告。阈值不从测试集F1最优点选择。定位保留饱和参数。'),
('主要结果：方法优势取决于异常类型','A2逻辑AUROC94.30%；B0结构AUROC81.25%','main_comparison.png','解释显式先验为何适合当前装配场景，以及局部外观为何在结构异常上互补。'),
('关系消融需要统计证据','深度B2三种子逻辑79.46% ± 0.92%','deep_ablation.png','传统关系增益8.16个百分点，区间不跨零；深度seed42增益1.31个百分点但区间跨零，不能扩大结论。'),
('定位与检测分开检验','逻辑sPRO：A2 74.02%；B2 37.86%','localization_comparison.png','明确这是独立重实现、4096-bin近似。深度结构热图扩散，图像排序改善不等于定位改善。'),
('实际失败案例','误报、漏报都能回到图像与观测证据','failure_cases.png','A2正常098端点缺失，结构014宏观统计正常；B2逻辑106接入位置错误未被粗簇关系识别。'),
('参数与成像变化','主配置固定；平移会改变视觉簇与背景统计','robustness.png','正常前20张做压力测试，平移负8像素下B2误报约40%。这是具体后续问题，不重新针对测试调参。'),
('实时演示','上传或固定样本；比较分数、热图与证据','demo_screenshot.png','切到本地系统演示一张正常、一张逻辑、一张结构图。现场解释两条路线不同判断。'),
('总结与后续研究','实例级元件、局部坐标关系、独立泛化验证','parameter_sensitivity.png','已建立完整双路线与证据链。下一步聚焦端点匹配和成像可靠性，不以堆叠基础模型作为研究价值。'),
('参考文献与答辩','LOCO / PatchCore / ComAD / CSAD / DINOv2 / SALAD',None,'说明主要来源和复现差别。回答阈值、sPRO、无监督设定、元件关系和失败机制等问题。')]

def ppt_text(slide,text,x,y,w,h,size=24,color='192D42',bold=False):
    tf=slide.shapes.add_textbox(PI(x),PI(y),PI(w),PI(h)).text_frame;tf.word_wrap=True
    for i,line in enumerate(text.split('\n')):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text=line
        for r in p.runs:r.font.name='Microsoft YaHei';r.font.size=PP(size);r.font.bold=bold;r.font.color.rgb=PC.from_string(color)

def build_slides():
    prs=Presentation();prs.slide_width=PI(13.333);prs.slide_height=PI(7.5)
    outlines=[];notes=[]
    for i,(title,subtitle,fig,note) in enumerate(SLIDES):
        s=prs.slides.add_slide(prs.slide_layouts[6]);s.background.fill.solid();s.background.fill.fore_color.rgb=PC.from_string('F4F7F8')
        ppt_text(s,title,.55,.28,12.2,.7,29,bold=True);ppt_text(s,subtitle,.6,1.02,12.1,.7,19,color='42777B')
        if i==0:ppt_text(s,'姓名：________　学号：________　个人贡献：100%',.6,1.48,12,.35,14,color='667C8D')
        if fig:
            p=Path(fig);p=p if p.is_absolute() else FIG/p
            with Image.open(p) as im:w,h=im.size
            scale=min(12.0/w,5.15/h);ww,hh=w*scale,h*scale;s.shapes.add_picture(str(p),PI((13.333-ww)/2),PI(1.85+(5.15-hh)/2),width=PI(ww),height=PI(hh))
        else:ppt_text(s,'[1] LOCO与GCAD，IJCV2022\n[2] PatchCore，CVPR2022\n[3] ComAD，AEI2023\n[4] CSAD，BMVC2024\n[5] DINOv2，TMLR2024\n[6] SALAD，ICCV2025\n完整文献、代码来源与协议见项目docs目录',.9,2.1,11,4.5,24)
        ppt_text(s,f'数字图像处理实验四　2026-12-03　　{i+1:02d} / {len(SLIDES)}',.6,7.1,12,.25,10,color='667C8D')
        s.notes_slide.notes_text_frame.text=note
        outlines.append(f'{i+1}. {title}：{subtitle}');notes.append(f'## 第{i+1}页　{title}\n\n{note}\n')
    path=DEL/'presentation/实验四_工业逻辑异常检测汇报.pptx';prs.save(path)
    (DEL/'guides/presentation_outline.md').write_text('# 汇报结构\n\n'+'\n'.join(outlines),encoding='utf8')
    (DEL/'guides/speaker_notes.md').write_text('# 逐页讲解要点\n\n'+'\n'.join(notes),encoding='utf8')
    return path

def build_limitations():
    source=(ROOT/'docs/limitations.md').read_text(encoding='utf8');doc=Document();doc_style(doc);doc.add_heading('局限与后续验证清单',0)
    for line in source.splitlines():
        if line.startswith('|') and not line.startswith('|---'):
            cells=[x.strip() for x in line.strip('|').split('|')]
            if cells[0]=='项目':continue
            doc.add_heading(cells[0],2);doc.add_paragraph(clean(cells[1]));doc.add_paragraph(clean('后续验证：'+cells[2]))
    path=DEL/'report/局限与后续验证清单.docx';doc.save(path)
    (DEL/'guides/局限与后续验证清单.md').write_text(source,encoding='utf8');return path

if __name__=='__main__':print(build_report());print(build_slides());print(build_limitations())
