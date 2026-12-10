# V2 相关工作综述与方法选择

日期：2026-12-06。本文件只记录已核验的论文信息与开源状态；引用均给出可访问链接。表中性能数字若来自论文摘要或作者仓库，会明确标注来源，不把不同协议的数字直接横比。

## 1. 技术脉络

工业视觉异常检测的主流范式是**只用正常样本建模**：训练阶段不收集缺陷，而是学习“正常长什么样”，测试时用偏离程度打分。这条路线由 MVTec AD 数据集与 PaDiM、PatchCore 等方法确立，核心是局部外观特征 + 正常特征记忆库 + 最近邻距离。

但局部外观方法有一个结构性盲区：它们判断的是“每个位置像不像正常纹理”，而不是“零件之间的数量、类别、位置关系对不对”。一个零件装错位置，每个局部 patch 看起来都正常，只有全局组成关系异常。MVTec LOCO AD 把这类问题命名为**逻辑异常（logical anomaly）**，与划痕、破损等**结构异常（structural anomaly）**并列，并在同一篇 IJCV 论文中提出 GCAD 作为基线：一个局部分支负责结构异常，一个全局分支负责逻辑异常。

此后的研究基本围绕“如何得到可靠的元件级表示、如何建模元件之间的关系”展开：

- **ComAD**（2023）显式提出 component-aware 框架，先把图像分解为元件，再在元件层面做可调节与逻辑异常检测。
- **CSAD**（BMVC 2024）用多个基础模型生成无监督语义伪标签，训练元件分割网络，并用 **Patch Histogram**（元件标签的局部直方图）解决位置相关逻辑异常。
- **SALAD**（ICCV 2025）提出 **composition map**（组成图）与 composition branch，直接对组成图的分布建模，在 MVTec LOCO 上报告 96.1% 图像级 AUROC。
- **LogiCo**（ECCV 2026）把预训练特征映射到离散元件级空间，做元件级与 patch 级协同重建，并加入分割图判别器处理计数类逻辑异常。

另一条并行线索是**视觉基础模型**：DINOv2 提供无需微调、跨类别可迁移的稠密 patch 特征；SAM 系列提供类别无关的区域提议能力。它们本身不是异常检测器，但让“无监督元件分割”变得可行，因而被 CSAD、SALAD 等直接用作前端。

对本项目而言，V1 已经证明：局部 DINOv2 特征（D0/B0）能抓结构异常，但对逻辑异常弱；V1 的 KMeans 视觉簇统计（D1/D2、B1/B2）能表达一部分全局组成，却**不能保证视觉簇对应真实物理元件**。V2 要解决的正是这个“表示层级”问题。

## 2. 方法对比表

| 方法 | 年份 / 发表 | 核心思想 | 逻辑异常处理方式 | 优势 | 局限 | 开源情况 | 对本项目的启发 |
|---|---|---|---|---|---|---|---|
| MVTec AD | 2019, CVPR | 只用正常样本，提供 15 类工业物体/纹理基准 | 不涉及（仅结构异常） | 奠定正常样本建模范式与评价协议 | 无逻辑异常定义 | 数据集公开 | 评价协议与“正常建模”原则 |
| PaDiM | 2021, ICPR | 预训练 CNN 多尺度 patch 特征 + 多元高斯建模 | 无显式关系建模 | 简单、无需训练、定位好 | 全局关系弱；高维协方差估计粗糙 | 官方代码公开 | 局部特征分布建模的起点 |
| PatchCore | 2022, CVPR | 名义正常 patch 记忆库 + coreset 采样 + 最近邻 | 无显式关系建模 | 局部结构异常强、无需训练 | 逻辑异常弱；对位置/背景敏感 | 官方代码公开 | V1 B0 的直接来源；V2 保留为局部基线 |
| GCAD / MVTec LOCO | 2022, IJCV | 局部 + 全局双分支学生-教师 | 全局分支学习整图上下文 | 首次系统定义逻辑异常并给出基线 | 全局分支仍是整图特征，元件语义弱 | 数据集公开；方法需自行实现 | 说明“为什么需要元件级表示” |
| ComAD | 2023, Advanced Engineering Informatics | 元件感知框架：先分解元件，再做可调节/逻辑检测 | 元件级统计与关系 | 显式元件视角、可解释 | 依赖元件分割质量；流程较重 | [GitHub](https://github.com/liutongkun/ComAD) 公开 | 元件属性 + 关系的整体框架 |
| EfficientAD | 2024, WACV | 轻量学生-教师 + 自编码器全局分支 | 自编码器学习全局约束 | 极快、工程友好 | 逻辑异常能力有限 | 官方代码公开 | 效率对照与轻量化思路 |
| CSAD | 2024, BMVC | 基础模型生成语义伪标签 → 元件分割网络 + Patch Histogram | 元件标签的局部直方图，位置相关异常 | 直接针对元件与位置逻辑异常；提供 TensorRT/ONNX | 依赖 SAM-HQ/Grounding-DINO，训练与显存成本高 | [GitHub](https://github.com/Tokichan/CSAD) 公开 | **借鉴元件分割 + 块直方图思想**；CPU 下用轻量替代 |
| SALAD | 2025, ICCV | 无手工标签的 composition map + composition branch | 直接建模组成图分布 | MVTec LOCO 96.1% AUROC；无需类别专用规则 | 依赖 SAM 生成前景/伪标签，训练成本高 | [GitHub](https://github.com/MaticFuc/SALAD) 公开 | **借鉴 composition map 表述与“组成分布”评分** |
| LogiCo | 2026, ECCV | 离散元件级特征空间 + 元件/patch 协同重建 + 分割图判别器 | 元件级重建与计数判别 | 统一逻辑/结构、SOTA | 训练复杂，需较多算力 | [GitHub](https://github.com/cnulab/LogiCo) 公开 | 元件级重建与计数意识的长期方向 |
| DINOv2 | 2024, TMLR | 自监督大规模预训练视觉基础模型 | 作为特征前端 | 稠密、跨类别、免微调 | 特征不等于语义元件 | 权重公开 | V1/V2 的特征骨干 |
| SAM | 2023, ICCV | 提示式通用分割基础模型 | 作为元件/前景提议 | 类别无关、边界好 | CPU 上全量推理昂贵 | 权重公开 | 元件分割的上界参考；本项目做了成本权衡 |

表中 CSAD/SALAD 的性能数字来自其论文摘要或作者 README；本项目**没有**复现这两个完整系统，也没有把它们的公开数字当作自己的结果。

## 3. 本项目选择的方法与理由

### 3.1 选择结论

V2 以 **CSAD 的“元件分割 + Patch Histogram”** 与 **SALAD 的“composition map + 组成分布建模”** 为主要借鉴对象，同时参考 **ComAD 的元件属性/关系框架**。不完整复现任何一个系统，而是借鉴其**中间表示与评分思想**，在现有 DINOv2 冻结特征框架内实现一个可在 CPU 上运行、可解释、可跨类别复用的元件级关系模型。

### 3.2 为什么不直接运行 SAM/HQ-SAM 全流程

- CSAD 与 SALAD 的官方流程都依赖 SAM / HQ-SAM / Grounding-DINO 生成伪标签，再训练分割网络；本机为 CPU、约 32GB 内存，四类别约 3000 张图，全量 SAM 推理与分割网络训练成本过高。
- 课程项目允许“借鉴关键模块进行场景适配”，不要求完整复现多个大型开源项目。
- 因此把 SAM 的角色替换为**确定性的经典前端**：边界背景建模 + LAB 色度/饱和度阈值 + 形态学 + 连通域得到前景；再用 DINOv2 patch 特征 + SLIC 超像素 + 学习到的 patch 码本得到 composition map。替换本身作为方法差异如实记录，并讨论其与 SAM 版本的差距。

### 3.3 具体借鉴的模块

| 来源 | 借鉴内容 | 本项目实现 |
|---|---|---|
| SALAD | composition map：把图像变成“每个像素属于哪个组成单元”的图 | DINOv2 patch 码本 + SLIC 超像素 → 元件标签图 |
| SALAD | 对组成图分布建模，而不是只对整图特征建模 | 正常元件描述子原型库 + 最近原型距离 |
| CSAD | Patch Histogram：用元件标签的（局部）直方图表达组成，降低绝对位置依赖 | 面积/计数/颜色/存在性的位置无关直方图分量 C0 |
| CSAD | 元件分割是逻辑异常的关键中间量 | 连通域 → 元件实例，逐个提取属性 |
| ComAD | 元件属性 + 元件间关系 | 面积、质心、颜色、紧致度、边界接触；成对方向/距离/面积比/邻接 |
| V1 | 正常模板库、正常验证集标定、分类型评价 | 保留同一套标定与评价协议 |

### 3.4 与现有系统的结合方式

```
RGB → 前景掩膜 → 产品规范化 → DINOv2 patch 特征
     → 元件标签图（composition map）→ 元件实例与属性
     → 关系描述子 → 正常原型库 → C0/C1/C2 异常分数
传统分支：RGB → LAB 颜色量化 → 形态学 → 连通域 → 同一套描述子 → T0/T1/T2
融合：正常验证集标定后 z-score 融合
```

传统与深度两条独立路线都保留；V2 新增的元件模型是深度路线内部的升级，融合是额外的综合方案。

## 4. 参考文献（已核验）

1. Bergmann P., Fauser M., Sattlegger D., Steger C. *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection.* CVPR 2019. arXiv:1901.04966.
2. Defard T., Setkov A., Loesch A., Audigier R. *PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization.* ICPR 2021. arXiv:2011.08785.
3. Roth K., Pemula L., Zepeda J., Schölkopf B., Brox T., Gehler P. *Towards Total Recall in Industrial Anomaly Detection.* CVPR 2022. arXiv:2106.08265.
4. Bergmann P., Fauser M., Sattlegger D., Steger C. *Beyond Dents and Scratches: Logical Constraints in Unsupervised Anomaly Detection and Localization.* IJCV 2022. DOI:10.1007/s11263-022-01578-9.（含 GCAD 与 MVTec LOCO AD）
5. Jin L., Jiang B., Liu T., Zhao Z., Li B., Du X., Jin X. *Component-aware anomaly detection framework for adjustable and logical industrial visual inspection.* Advanced Engineering Informatics, 2023. arXiv:2305.08509. <https://github.com/liutongkun/ComAD>
6. Batzner K., Heckler L., König R. *EfficientAD: Accurate Visual Anomaly Detection at Millisecond-Level Latencies.* WACV 2024. arXiv:2303.14535.
7. Hsieh Y.-H., Lai S.-H. *CSAD: Unsupervised Component Segmentation for Logical Anomaly Detection.* BMVC 2024. arXiv:2408.15628. <https://github.com/Tokichan/CSAD>
8. Fučka M., Zavrtanik V., Skočaj D. *SALAD — Semantics-Aware Logical Anomaly Detection.* ICCV 2025. arXiv:2509.02101. <https://github.com/MaticFuc/SALAD>
9. Zhang X., Xu M., Zhou X. *LogiCo: A Unified Framework for Logical and Structural Anomaly Detection.* ECCV 2026. arXiv:2606.28688. <https://github.com/cnulab/LogiCo>
10. Oquab M., et al. *DINOv2: Learning Robust Visual Features without Supervision.* TMLR 2024. arXiv:2304.07193.
11. Kirillov A., et al. *Segment Anything.* ICCV 2023. arXiv:2304.02643.

## 5. 本项目没有做的事（避免夸大）

- 没有复现 CSAD/SALAD/ComAD/LogiCo 的完整训练流程，也没有使用它们的官方权重。
- 没有使用 SAM/HQ-SAM 生成元件伪标签；这是明确的成本—精度权衡，不是等价替代。
- 视觉码本得到的“元件”是**无监督区域**，不等于人工语义实例；报告中使用“元件区域 / composition 区域”而非“已识别物理元件”。
- 没有引入图神经网络或视觉语言模型；关系建模采用可解释的成对描述子 + 原型匹配。

## 6. V2.1 实际引入记录（2026-12-10）

### 6.1 实际运行了哪个仓库

- 仓库：<https://github.com/Tokichan/CSAD>
- 本地路径：`work/third_party/CSAD`（`work/` 不进入 Git）
- 提交：`d46cf856b99bf056088b5f510fd984e04813583a`（2025-08-22）
- 许可证：Apache License 2.0
- 依赖：`timm`、`torch`；官方 `requirements.txt` 另含 CUDA/TensorRT/TFLite 等本项目未使用的重依赖。

### 6.2 尝试运行完整 CSAD 及其结果

官方 README 提供预训练模型包（Google Drive 文件 `1V_X0sMFgpplAZhH4_iCjiqNs1AIXAxT3`）。实际尝试：

1. `gdown` 直接下载：创建 0 字节 `.part` 后长时间无进展。
2. 改用 `drive.usercontent.google.com/download?...&confirm=t` 直链：HEAD 请求成功，返回 `application/octet-stream`、`Content-Length=841,601,932`，首字节为 `PK`（ZIP）。
3. 带 Range 断点续传的流式下载：多轮 `SSLError` / `ReadTimeout`，未能取得完整文件。

因此**完整 CSAD 推理（Patch Histogram + LGST，官方权重）没有跑通**。原因记录为：Google Drive 大文件在本网络下不稳定，不是代码或算力问题。

### 6.3 实际运行的官方关键模块

退而运行 CSAD 官方源码中的 **Patch Histogram 分支**：

- 文件：`models/onnx_model.py`
- 类：`FixedPatchClassDetector`
- 实际调用：`histogram()`、`patch_histogram()`、`mahalanobis()` 与 `forward()` 的官方实现
- 输入适配：把本项目的元件组成图（448×224）最近邻放大到 256×256，8 个码本标签 + 背景 = 9 类 one-hot
- 统计量：在正常 **train** 组成图上拟合 `hist_mean/hist_invcov/patch_hist_mean/patch_hist_invcov`
- 归一化：按 CSAD 原实现，用正常 **validation** 分数的 20%–80% 分位区间估计 mean/std
- 测试分数：`z(hist) + z(patch_hist)`

这与官方流程的差异：

| 项目 | CSAD 官方 | 本项目 V2.1 |
|---|---|---|
| 分割图来源 | 训练好的 Segmentor（SAM+HQ-SAM+Grounded-SAM 伪标签） | DINOv2 + SLIC + 凝聚合并的组成图 |
| 类别数 | 每类 5–6 个语义类 | 8 个码本类 + 背景 |
| 分支 | Patch Histogram + LGST | 仅 Patch Histogram |
| 权重 | 官方预训练 | 无权重，统计量在本项目正常数据上拟合 |
| 评价 | 官方 MVTec LOCO 测试集 | 本项目同划分测试集 |

### 6.4 结果与结论

| 类别 | CSAD-PH 逻辑 AUROC | CSAD-PH 结构 AUROC | 本项目 C0 逻辑 | 本项目 C0 结构 | V1 B2 逻辑 |
|---|---:|---:|---:|---:|---:|
| 早餐盒 | 0.811 | 0.519 | 0.812 | 0.564 | 0.950 |
| 果汁瓶 | 0.731 | 0.502 | 0.769 | 0.703 | 0.849 |
| 螺丝袋 | 0.582 | 0.559 | 0.575 | 0.562 | 0.600 |

结论：把 CSAD 的官方 Patch Histogram 评分器原样接到本项目的组成图上，逻辑异常分数与我们的 C0 kNN 基本相当（早餐盒几乎相同，螺丝袋略高，果汁瓶略低），并没有出现“换成先进评分器就提升”的情况。这反过来支持了 V2 的诊断：**瓶颈在组成图这一表示层，而不在评分函数**。同时，由于没有跑通 LGST 分支，不能把该结果与 CSAD 论文的 95% 级成绩直接比较。

复现命令：

```powershell
python scripts/v2_fetch_csad.py          # 尝试官方权重（本网络失败）
python scripts/v2_csad_ph.py --category breakfast_box
```

输出：`outputs/v2/<category>/experiment/csad_ph.json`、`csad_ph_predictions.csv`。
