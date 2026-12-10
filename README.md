# 工业装配逻辑异常检测与可解释定位

北京交通大学《数字图像处理》实验四。两套独立算法、真实数据评价、可解释定位和本地实时演示。

## V2 升级（2026-12）

V1 只完成接线连接器。V2 在保留 V1 的前提下：

- 扩展到 MVTec LOCO AD 四个类别（接线连接器、螺丝袋、早餐盒、果汁瓶）；
- 模块一：前景提取 + 产品规范化，修复 V1 "平移 8 像素误报 40%" 的成像敏感问题；
- 模块二：借鉴 CSAD/SALAD，实现 DINOv2 组成图 + 超像素合并 + 元件属性/显式关系 + 正常样本库 kNN；
- 模块三：传统与深度分数在正常验证集上标定后融合；
- 更新交互演示、报告、PPT 与学习指南。

V2 结论（详见 `docs/v2_experiment_results.md` 与报告）：

- 模块一带来明确鲁棒性收益：接线连接器 −8 像素误报率 40% → 5%，旋转 3° 100% → 5–10%，尺度 0.95 95% → 10%。
- 元件组成模型（C0）逻辑异常四类别平均 AUROC 0.711，低于 V1 视觉簇关系 B2 的 0.801；几何/关系描述子（C1/C2）进一步下降。这是一个如实报告的负向结果，原因在报告中逐条分析。
- 通用传统方案 T1 逻辑平均 0.735，说明经典方法仍有跨场景价值。
- 三分支融合 F_all 逻辑平均 0.805，与 B2 基本持平。

V2 阅读顺序：

1. `deliverables/report_v2/实验四_工业逻辑异常检测报告_V2.docx` / `.pdf`
2. `deliverables/presentation_v2/实验四_工业逻辑异常检测汇报_V2.pptx`
3. `docs/v2_learning_guide.md`：面向本科生的项目学习指南
4. `docs/v2_literature_review.md`、`docs/v2_method_design.md`、`docs/v2_experiment_results.md`

### V2.1 针对性补充（2026-12）

- **实际运行 CSAD 官方关键模块**：克隆 `Tokichan/CSAD`（commit `d46cf85`，Apache-2.0），运行其 `FixedPatchClassDetector`（Patch Histogram 分支）。完整 842MB 官方权重因 Google Drive SSL/超时未跑通，已如实记录。
- **模块二失败原因复核**：合并阈值 τ=0/0.15/0.30 对照 + “细粒度视觉簇 + 元件”双层特征。双层特征使早餐盒逻辑 0.812→0.841、果汁瓶 0.769→0.809；合并程度影响小且随类别变化。
- **模块一独立消融**：同一模型只切换是否规范化，尺度 0.95 误报率 1.00→0.10，旋转 3° 1.00/0.90→0.40/0.40；亮度问题仍在。
- **四场景工业需求与成功/失败案例**、**T1 课程知识对应与中间图**、**演示 OK/NG 面板**已加入报告/PPT/指南。

详见 [`docs/v2.1_update.md`](docs/v2.1_update.md)。

V2 演示：

```powershell
.\.venv\Scripts\python.exe scripts\run_demo_v2.py
# 浏览器打开 http://127.0.0.1:8765
```

V2 复现：`scripts/v2_download.py` → `v2_prepare.py` → `v2_fit.py` → `v2_evaluate.py` → `v2_localize.py` → `v2_robustness.py` → `v2_tables.py` → `v2_figures.py`。均需 `--category` 参数（`v2_tables`/`v2_figures` 可选）。

## V1 已完成结果

固定镜像Splicing Connectors：360正常训练、60正常验证、312测试；193异常掩膜。逐文件哈希与目录审计通过，无损坏、跨划分重复或缺失掩膜。

|方法（seed42）|全部AUROC|逻辑AUROC|结构AUROC|
|---|---:|---:|---:|
|A0中位RGB模板|68.80%|69.77%|67.56%|
|A1传统数量属性|83.21%|86.13%|79.50%|
|A2传统组成与关系|84.88%|94.30%|72.91%|
|B0 PatchCore-R18变体|70.00%|61.15%|81.25%|
|B1 DINO局部与组成|77.48%|79.01%|75.53%|
|B2 DINO局部、组成与关系|78.53%|80.33%|76.25%|

B2三随机种子逻辑AUROC：79.46%±0.92%。seed42对B1增益的配对区间跨零。详细分析在报告，所有不足集中在[docs/limitations.md](docs/limitations.md)。

## 阅读顺序

1. `deliverables/report/实验四_工业逻辑异常检测报告.docx`及PDF：完整报告。
2. `deliverables/presentation/实验四_工业逻辑异常检测汇报.pptx`：19页汇报及逐页备注。
3. `deliverables/guides/`：讲解稿、演示与提交检查、迁移说明。
4. `docs/defense_qa.md`：原理与答辩准备。
5. `PROJECT_SPECIFICATION.md`、`docs/progress.md`和`docs/decisions.md`：目标及真实过程。

## 快速启动

从项目根目录运行（Windows PowerShell）：

```powershell
.\.venv\Scripts\python.exe scripts\run_demo.py
```

浏览器打开`http://127.0.0.1:8764`。图像上传后实际计算，不播放预设截图；第一次推理含模型冷启动。仅监听本机。

## 从零复现

需要Python3.12，约32GB内存，至少8GB可用项目空间；本轮CPU即可运行。单独建模/评价为分钟级，首次下载约1.52GB图像及约135MB模型，耗时由网络决定。

```powershell
.\run_all.ps1 -Install -Download -Full
```

`-Install`创建本项目venv并安装CPU依赖；`-Download`核验并补全固定版本数据/权重；`-Full`包括预注册参数和成像压力实验。现有完整环境可省略`-Install`，现有完整数据可省略`-Download`。脚本遇到失败立即停止。报告/PPT构建使用Codex提供的文档Python或安装python-docx与python-pptx后运行`scripts/build_deliverables.py`；Windows渲染脚本使用本机Office文件导出API，不上传文档。

分步命令与参数：

```powershell
python scripts/download_data.py
python scripts/download_weights.py
python scripts/inspect_dataset.py
python scripts/extract_features.py --kind dino
python scripts/extract_features.py --kind resnet
python scripts/fit_models.py --method traditional
python scripts/fit_models.py --method resnet
python scripts/fit_models.py --method dino --seed 42
python scripts/run_experiment.py --seed 42
python scripts/evaluate_localization.py
python -m pytest tests -q
```

分步运行时`python`应指向本项目虚拟环境。三个种子、敏感性模型和图表的完整顺序见`run_all.ps1`。

## 数据、监督与评价

数据官方来源：[MVTec LOCO AD](https://www.mvtec.com/research-teaching/datasets/mvtec-loco-ad)。下载固定HF镜像Rafa612/mvtec_loco revision839fee8178c10d2e50afddc671238ba85d9975d9；文件清单、Git/LFS哈希在`data/source_manifest.json`。许可CC BY-NC-SA4.0。正常训练/验证比论文354/59多6/1张，本结果标注实际镜像协议，不作为论文原划分精确复现。

训练正常样本拟合模板、记忆和码本；正常验证集标定分数和95%阈值；测试标签和掩膜只进入评价。预训练DINOv2与ResNet18全部冻结，深度方案不使用传统掩膜或人工元件标签。PatchCore-R18是记录差异的变体。图像AUROC/AP精确计算；像素指标和sPRO为全原图4096-bin近似独立实现，尚未与官方评价器核验。

原始区域与非零缺陷编码保留，逻辑/结构分组沿用官方目录。可见邻近不等于电气导通，视觉簇不等于真实实例，夹口计数是几何估计。

## 产物与追溯

- `outputs/audit/`：清单、计数、尺寸、完整性、正常与测试样本图。
- `outputs/checkpoints/`：真实拟合模型（不进入Git）。
- `outputs/features/`：冻结特征缓存（不进入Git，FP16存储/FP32计算）。
- `outputs/experiments/`：验证标定、逐样本预测、证据JSON、图像与定位指标、运行记录；大热图不进入Git。
- `outputs/extensions/`：参数敏感性与成像压力逐样本记录。
- `outputs/figures/`：300DPI PNG、矢量PDF、图表来源清单和实际演示截图。
- `configs/frozen_protocol.json`：第一次测试前保存的协议和代码哈希。

测试后只修正在线FP32特征与离线FP16缓存之间的数值一致性，模型、阈值、评分与离线测试指标未改变；HTTP一致性检查另存日志。没有针对错误案例重新调参。

## 迁移与个人提交

整体复制本文件夹至移动硬盘，保留`data/`和`outputs/checkpoints/`；venv在新路径重建，方法见`deliverables/guides/migration.md`。大数据、权重、venv、缓存不上传Git，代码、配置、结果和整理材料保存在用户指定仓库。

姓名学号由本人填写；按讲稿录制腾讯会议视频。实验一至三保持原样，本项目不声称已经完成录制或最终课程邮箱提交。
