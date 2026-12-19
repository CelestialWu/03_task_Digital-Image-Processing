# 工业装配中的逻辑异常检测

一袋螺丝里的每个零件都完好，数量却可能不对。这个项目用正常产品图像建立参考，分别检查局部外观和整体组成，研究哪些装配错误能从图像中识别出来。

实验使用 MVTec LOCO AD 的接线连接器、螺丝袋、早餐盒和果汁瓶。四类共用冻结的 DINOv2 骨干，各自建立正常特征库和判定阈值。演示系统使用 **B1** 判定，元件区域与关系图辅助检查。

![接线连接器的原图、前景、元件组成、区域关系和异常热图](outputs/v2/splicing_connectors/figures/case_logical_000.png)

上图展示接线连接器的分析过程。颜色表示自动划分的区域，连线表示空间关系。右侧热图用于比较不同分支，不能单凭连线推断电气连接是否正确。

## 快速核对结果

在项目根目录使用 Python 3.12。只核对已保存的预测时，运行以下命令即可。

~~~powershell
python -m pip install -r requirements-audit.txt
python scripts/evaluation/compare_predictions.py
~~~

脚本按产品、测试类型和图像编号配对预测。每类分别计算正常对逻辑异常、正常对结构异常的图像级 AUROC，再对四类等权平均。

| 方法 | 逻辑 AUROC | 结构 AUROC |
|---|---:|---:|
| B1 · 局部近邻与全局视觉簇占比 | 80.64% | 83.00% |
| M0 · B1 与元件组成等权融合 | 80.28% | 79.66% |
| V4 · B1 与同标签区域记忆融合 | 80.19% | 81.72% |
| CSAD · 官方预训练权重，外部对照 | 97.14% | 93.51% |

本地镜像共有 1,406 张正常训练图、236 张正常验证图和 1,258 张测试图。测试集包含 437 张正常图、470 张逻辑异常图和 351 张结构异常图。每类以正常验证分数的第 95 百分位为阈值，严格超过阈值时报警。B1 误报 33 张，检出逻辑异常 247 张、结构异常 213 张。

## 启动四类检测系统

已有本地环境、数据和各类检查点时，直接运行下列命令，打开 [本机演示页面](http://127.0.0.1:8765)。选择对应产品后可以载入样本或上传图像。

~~~powershell
python scripts/demo/run_demo_v2.py
~~~

![早餐盒检测系统与各分支结果](outputs/acceptance/final_system.png)

## 从原图建立正常模型

首次运行时，在 Windows PowerShell 中创建环境。数据、权重和中间特征均在本地准备。已有数据时可跳过循环中的下载步骤，目录应为 data/raw/产品类别/train、validation、test 和 ground_truth。

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/data/download_weights.py
$categories = 'splicing_connectors','screw_bag','breakfast_box','juice_bottle'
foreach ($category in $categories) {
    python scripts/data/v2_download.py --category $category
    python scripts/training/v2_prepare.py --category $category
    python scripts/training/v2_fit.py --category $category
    python scripts/experiments/v2_evaluate.py --category $category
    python scripts/experiments/v2_localize.py --category $category
}
python -m pytest tests -q
python scripts/demo/validate_final_demo.py
~~~

[数据下载脚本](scripts/data/v2_download.py) 固定镜像版本并核对哈希。重新评价会写入 outputs/v2 下对应类别的实验目录。根目录的 run_all.ps1 保留早期接线连接器单类实验流程。

## 从检测差异到最终选型

### 传统方法能发现什么

对固定机位的接线连接器，颜色分割和连通域分析可以估计夹口数量、导线占比和接入高度。加入入口位置约束后，逻辑 AUROC 从 86.13% 升至 94.30%。换成形状和布局差异较大的产品，统一的几何规则更难定义。

![传统方法的颜色分割和区域测量](outputs/v2/figures/fig_t1_pipeline.png)

![四类产品的逻辑和结构异常检测结果](outputs/v2/figures/fig_cross_category.png)

### 元件分支能补回哪些漏检

在 470 张逻辑异常图中，B1 和 C0 共同检出 106 张，只有 B1 检出 141 张，只有 C0 检出 30 张，其余 193 张均漏检。C0 单独检出的样本中有 19 张来自螺丝袋。这促使我们测试分数融合。等权融合同时改变其他样本的排序，最终 M0 的逻辑 AUROC 比 B1 低 0.37 个百分点。

![互补检出与验证阈值波动](outputs/acceptance/complementarity_stability.png)

### 区域记忆是否改善结果

V4 在相同区域标签内比较深度特征，尝试保留面积和数量统计丢失的细节。修正未知标签处理后，果汁瓶逻辑 AUROC 从 86.31% 提高到 92.28%，其他三类下降。四类逻辑和结构差值的配对重抽样区间均跨过零，因此系统保留 B1。测试样本已多次用于分析，这些结果属于探索性复核。

![区域记忆与基线对比](outputs/v4/results/comparison.png)

### CSAD 的两条分支

分块直方图 PH 检查区域组成，师生网络 LGST 检查视觉差异。螺丝袋逻辑异常上 PH 更强，果汁瓶结构异常上 LGST 更强。完整模型在两项宏平均上均超过各独立分支。

![CSAD分支对照](outputs/csad_full/branch_comparison.png)

[CSAD](https://github.com/Tokichan/CSAD) 使用官方权重完成 1,494 张验证和测试图的推理。官方训练代码包含按测试 AUROC 选择检查点的流程，公开权重缺少完整训练记录，比较仅作外部参考。沿用源码版本 d46cf85，置于 work/third_party/CSAD，官方各类权重放在其 ckpt/pytorch_models 下。安装 timm==1.0.32 后运行 python scripts/csad/csad_full_inference.py。脚本会跳过已有记录，完整重跑需先另存并移走对应的预测 CSV。

## 代码与实验记录

| 入口 | 用途 |
|---|---|
| [src](src) · [demo](demo) | 算法、按类加载模型、网页及推理接口 |
| [最终配置](configs/final_method.json) | B1 主判定及辅助分支 |
| [V3 复算](scripts/experiments/v3_verify.py) | 使用已保存的验证和测试分数计算融合结果 |
| [V4 诊断](outputs/v4/diagnostics) | v4_diagnostics.py 和 v4_figures.py 分析分支互补性 |
| [V4 特征](outputs/v4/features) | v4_representation.py 生成四类区域特征与表示消融 |
| [V4 评价](outputs/v4/results) | v4_evaluate.py 调用 [区域记忆模型](src/v4_memory.py)，生成逐图分数、配对区间和敏感性结果 |
| [CSAD 记录](outputs/csad_full) | 预测、分支结果、案例及权重来源 |

V4 的三个子目录分别对应诊断、特征提取和评价。重新提取区域特征需要 V2 缓存及 [LogiCo](https://github.com/cnulab/LogiCo) 源码 ac724ff，放在 work/third_party/LogiCo。仅调用元件原型池化和空间回填函数。已有各类区域特征缓存时可直接运行评价。

~~~powershell
python scripts/experiments/v3_verify.py
python scripts/experiments/v4_diagnostics.py
python scripts/figures/v4_figures.py
python scripts/experiments/v4_representation.py
python scripts/experiments/v4_evaluate.py
~~~

图像来源为 [MVTec LOCO AD](https://www.mvtec.com/research-teaching/datasets/mvtec-loco-ad)，许可为 CC BY-NC-SA 4.0。图中分割、标注叠加及热图用于课程实验分析。
