# 文献调研与路线依据

核实日期：2026-12-03。下列文献用于界定问题、选择模块和比较监督条件；论文报告值不作为本项目实测结果。

## 问题脉络

工业异常检测常采用正常样本建模：训练阶段缺陷种类不完备，测试时需要识别未见异常。这一设定更准确地属于正常样本训练的单类检测；“无监督”在工业文献中经常沿用，但不能与训练数据混合且完全无标签的异常发现混为一谈。若加入人工元件掩膜或异常标签，应另列监督条件。

局部特征记忆方法衡量某个局部外观是否曾在正常图像中出现。正常零件错误组合时，每个局部仍可能找到正常近邻，因此局部距离不能充分表达整个产品的合法性。GCAD、EfficientAD扩展感受野，ComAD、CSAD引入元件组成统计，SALAD进一步学习组成图分布，LogiCo联合元件级和patch级重建。它们说明“元件关系”已有研究基础，本项目的关系模块必须通过自身消融验证，不能仅凭加入关系就宣称新颖。

## 文献对比

|文献与正式信息|输入与监督|核心方法及粒度|关系与定位|可复现性和局限|本项目用途|
|---|---|---|---|---|---|
|MVTec AD，Bergmann等，CVPR2019|正常训练图像，异常测试掩膜|建立工业外观异常基准|像素真值，图像AUROC等|主要覆盖外观缺陷，不能代替LOCO协议|背景|
|PaDiM，Defard等，ICPR2020工业机器学习研讨会；预印本2020|正常图像，ImageNet预训练CNN|对应位置patch高斯与Mahalanobis距离|依赖固定位置，输出距离图|位置变化可能影响对应关系；本文不把它作为必复现项|分布建模参照|
|PatchCore，Roth等，CVPR2022|正常图像，预训练CNN|多尺度局部特征、coreset记忆库、近邻距离|局部热图；缺少显式数量和组成约束|官方amazon-science/patchcore-inspection；骨干、采样、重加权会影响结果|通用深度基线|
|DRAEM，Zavrtanik等，ICCV2021|正常图像加合成异常|重建网络和判别网络联合学习|重建差异与分割|合成缺陷分布不等同真实逻辑异常；有额外纹理数据条件|合成监督背景|
|Beyond Dents and Scratches，Bergmann等，IJCV130:947–969，2022；GCAD与LOCO同一研究|正常训练、正常验证、带标签测试|局部与全局上下文建模，定义逻辑约束任务|提出sPRO处理定位歧义|官方数据与评价代码；需保留独立标注区域和饱和参数|任务、数据、指标依据|
|EfficientAD，Batzner等，WACV2024|正常图像与预训练教师|局部student–teacher加全局自编码分支|局部/全局误差图融合|需记录教师预训练及ImageNet惩罚条件；论文GPU速度不能外推本机CPU|局部与全局互补依据|
|ComAD，Liu等，Advanced Engineering Informatics58:102161，2023|正常图像，DINO预训练|视觉特征聚类形成元件表示、组成统计|元件占比及相关属性，结合PatchCore|官方勘误：最后Transformer block，模型约21M参数；簇不保证等于实例|元件表示借鉴|
|CSAD，Hsieh、Lai，BMVC2024|正常图像，基础模型自动伪标签|元件分割、Patch Histogram、LGST|全局/分区直方图和局部/全局误差；缺失区域参考正常图|官方环境Python3.10、CUDA；含HQ-SAM、GroundingDINO与训练分割器，复现链较重|重点方法分析|
|SALAD，Fučka、Zavrtanik、Skočaj，ICCV2025:21843–21852|正常图像，无手工类别标签|自动组成图与判别式组成分支|学习组成图的语义空间分布|官方实现公开；训练预算需单独核实；不将论文全类别结果与单类别本机结果并列排名|2025研究路线|
|LogiCo，Zhang、Xu、Zhou，arXiv2606.28688，2026|正常图像与预训练特征|离散元件特征、元件/patch协同重建、分割图判别器|统一结构、逻辑和数量异常|作者页面和仓库称ECCV2026接收；本次未独立核实最终出版社条目。代码cnulab/LogiCo公开，依赖需申请的DINOv3权重|2026研究路线，后续对照|
|DINOv2，Oquab等，TMLR2024；arXiv2304.07193|大规模自监督预训练，不使用本任务异常标签|ViT patch与全局表示|适合正常特征聚类，需另建异常评分|官方及facebook/dinov2-small公开权重；视觉簇语义需实际核验|主深度表示|
|AnomalyCLIP，Zhou等，ICLR2024|CLIP与辅助异常数据进行prompt学习|物体无关正常/异常提示词|图文相似度与局部响应|零样本目标类别不等于完全无异常训练；须区分外部监督|VLM背景|
|LogicAD，AAAI2025；arXiv2501.01767|正常参考图像与VLM文本特征|语义文本抽取与逻辑推断|文本证据解释，受视觉抽取可靠性影响|正式AAAI页面已核实；API成本、幻觉与提示配置另记|后续拓展|
|LogicQA，ACL2025 Industry Track，论文29|正常参考、VLM生成问题|通过视觉问答刻画合法状态|问题答案与异常解释|ACL正式论文页公开；不作为替代传统与深度主体的方法|后续拓展|

## 选择依据与拟实现差别

传统主线：中值滤波、HSV分割、形态学、夹口候选连通域与导线颜色区域；用正常训练样本建立多模板特征集合，再比较数量属性和相对接入位置。颜色与几何阈值只依据正常训练图像检查，正常验证集用于稳定性和阈值标定。可见邻近关系不等于已确认电气连通。

深度主线采用任务书路线二：冻结DINOv2-S/14，利用正常patch特征学习视觉码本，比较全局视觉簇占比、空间分区占比和簇质心关系。它不使用传统分割掩膜，也不使用人工元件标注。视觉簇面积不直接称为真实元件数量。局部特征记忆与结构评分通过正常验证分数标定后融合，分别保存局部与结构热图。

另实现ResNet18局部特征记忆基线，明确标为PatchCore-R18变体：骨干、单位归一化、候选池coreset和图像聚合方式均记录，不能称为论文原配置精确复现。CSAD完整复现留作资源升级方向，当前不冒用其方法名称或论文性能。

关系模块与ComAD、CSAD有明确思想联系；项目的工作是实现可复现的受控对比，分析空间关系是否提供独立增益。若消融没有增益，应报告实验结果并分析原因。

## 一手来源

1. [MVTec AD，CVF](https://openaccess.thecvf.com/content_CVPR_2019/html/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_CVPR_2019_paper.html)
2. [PaDiM](https://arxiv.org/abs/2011.08785)
3. [PatchCore，CVF](https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html)
4. [DRAEM](https://arxiv.org/abs/2108.07610)
5. [LOCO与GCAD原文](https://doi.org/10.1007/s11263-022-01578-9)
6. [EfficientAD原文](https://arxiv.org/abs/2303.14535)
7. [ComAD作者实现及勘误](https://github.com/liutongkun/ComAD)
8. [CSAD正式论文页](https://bmvc2024.org/proceedings/854/)，[全文](https://arxiv.org/html/2408.15628v2)，[作者实现](https://github.com/Tokichan/CSAD)
9. [SALAD正式论文页](https://openaccess.thecvf.com/content/ICCV2025/html/Fucka_SALAD_--_Semantics-Aware_Logical_Anomaly_Detection_ICCV_2025_paper.html)，[作者实现](https://github.com/MaticFuc/SALAD)
10. [LogiCo论文](https://arxiv.org/abs/2606.28688)，[作者实现](https://github.com/cnulab/LogiCo)
11. [DINOv2](https://arxiv.org/abs/2304.07193)，[作者实现](https://github.com/facebookresearch/dinov2)
12. [AnomalyCLIP](https://arxiv.org/abs/2310.18961)
13. [LogicAD正式论文页](https://ojs.aaai.org/index.php/AAAI/article/view/32433)
14. [LogicQA正式论文页](https://aclanthology.org/2025.acl-industry.29/)
