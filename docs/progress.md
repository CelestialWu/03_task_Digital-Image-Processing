# 进度
日期：2026-12-07（Asia/Shanghai）
当前：V2 开发中。V1 结果保持不变，V2 在独立分支 `v2` 和 `outputs/v2/` 下进行。

## V2 已完成
- 接手审计：V1 三个代表性样本重算分数与 `predictions.csv` 一致（最大差 <1e-16）；V1 主指标 B2/A2 可从现有文件复核。
- 建立 V2 分支与独立目录；新增 `src/v2_*.py`、`scripts/v2_*.py`、`demo/app_v2.py`。
- 下载并审计 4 个 MVTec LOCO 类别：splicing_connectors、screw_bag、breakfast_box、juice_bottle；逐完整镜像哈希由 `scripts/v2_download.py` 核验。
- 文献调研：核验 CSAD(BMVC2024)、SALAD(ICCV2025)、ComAD(2023)、LogiCo(ECCV2026)、GCAD/IJCV2022 等；写入 `docs/v2_literature_review.md`。
- 模块一：前景提取 + 产品规范化；模块二：DINOv2 组成图 + 超像素凝聚合并 + 元件属性/关系 + kNN 正常库；模块三：传统与深度融合。
- 真实调试修正 5 处（前景开运算删导线、背景超像素稀释、patch 坐标错误、原型平滑多峰、缺少分区直方图），记录在 `docs/v2_method_design.md`。
- 4 类别 V2 模型拟合完成，实验评价运行中。
- 演示系统 `demo/app_v2.py` 与 `demo/index_v2.html` 已实现多类别真实推理。
- 学习指南 `docs/v2_learning_guide.md`。

## V2.1 补充（2026-12-10）
- 实际克隆 CSAD 官方仓库（commit d46cf85，Apache-2.0），尝试下载 842MB 官方权重失败（Google Drive SSL/超时），改为实际运行官方 `FixedPatchClassDetector`（Patch Histogram 分支）；结果见 `outputs/v2/*/experiment/csad_ph.json`。
- 模块二复核：合并阈值 τ=0/0.15/0.30 + 细粒度+元件双层特征；双层特征在早餐盒/果汁瓶逻辑上 +2.9/+4.0，合并程度影响小且随类别变化。
- 模块一独立消融：同一模型只切换规范化，尺度 0.95 误报 1.00→0.10，旋转 3° 1.00/0.90→0.40/0.40，亮度问题仍在。
- 四场景工业需求/案例、T1 课程知识图、演示 OK/NG 面板已加入报告/PPT/指南。
- 清单与结果汇总：`docs/v2.1_update.md`、`docs/v2_experiment_results.md`。

## V2 待完成（仅本人动作）
- 报告封面姓名/学号待填写；腾讯会议讲解视频待录制；GitHub push 待本人授权。
- V2 的负向结果（元件模型未超过 V1 基线）已在报告与 `docs/v2_experiment_results.md` 中如实分析，不作为已验证贡献。

## V1 历史状态（保持不变）
日期：2026-12-03（Asia/Shanghai）
当前：Phase 0–4完成；Phase 5完成成像扰动拓展；Phase 6报告、PPT及演示材料与最终检查完成。
- 已克隆用户指定仓库，初始提交120c04e；项目位于课程实验目录/实验四。
- Python3.12.8，PyTorch2.9.1+cpu，torchvision0.24.1+cpu；CUDA不可用；32GB内存。
- 建立隔离venv，复用已有科学计算库（system-site-packages）；后续保存实际依赖版本。
- 官方新下载链接已定位，但本机TLS失败；已找到可访问的HF镜像，将固定revision并核验文件哈希。
- 测试评分前冻结协议，随后完成真实评价和案例分析；没有据测试案例修改模型。
## 已完成的真实产物
- 完整获取固定镜像928个文件，逐文件验证Git/LFS哈希。
- 数据审计通过：732张1700×850 RGB图像；360训练、60验证、119正常测试、108逻辑异常、85结构异常；193掩膜。无损坏、无缺失/孤立掩膜、无解码重复、无跨划分重复。
- 文献比较、源码依赖检查、方法设计与实验协议建立。
- 传统方案完成：高度/节距估计正常训练集2/2、3/3、5/5三种模式各120张；该统计是算法输出，不当作人工计数准确率。
- DINOv2正常特征提取约77秒，已完成三个种子深度结构模型与ResNet18局部记忆基线。
- 5项核心测试通过：空元件、阈值、饱和重叠、近邻映射和coreset可复现性。
- 主配置正常验证标定完成，首次测试前写入configs/frozen_protocol.json。
- 三随机种子全测试完成：每个312张、9种方法/消融，保存逐样本CSV、证据JSON、热图及汇总。
- 预注册K、memory、形态学核敏感性完成；20张正常图的亮度/平移压力实验完成。
- 原分辨率定位评价完成，sPRO独立重实现且标注4096-bin近似，无饱和阈值截断。
- A2逻辑AUROC94.30%；B0结构AUROC81.25%；B2三种子逻辑79.46%±0.92%。深度对B1的配对增益区间含零。
- 浏览器真实推理通过；HTTP正常/逻辑/结构图的12个方法输出与离线分数一致，最大差约2.22e-16，非法图像返回400。
- 在线/离线FP16精度对齐属于数值一致性修正；离线模型、阈值和测试指标未改变。OpenCV4.10.0.84已在项目venv内单独固定，全局环境未修改。
- 21页报告、19页PPT（含备注）、2页独立局限清单、讲稿、答辩问答与迁移说明已生成；使用本机Office文件导出API生成真实布局PDF，保留原生DOCX/PPTX。

- 最终报告21页、局限清单2页、PPT19页均已用本机Office真实导出并检查；图表、页码、正文与表格未发现裁切或遮挡，定性图标签重排后可读。
- 项目主体已于提交54b5dd9同步用户GitHub仓库；提交身份沿用该仓库已有初始提交作者，仅配置本仓库。

本人后续填写姓名学号、录制腾讯会议视频，并整合实验一至三提交；移动硬盘迁移遵循deliverables/guides/migration.md。完整局限见docs/limitations.md。

恢复入口：先阅读PROJECT_SPECIFICATION.md、AGENTS.md、docs/decisions.md和本文件；检查outputs/experiments各run_log.json与当前Python进程，不重复启动仍在运行的实验。默认命令从项目根目录使用.venv/Scripts/python.exe。
