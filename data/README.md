# 数据与权重

官方：[MVTec LOCO AD](https://www.mvtec.com/research-teaching/datasets/mvtec-loco-ad)。

引用：Bergmann P, Batzner K, Fauser M, et al. Beyond Dents and Scratches: Logical Constraints in Unsupervised Anomaly Detection and Localization. IJCV,2022,130:947–969. DOI10.1007/s11263-022-01578-9。

Copyright2022 MVTec Software GmbH；数据许可CC BY-NC-SA4.0，原始许可文本在LICENSE_DATA.txt。包含数据图像的示例和图表注明数据来源。

主实验镜像Rafa612/mvtec_loco revision839fee8178c10d2e50afddc671238ba85d9975d9，只获取splicing_connectors。官方档案未做字节交叉比对。source_manifest.json记录每个文件Git/LFS哈希，审计清单记录实际SHA256和划分。

raw/splicing_connectors/train/good360张；validation/good60张；test/good119张、logical_anomalies108张、structural_anomalies85张。原始分辨率1700×850，异常掩膜193张，defects_config.json保留编码和饱和参数。

weights/dinov2-small来自facebook/dinov2-small固定公开权重；ResNet18来自PyTorch官方模型端点。weights_manifest.json记录实际URL和SHA256。二者均冻结，不使用目标测试标签训练。

获取与核验：`python scripts/download_data.py`、`python scripts/download_weights.py`。原始数据与权重不进入Git。
