# 迁移到移动硬盘

项目当前在课程“实验/实验四”文件夹。明天先复制，核验后再决定是否删除原件；本次没有移动或删除课程其他实验。

1. 将“实验四”复制到移动硬盘指定目录，保留隐藏的`.git`、`data/raw`、`data/weights`、`outputs/checkpoints`和`deliverables`。
2. `.venv`与`work`可不复制。`work/rejected_mirror`为审计淘汰的数据来源，不属于实验输入；渲染中间图也在work中。
3. `outputs/features`与各实验`maps`可保留以避免重算；省空间时可排除，它们能由固定代码重建。
4. 在新根目录执行`python -m venv .venv`，再按README安装CPU依赖；不能依赖旧路径的venv启动脚本。
5. 执行`python scripts/download_data.py`核验本地缓存哈希，完整时不重新下载；执行`python scripts/inspect_dataset.py`确认732张图和193个掩膜。
6. 启动演示，运行正常/逻辑/结构各一张；执行`python scripts/validate_demo.py`对照已保存离线分数。
7. 执行`git status`及`git remote -v`确认仓库；大数据、权重、venv、热图和特征缓存保持不入Git。
8. `run_all.ps1 -Install -Download -Full`可完整重建；报告/PPT源脚本按项目根目录解析资源，不要求固定盘符。

容量以资源管理器实际统计为准。源代码整理包不包含原始数据与大模型；移动硬盘复制则应保留这些目录，才能直接演示。
