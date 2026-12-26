# 输入与复现边界

本公开代码包从已经标准化的 CSV 开始；原始 HMDB/ChEMBL 导出、源记录授权、旧队列筛选与历史化学族构建不包含在发布包中。不要用测试成绩重新修改族标签或筛选规则。

`source_inputs/thiols.csv` 必需列：`thiol_id,name,model_smiles,connectivity_key,family_id,fold,path_b_ok`。保留原表全部其他列即可。`model_smiles` 为训练用 SMILES；`connectivity_key` 为 RDKit 非立体规范 SMILES；`family_id` 是事先固定的族标签；`fold` 会被重划分；此次全部 387 条 `path_b_ok` 为 `True`。若用其他数据，需检查质量检索脚本这一队列筛选条件。

`source_inputs/metabolites.csv` 必需列：`model_smiles,connectivity_key,family_scaffold,family_id,leak_fold`。

`source_inputs/chembl_syntax.csv` 必需列：`smiles,connectivity_key,family_scaffold,family_id,leak_fold`。

使用逗号分隔 CSV、UTF-8 编码与表头。输入应已完成去盐/最大片段、连接结构标准化、目标精确去重及固定化学族标签。此次参考队列在历史流程中基于骨架/泛骨架及 Morgan 相似性全链接规则定义族（阈值 0.65）。该历史过程不能仅凭本仓库中的输入重划分脚本重建。

`prepare_strict_inputs.py` 做两件事：根据固定族标签和种子 20261226 分配五折；从辅助语料移除与全体目标精确连接结构匹配的记录。它不是完整的原始化学数据库清洗器，也不承诺将任意辅助输入内部的重复记录自动合并。辅助输入内部是否去重需要在源数据准备阶段确认。

此次冻结数据为 387 个目标、165 个族；辅助 HMDB 语料由 1530 条移除 9 条精确匹配，ChEMBL 由 300000 条移除 18 条精确匹配。语法训练实际最多使用 150000 条训练记录。每轮测试折为 f，验证折为 (f+1)%5，其余三折训练。

脚本写入 `inputs/splits.json` 的输入/输出 SHA-256 可检测后续修改。`audit_strict_inputs.py` 必须在训练前通过。合成小样本只能用于检查程序，不能生成或冒充论文结果。
