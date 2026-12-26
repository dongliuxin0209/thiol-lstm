# Thiol LSTM — 硫醇化学语言模型

基于 LSTM 化学语言模型的硫醇候选结构生成与评价。项目借鉴 DeepMet 的研究思路，比较 **LSTM 迁移基础版**与**LSTM 约束增强版**。这是独立研究实现，并非 DeepMet 官方代码，也不是完整复现原论文的所有实验。

增强版使用同一折的 LSTM 检查点，在解码时增加 S-root 与 SMILES 语法约束；没有另行训练 Transformer。

## 文件

- `scripts/`：冻结输入、审计、训练、两版采样、质量检索、结果汇总及八类图的脚本。
- `lstm_shared/`：化学处理、SMILES 约束和数据划分工具。
- `docs/INPUTS.md`：输入格式、数据可用性和复现边界。
- `tests/`：轻量的划分与词表检查。

本仓库没有上传原始 HMDB/ChEMBL 数据、模型权重、完整生成库或原论文 PDF。获取原始数据时应遵守其提供方的使用条件。本仓库公开研究代码及必要运行说明；重跑全部实验需要按输入说明准备对应语料。历史化学族标签在此次重划分前已固定，本仓库的重划分脚本接受这些标签，不从零重建历史源数据。

## 环境

使用 Python 3.11。推荐独立虚拟环境，并根据硬件安装合适的 PyTorch 版本：

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

此次训练环境为 PyTorch 2.11.0+cu128、RDKit 2026.09.3、NumPy 2.4.6。`requirements.txt` 给出依赖范围，不承诺跨版本或不同 GPU 的逐位一致性。绘制中文图建议安装 Microsoft YaHei 或 Noto Sans CJK SC 字体。

## 运行顺序

将三份已标准化且具有固定化学族标签的 CSV 放在 `source_inputs/`，详见 [输入说明](docs/INPUTS.md)。执行：

```bash
python scripts/prepare_strict_inputs.py --source source_inputs
python scripts/audit_strict_inputs.py
python scripts/run_retraining.py
python scripts/run_large_sampling.py
python scripts/heldout_mass_rank.py
python scripts/summarize_results.py
python scripts/prepare_paper_figures.py
python scripts/plot_paper_figures.py
python scripts/finalize_paper_figures.py
```

训练输出为 `weights/` 与 `work/retraining_vocab_train_only/`；采样输出为 `work/large_sampling/{migration,constrained}/f{fold}_s17/`，两版分目录存放。结果汇总进入 `结果汇总/`，八类图进入 `论文对照八图/`。正式全流程计算量较大；采样脚本支持累计节点恢复，恢复时必须保持检查点、输入和采样参数一致。

单折采样示例（需先生成相应检查点）：

```bash
python scripts/evaluate_sampling_budget.py --fold 0 --profile migration --n 8000
python scripts/evaluate_sampling_budget.py --fold 0 --profile constrained --n 8000
```

## 数据划分与结论边界

在分折前从辅助语料中移除与全体目标**连接结构完全相同**的记录；保留其余含游离 S–H 的分子。整个化学族分到同一折，每轮 3 折训练、1 折验证、1 折测试。词表只用实际训练数据拟合，早停不使用测试折。输入散列及直接结构/族交集由审计脚本核查。

直接交集为零不代表排除了所有可能的偏倚：辅助语料保留相似结构，历史族定义并非在本次实验中全新盲法确定，目标来自既有开发队列。尚缺外部盲测、多种子重复和实验验证。ROC 的其他生成结构是未标注背景，不等于已证实的错误结构。

## 引用与许可

DeepMet: Qiang H, Wang F, Lu W, et al. *Language model-guided anticipation and discovery of mammalian metabolites*. Nature (2026). https://doi.org/10.1038/s41586-025-09969-x

CLM: Skinnider MA, Stacey RG, Wishart DS, Foster LJ. *Chemical language models enable navigation in sparsely populated chemical space*. Nature Machine Intelligence (2021). https://doi.org/10.1038/s42256-021-00368-1

相关模型/词表实现参考了 [skinniderlab/CLM](https://github.com/skinniderlab/CLM)。保留上游 MIT 许可及版权声明，见 [LICENSE](LICENSE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。引用本项目时请同时记录 Git 提交版本与相关方法文献。
