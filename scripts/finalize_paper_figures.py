"""Validate figure tables, merge figure PDFs and write the user-facing guide."""
import csv
import hashlib
import json
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '论文对照八图'
DATA = OUT / 'data'


def js(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    names=['01_留出生成覆盖率','02_严格留出Topk曲线','03_频率分布与ROC','03b_生成频率长尾分布',
           '04_生成质量多样性配对图','05_化学空间叠图','05b_五折化学空间',
           '06_频率与最近邻相似度','07_采样预算与覆盖率','08_质量查询结构排序实例']
    checks={}
    for name in names:
        with Image.open(OUT/f'{name}.png') as im:
            im.verify()
        assert len(PdfReader(OUT/f'{name}.pdf').pages)==1
        checks[name]={'png_bytes':(OUT/f'{name}.png').stat().st_size,
                      'pdf_bytes':(OUT/f'{name}.pdf').stat().st_size}
    writer=PdfWriter()
    for name in names:
        writer.append(str(OUT/f'{name}.pdf'))
    writer.add_metadata({'/Title':'LSTM 硫醇模型：论文对照八图','/Subject':'五折留出评估；每折每版100万次采样'})
    writer.write(OUT/'八图合订本.pdf')
    assert len(PdfReader(OUT/'八图合订本.pdf').pages)==10

    targets=rows(DATA/'target_frequencies.csv')
    ranks=rows(ROOT/'结果汇总'/'逐目标质量检索.csv')
    by_key={(r['profile'],r['thiol_id']):r for r in ranks}
    assert len(targets)==774
    for r in targets:
        assert (int(r['count'])>0)==bool(by_key[r['profile'],r['thiol_id']]['rank'])
    all_known={r['connectivity_key'] for r in rows(ROOT/'inputs'/'thiols.csv')}
    molecules=rows(ROOT/'inputs'/'thiols.csv')
    train={f:{r['connectivity_key'] for r in molecules if int(r['fold']) not in (f,(f+1)%5)} for f in range(5)}
    similarities=rows(DATA/'nearest_neighbor_samples.csv')
    for r in similarities:
        assert 0<=float(r['nearest_train_tc'])<=1
        assert r['smiles'] not in train[int(r['fold'])]
    space=rows(DATA/'chemical_space.csv')
    for r in space:
        if r['group'] in ('migration','constrained'):
            assert r['smiles'] not in all_known
    for r in js(DATA/'roc.json'):
        for mode in ('all_targets','generated_targets_only'):
            roc=r[mode]
            assert 0<=roc['auc']<=1
            assert roc['tpr'][0]==0 and roc['fpr'][0]==0
            assert roc['tpr'][-1]==1 and roc['fpr'][-1]==1
    topk=rows(DATA/'topk_1_to_30.csv')
    assert len(topk)==300
    for p in ('migration','constrained'):
        for f in range(5):
            rr=sorted([r for r in topk if r['profile']==p and int(r['fold'])==f],key=lambda r:int(r['k']))
            assert [int(r['k']) for r in rr]==list(range(1,31))
            yy=[float(r['accuracy']) for r in rr]
            assert all(a<=b for a,b in zip(yy,yy[1:]))
    query=js(DATA/'query_example.json')
    for p,stat in query['profiles'].items():
        r=by_key[p,query['thiol_id']]
        assert stat['target_rank']==int(r['rank'])
        assert stat['candidate_count']==int(r['candidate_count'])
    checks['data_checks']={'targets':774,'topk_rows':300,'similarity_sample_rows':len(similarities),
        'projection_rows':len(space),'query_matches_independent_rank_report':True,
        'training_molecules_excluded_from_similarity':True,'known_molecules_excluded_from_generated_space_sample':True}
    (OUT/'检查记录.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')

    auc=js(DATA/'auc_summary.json')
    getauc=lambda p,mode:next(r['mean_fold_auc'] for r in auc if r['profile']==p and r['mode']==mode)
    totals=js(ROOT/'结果汇总'/'结果与完整性检查.json')['totals']
    guide=['# LSTM 硫醇模型：论文对照八图','',
           '**8 类图已生成，另附 2 张补充图；合订本共 10 页。** 每张图均提供 PNG 和矢量 PDF，可直接用于 PPT 或文稿。', '',
           '[打开八图合订本](八图合订本.pdf)', '',
           '数据来自已完成的新划分五折实验：基础版/增强版共用对应折的 LSTM 权重，各折各版采样 100 万次，单个训练随机种子 17。', '',
           '## 图与论文的对应关系', '', '| 图 | 文件 | 文献参照 | 本次实现与边界 |', '|---|---|---|---|']
    entries=[
        ('1','01_留出生成覆盖率','Fig. 3f','逐折命中数/比例、五折族宏平均配对点、总体微平均覆盖；387 个目标全计入分母。'),
        ('2','02_严格留出Topk曲线','Fig. 3b、3d','Top-1 对照及 k=1–30 的阶梯曲线，±10 ppm、生成频次排序，无答案插入。'),
        ('3','03_频率分布与ROC','Fig. 2g 及 ROC 验证','频率小提琴与两种 ROC：含未生成目标的主分析，以及仅已生成目标的条件分析。'),
        ('3 补充','03b_生成频率长尾分布','Fig. 2b','双对数频率–结构数散点图，按结构×折计数。'),
        ('4','04_生成质量多样性配对图','Fig. 2c–f 的对照思路','解析率、游离硫醇比例、唯一有效结构数及有效产出；真实 5 对配对点及均值。'),
        ('5','05_化学空间叠图','Fig. 1b','第0折同一坐标下切换已知/生成物叠放顺序；实际采用 Morgan 指纹 + PCA/t-SNE。'),
        ('5 补充','05b_五折化学空间','Fig. 1b','五折均展示；每列独立投影，不应横向比较坐标。'),
        ('6','06_频率与最近邻相似度','Fig. 2c','六个相同频率区间，Tanimoto 小提琴与箱线；与各自训练折比较。'),
        ('7','07_采样预算与覆盖率','Fig. 2b、3f 的验证思路','六个累计节点：唯一有效结构数、留出微平均和化学族宏平均。'),
        ('8','08_质量查询结构排序实例','Fig. 3c','留出同型半胱氨酸的理论质量查询，前15名棒棒糖图、前6名化学结构，两版分别展示。'),
    ]
    for index,name,ref,note in entries:
        guide.append(f'| {index} | [PNG]({name}.png) · [PDF]({name}.pdf) | {ref} | {note} |')
    guide += ['', '## 可以据此说什么', '',
              f"- 结构覆盖率：基础版 {totals['migration']['hits']}/387（{totals['migration']['recall_micro']*100:.2f}%），增强版 {totals['constrained']['hits']}/387（{totals['constrained']['recall_micro']*100:.2f}%）。",
              '- 增强版的有效硫醇产率更高，本次留出覆盖率未提高。单一训练种子下不能断言稳定的优劣或显著性。', '',
              '| ROC 口径（五折 AUC 平均） | 基础版 | 增强版 |','|---|---:|---:|',
              f"| 全部留出目标，未生成记为0（主分析） | {getauc('migration','all_targets'):.3f} | {getauc('constrained','all_targets'):.3f} |",
              f"| 仅已生成的留出目标（条件分析） | {getauc('migration','generated_targets_only'):.3f} | {getauc('constrained','generated_targets_only'):.3f} |", '',
              '**ROC 的背景不是已证实的假分子。** 它比较已知留出硫醇与未标注生成结构的频率富集，不能证明生成物在生物体内真实存在。条件 ROC 排除了未生成目标，因此必须与主分析和覆盖率一起解释。', '',
              '## 与论文不完全相同的地方', '',
              '1. 本轮为五折、一个训练种子，两版各折100万次。质量配对图只有5对，未虚构15对。',
              '2. 论文将各模型的频率平均；本次保留逐折严格评估，同一结构跨折可能作为不同观测重复计数。ROC 用逐折结果汇总，不能与论文 AUC 作直接数值对等比较。',
              '频率分布小提琴对大量背景结构按全量频次直方图加权抽取最多40000点用于绘图，387个留出目标均保留；ROC和AUC直接使用全量直方图精确累计，不使用绘图抽样。',
              '3. 频率区间沿用论文：1、2、3–10、11–30、31–100、>100。最近邻采用 Morgan 半径3、1024位；每折每版每组至多均匀抽1200个唯一结构，抽样种子固定，完整抽样量见 data/nearest_neighbor_sampling.csv。',
              '4. 化学空间图采用 Morgan 指纹经 PCA50 和 t-SNE2 降维；论文用 CDDD/UMAP。降维只用于事后可视化，不参与任何训练或模型选择；每版每折抽取至多1000个非已知结构。',
              '5. 查询实例为真实存在且该折留出的同型半胱氨酸，输入是理论中性精确质量，并非实测 m/z 或 MS/MS。按化合物身份选例用于解释工作流，不作为总体效果的证据。',
              '6. 这387个目标和族规则已用于旧项目，本轮仍属重新划分的内部评估，不能称为全新外部盲测。', '',
              '## 数据与检查', '',
              '- `data/` 包含频率分布、逐目标频次、ROC、k=1–30命中表、相似度样本和化学空间坐标。',
              '- `structure_images/` 保存查询实例的 RDKit 结构图。',
              '- `检查记录.json` 记录图文件验证、774条目标频次与独立检索结果的一致性、相似度训练排除、空间采样已知结构排除及300条Top-k数据的完整性。',
              '- 图中阴影小提琴描述抽样分布；配对点为折级观测。未将生成分子的巨大数量当作独立重复来制造显著性检验。', '',
              '生成脚本位于上一级 `scripts/prepare_paper_figures.py`、`plot_paper_figures.py`、`finalize_paper_figures.py`。']
    (OUT/'八图说明与结果.md').write_text('\n'.join(guide)+'\n',encoding='utf-8')
    print(json.dumps({'figure_pages':len(names),'target_frequency_rows':len(targets),
                     'checks':'passed','output':str(OUT)},ensure_ascii=False))


if __name__=='__main__':
    main()
