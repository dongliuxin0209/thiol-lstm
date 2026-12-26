"""Validate completed sampling and export publication-style comparison plots.

Run with a Python environment containing matplotlib and numpy. This script
reads frozen model outputs only; it neither tunes settings nor samples anew.
"""
import csv
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'work' / 'large_sampling'
OUT = ROOT / '结果汇总'
PROFILES = ('migration', 'constrained')
LABELS = {'migration': 'LSTM 基础版', 'constrained': 'LSTM 增强版'}
COLORS = {'migration': '#2367A8', 'constrained': '#DA7637'}
# Install a CJK font (for example Noto Sans CJK SC) for Chinese labels.
from matplotlib import font_manager
FONT = FontProperties(family=['Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans'])
FONT = FontProperties(fname=font_manager.findfont(FONT))
plt.rcParams.update({'font.family': FONT.get_name(), 'axes.unicode_minus': False,
                     'font.size': 11, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.dpi': 200})


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_csv(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save(fig, name):
    fig.savefig(OUT / f'{name}.png', bbox_inches='tight', facecolor='white')
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    states = {}
    integrity = []
    fold_rows = []
    curve_rows = []
    family_rows = []
    model_hashes = {}
    for profile in PROFILES:
        for fold in range(5):
            folder = WORK / profile / f'f{fold}_s17'
            state = read_json(folder / 'state.json')
            assert state['sampled'] == 1_000_000
            assert (state['profile'], state['fold'], state['seed']) == (profile, fold, 17)
            assert [row['n_sampled'] for row in state['milestones']] == [8000, 50000, 100000, 200000, 500000, 1000000]
            last = state['milestones'][-1]
            assert last['hits'] == sum(row['hits'] for row in last['per_family'])
            assert last['targets'] == sum(row['targets'] for row in last['per_family'])
            count_sum = count_unique = 0
            with (folder / 'generated_counts.csv').open(encoding='utf-8-sig', newline='') as stream:
                for row in csv.DictReader(stream):
                    count_sum += int(row['generation_count'])
                    count_unique += 1
            assert count_sum == state['free_sh'] == last['n_free_sh']
            assert count_unique == last['n_unique']
            assert 0 <= state['free_sh'] <= state['parsed'] <= state['sampled']
            integrity.append({'profile': profile, 'fold': fold,
                              'sampled': state['sampled'], 'count_sum': count_sum,
                              'count_unique': count_unique, 'passed': True})
            states[profile, fold] = state
            fold_rows.append({'version': LABELS[profile], 'profile': profile, 'fold': fold,
                              **{key: last[key] for key in ('n_sampled', 'n_parsed', 'n_free_sh',
                                 'n_unique', 'n_unique_novel', 'targets', 'hits',
                                 'recall_micro', 'recall_macro')}})
            for milestone in state['milestones']:
                curve_rows.append({'profile': profile, 'fold': fold,
                    **{key: milestone[key] for key in ('n_sampled', 'hits', 'targets',
                     'recall_micro', 'recall_macro', 'n_unique', 'n_unique_novel')}})
            for family in last['per_family']:
                family_rows.append({'profile': profile, 'fold': fold, **family})
    for fold in range(5):
        model_hashes[f'f{fold}_s17'] = sha256(ROOT / 'weights' / f'LSTM_f{fold}_s17.pt')
    mass = read_json(WORK / 'strict_heldout_mass_rank.json')
    shutil.copy2(WORK / 'strict_heldout_mass_rank_targets.csv', OUT / '逐目标质量检索.csv')
    totals = {}
    for profile in PROFILES:
        rows = [row for row in fold_rows if row['profile'] == profile]
        ns, np_, nf, nh, nt = [sum(row[key] for row in rows) for key in
                              ('n_sampled', 'n_parsed', 'n_free_sh', 'hits', 'targets')]
        fams = [row for row in family_rows if row['profile'] == profile]
        assert nt == 387 and len(fams) == 165
        assert mass['summary'][profile]['n_generated'] == nh
        totals[profile] = {
            'sampled': ns, 'parsed': np_, 'free_sh': nf, 'hits': nh, 'targets': nt,
            'parse_rate': np_ / ns, 'free_sh_per_parsed': nf / np_,
            'free_sh_per_sample': nf / ns, 'recall_micro': nh / nt,
            'macro_mean_across_folds': np.mean([row['recall_macro'] for row in rows]).item(),
            'macro_mean_across_165_families': np.mean([row['recall'] for row in fams]).item(),
            'sum_fold_unique_not_deduplicated_across_folds': sum(row['n_unique'] for row in rows),
        }
    write_csv('逐折指标.csv', fold_rows)
    write_csv('采样曲线数据.csv', curve_rows)
    write_csv('逐族召回.csv', family_rows)
    audit = {'sampling_integrity': integrity, 'model_sha256': model_hashes,
             'totals': totals, 'mass_rank': mass,
             'all_integrity_checks_passed': True}
    (OUT / '结果与完整性检查.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.2))
    for profile in PROFILES:
        ns = [x['n_sampled'] for x in states[profile, 0]['milestones']]
        micro, macro = [], []
        for index in range(len(ns)):
            points = [states[profile, fold]['milestones'][index] for fold in range(5)]
            micro.append(100 * sum(x['hits'] for x in points) / 387)
            macro.append(100 * np.mean([x['recall_macro'] for x in points]))
        axes[0, 0].plot(ns, micro, 'o-', color=COLORS[profile], label=LABELS[profile], lw=2)
        axes[0, 1].plot(ns, macro, 'o-', color=COLORS[profile], label=LABELS[profile], lw=2)
    for ax, title in zip(axes[0], ['A  留出结构召回（微平均）', 'B  留出化学族召回（五折宏平均）']):
        ax.set(xscale='log', xlabel='每折每版累计采样次数', ylabel='召回率（%）', title=title)
        ax.set_xticks([8000, 50000, 200000, 1000000], ['8千', '5万', '20万', '100万'])
        ax.grid(axis='y', alpha=.18)
        ax.legend(frameon=False)
    x = np.arange(5)
    for profile, offset in [('migration', -.19), ('constrained', .19)]:
        rows = [row for row in fold_rows if row['profile'] == profile]
        bars = axes[1, 0].bar(x + offset, [100 * row['recall_micro'] for row in rows],
                              width=.36, color=COLORS[profile], label=LABELS[profile])
        axes[1, 0].bar_label(bars, labels=[f"{row['hits']}/{row['targets']}" for row in rows], fontsize=9, padding=3)
    axes[1, 0].set(xticks=x, xticklabels=[f'第 {i} 折' for i in x], ylabel='留出结构召回率（%）',
                   ylim=(0, 82), title='C  100 万次时逐折召回')
    metric_keys = ['parse_rate', 'free_sh_per_parsed', 'free_sh_per_sample']
    for profile, offset in [('migration', -.19), ('constrained', .19)]:
        values = [100 * totals[profile][key] for key in metric_keys]
        bars = axes[1, 1].bar(np.arange(3) + offset, values, width=.36, color=COLORS[profile])
        axes[1, 1].bar_label(bars, fmt='%.1f%%', fontsize=9, padding=3)
    axes[1, 1].set(xticks=np.arange(3), xticklabels=['SMILES有效\n/全部采样', '游离硫醇\n/有效SMILES', '游离硫醇\n/全部采样'],
                   ylabel='比例（%）', ylim=(0, 110), title='D  生成质量（五折累计）')
    fig.suptitle('新划分 LSTM 评估｜5 折 × 1 个训练随机种子 × 每版每折 100 万次', fontsize=15, y=.995)
    fig.text(.5, .005, '同折两版共用权重；重复采样保留频次；无独立外部测试集，不代表生物学存在性。', ha='center', fontsize=10)
    fig.tight_layout(rect=[0, .025, 1, .96])
    save(fig, '01_召回与生成质量')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for profile in PROFILES:
        stat = mass['summary'][profile]
        topk = stat['topk_over_all_targets']
        axes[0].plot([int(key) for key in topk], [100 * value for value in topk.values()],
                     'o-', color=COLORS[profile], label=LABELS[profile], lw=2)
        axes[1].plot([int(key) for key in stat['topk_given_generated']],
                     [100 * value for value in stat['topk_given_generated'].values()],
                     'o-', color=COLORS[profile], label=LABELS[profile], lw=2)
    for ax in axes:
        ax.set(xlabel='候选排名 Top-k', ylabel='命中率（%）', ylim=(0, 105))
        ax.set_xticks([1, 3, 5, 10, 20, 30])
        ax.grid(alpha=.15)
        ax.legend(frameon=False)
    axes[0].set_title('A  全部 387 个留出目标作分母')
    axes[1].set_title('B  仅模型已生成的目标作分母')
    fig.suptitle('留出结构的精确质量检索｜±10 ppm｜按生成频次排序', fontsize=14)
    fig.text(.5, .005, '仅用对应折生成的结构，不插入参考答案；使用理论中性精确质量，无实验 MS/MS 验证。', ha='center', fontsize=10)
    fig.tight_layout(rect=[0, .03, 1, .92])
    save(fig, '02_留出质量检索')

    fig, axes = plt.subplots(1, 5, figsize=(16, 3.5), sharey=True)
    train_rows = []
    for fold, ax in enumerate(axes):
        folder = ROOT / 'work' / 'retraining_vocab_train_only' / f'f{fold}_s17'
        epochs = [json.loads(line) for line in (folder / 'epochs.jsonl').read_text().splitlines()]
        fine = [row for row in epochs if row['stage'] == 'finetune']
        best = min(fine, key=lambda row: row['valid_loss'])
        ax.plot([row['epoch'] for row in fine], [row['train_loss'] for row in fine], label='训练', color='#2367A8')
        ax.plot([row['epoch'] for row in fine], [row['valid_loss'] for row in fine], label='验证', color='#DA7637')
        ax.axvline(best['epoch'], linestyle='--', color='#777777', lw=.8)
        ax.set(title=f"第 {fold} 折｜最佳轮次 {best['epoch']}", xlabel='微调轮次')
        test = read_json(folder / 'test.json')
        test_total = next(row['targets'] for row in fold_rows if row['profile'] == 'migration' and row['fold'] == fold)
        train_rows.append({'fold': fold, 'best_finetune_epoch': best['epoch'],
                           'best_valid_loss': best['valid_loss'],
                           'test_ce': test['test_ce'], 'n_test_total': test_total,
                           'n_test_scored': test['n_test_scored'],
                           'n_test_out_of_vocab': test_total - test['n_test_scored']})
    axes[0].set_ylabel('交叉熵损失')
    axes[0].legend(frameon=False)
    fig.suptitle('硫醇微调：训练损失与验证损失（虚线为验证集选择的检查点）', fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, .91])
    save(fig, '03_微调训练验证曲线')
    write_csv('训练概况.csv', train_rows)

    base, enhanced = (totals[p] for p in PROFILES)
    lines = ['# 新划分 LSTM：完整训练与采样结果', '',
             '五折训练、两种解码方式各折 100 万次采样已全部完成。共 1000 万次采样，使用模型种子 17；所有结果来自本目录的新检查点。', '',
             '## 主要结果', '',
             '| 指标 | LSTM 基础版 | LSTM 增强版 |', '|---|---:|---:|']
    specs = [('留出结构召回', 'recall_micro'), ('五折宏平均族召回', 'macro_mean_across_folds'),
             ('165 个族等权平均召回', 'macro_mean_across_165_families'), ('SMILES 有效率（全部采样为分母）', 'parse_rate'),
             ('游离硫醇率（有效 SMILES 为分母）', 'free_sh_per_parsed'), ('游离硫醇产率（全部采样为分母）', 'free_sh_per_sample')]
    for label, key in specs:
        lines.append(f'| {label} | {100*base[key]:.2f}% | {100*enhanced[key]:.2f}% |')
    lines += [f"| 实际召回的留出结构 | {base['hits']}/387 | {enhanced['hits']}/387 |", '',
              '增强版提高了有效硫醇产率，但本次未提高留出结构召回。基础版多召回 2 个目标，差异为约 0.52 个百分点；单个训练随机种子不能支持稳定优劣或统计显著性的结论。', '',
              '![召回与质量](01_召回与生成质量.png)', '', '## 精确质量检索', '',
              '使用每折自己的生成结构池，剔除该折训练结构，不插入 HMDB 或其他参考答案。以理论中性精确质量 ±10 ppm 检索，按生成频次降序排序、再按质量误差打破平局。它不是实验质谱鉴定。', '',
              '| 指标（全部387个目标为分母） | 基础版 | 增强版 |', '|---|---:|---:|']
    for k in ('1', '5', '10', '20', '30'):
        values = [mass['summary'][p]['topk_over_all_targets'][k] for p in PROFILES]
        lines.append(f'| Top-{k} | {100*values[0]:.2f}% | {100*values[1]:.2f}% |')
    lines += ['', '![质量检索](02_留出质量检索.png)', '', '## 数据与可靠性边界', '',
              '- 全部 387 个目标硫醇保留；分折前仅从 HMDB 辅助语料剔除 9 条、ChEMBL 辅助语料剔除 18 条与目标相同连接结构的记录。其余游离 S–H 分子保留。',
              '- 固定旧族定义和 0.65 阈值，新分折种子为 20261226。每轮三折硫醇微调、一折验证、一折测试；词表只由训练侧语料拟合。',
              '- 五折检查的结构/族直接交集与辅助语料的测试结构交集均为零。完整性检查核对每份生成频次之和等于游离硫醇计数，10 个任务全部通过。',
              '- 全部结果属于重新划分的内部评估：这 387 个结构和族规则曾用于旧实验，重新洗牌不能得到全新的外部盲测集；预训练语料保留了相似骨架。',
              '- 去立体连接结构是召回单位；同结构的不同立体异构体不能据此区分。生成频率不代表体内存在概率或浓度。',
              '- 各折唯一结构数不能直接求和当作数据库唯一规模；本目录保存逐折候选与频次，尚未合并为新正式数据库。', '',
              '![微调曲线](03_微调训练验证曲线.png)', '',
              '五折最佳验证损失均出现在第 2–3 轮微调。继续训练后训练损失下降、验证损失上升，显示明显的过拟合趋势；因此本轮使用验证集选出的早期检查点，不能把持续下降的训练损失当作泛化能力持续改善。', '',
              '测试交叉熵与生成召回的分母不同：第 2 折有 1 个目标含训练词表外 token，未参与交叉熵计算；生成召回与质量检索仍把该目标计入全部 387 个目标的分母，没有据此删去难例。', '',
              '## 文件', '', '- `逐折指标.csv`：每折两版指标及召回分子数。',
              '- `逐族召回.csv`、`采样曲线数据.csv`：作图底表。',
              '- `训练概况.csv`：微调最佳轮次及测试交叉熵（仅描述，不用于选型）。',
              '- `结果与完整性检查.json`：汇总、计数检查和五份模型 SHA256。',
              '- `逐目标质量检索.csv`：逐目标检索结果，未生成目标也计入分母。',
              '- 所有图提供 PNG 和 PDF。']
    (OUT / '结果与讨论.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(totals, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
