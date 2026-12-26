"""Shared LSTM data splitting and leakage checks."""
import hashlib
from collections import Counter

def fold_roles(fold, n_folds):
    return fold, (fold + 1) % n_folds

def split_thiols(thiols, fold, n_folds):
    test_f, valid_f = fold_roles(fold, n_folds)
    tr = [r for r in thiols if int(r['fold']) not in (test_f, valid_f)]
    va = [r for r in thiols if int(r['fold']) == valid_f]
    te = [r for r in thiols if int(r['fold']) == test_f]
    return tr, va, te

def split_metabolites(mets, tr, va, te, keep_family=False):
    """Return the frozen task-filtered corpus without consulting fold membership.

    Corpus construction removes only exact connectivity matches to the target
    cohort before assigning folds. No per-fold test lookup takes place.
    """
    return mets, Counter()

def holdout_metabolites(mets, frac, seed):
    """从预训练语料里按**族**留一小部分做早停验证。

    随机按分子留会把同一族的两个结构拆到两侧，验证损失偏乐观、早停点偏晚；按族留
    与主划分口径一致。留出比例默认 5%，只用于选 checkpoint，不参与任何报告数字。
    """
    if frac <= 0 or not mets:
        return mets, []
    keep, held = [], []
    for m in mets:
        g = m['family_id'] or ('K:' + (m.get('connectivity_key') or m['smiles']))
        h = int(hashlib.sha256(('%d:%s' % (seed, g)).encode()).hexdigest()[:8], 16) % 10000
        (held if h < frac * 10000 else keep).append(m)
    if not held:                       # 语料太小时至少留一条，避免验证集为空
        held = keep[-1:]
        keep = keep[:-1]
    return keep, held

def check_folds(tr, va, te, pre, syn=None):
    """训练前再断言一次；任何非 0 都说明数据被改过或开关用错。"""
    def keys(rows):
        return {r.get('connectivity_key') or r['smiles'] for r in rows}

    def fams(rows):
        return {r['family_id'] for r in rows if r.get('family_id')}

    problems = dict(
        structure_train_test=len(keys(tr) & keys(te)),
        structure_train_valid=len(keys(tr) & keys(va)),
        family_train_test=len(fams(tr) & fams(te)),
        family_train_valid=len(fams(tr) & fams(va)),
        pretrain_test=len({m['connectivity_key'] for m in pre} & keys(te)),
        pretrain_valid=len({m['connectivity_key'] for m in pre} & keys(va)),
    )
    if syn:
        problems.update(
            syntax_test=len(keys(syn) & keys(te)),
            syntax_valid=len(keys(syn) & keys(va)),
        )
    if any(problems.values()):
        raise RuntimeError('检测到数据泄漏，拒绝训练：%s' % problems)
    return problems
