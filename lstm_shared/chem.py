import math

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog('rdApp.*')

REAL_THIOL_CLASSES = ('thiol_aliphatic_1o2o', 'thiol_aliphatic_3o', 'thiol_aromatic')
METALS = {'Mo', 'Pt', 'Ir', 'Ru', 'Rh', 'Pd', 'Fe', 'Cu', 'Zn', 'Mn', 'Co', 'Ni',
          'Se', 'As', 'Hg', 'Cd', 'Pb', 'Sn', 'Ge', 'Te'}
HALOGENS = {'F', 'Cl', 'Br', 'I'}


# ------------------------------------------------------------------ 解析
def parse(smi, keep_stereo=False):
    """SMILES -> Mol。去立体、取最大片段；解析失败返回 None。"""
    if not isinstance(smi, str) or not smi.strip():
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    if not keep_stereo:
        Chem.RemoveStereochemistry(mol)
    if len(Chem.GetMolFrags(mol)) > 1:
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
        mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            return None
    return mol


def flat_smiles(mol):
    """去立体的规范 SMILES（连接结构比较的统一口径）。"""
    if mol is None:
        return ''
    m = Chem.Mol(mol)
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)


# ------------------------------------------------------------------ 硫环境
def classify_s_atoms(mol):
    """逐 S 原子判定硫环境，返回 (thiols, others)。

    每项是 ``(atom_idx, class)``。H 不计入 ``GetDegree``，所以 S–H 的重原子邻居数为 1。
    """
    thiols, others = [], []
    if mol is None:
        return thiols, others
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != 'S':
            continue
        idx = atom.GetIdx()
        nbrs = atom.GetNeighbors()
        deg = atom.GetDegree()
        has_h = atom.GetTotalNumHs() >= 1
        bond_types = {b.GetBondTypeAsDouble() for b in atom.GetBonds()}

        if atom.GetIsAromatic():
            others.append((idx, 'S_heteroaromatic'))
            continue
        if 2.0 in bond_types:
            dbl = [b.GetOtherAtom(atom).GetSymbol() for b in atom.GetBonds()
                   if b.GetBondTypeAsDouble() == 2.0]
            if 'O' in dbl:
                others.append((idx, 'S_oxide'))
            elif 'C' in dbl:
                others.append((idx, 'S_thiocarbonyl'))
            else:
                others.append((idx, 'S_double_other'))
            continue
        if not has_h:
            syms = sorted(n.GetSymbol() for n in nbrs)
            if deg == 2 and syms == ['S', 'S']:
                others.append((idx, 'S_polysulfide_mid'))
            elif deg == 2 and 'C' in syms:
                others.append((idx, 'S_thioether_or_ester'))
            elif deg == 1:
                others.append((idx, 'S_thiocarbonyl_terminal'))
            else:
                others.append((idx, 'S_other_noH'))
            continue
        if deg != 1:
            others.append((idx, 'S_H_multiple_heavy'))
            continue
        nb = nbrs[0]
        sym = nb.GetSymbol()
        if sym == 'S':
            others.append((idx, 'S_persulfide_terminal'))
        elif sym == 'P':
            others.append((idx, 'S_thiophosphate'))
        elif sym == 'N':
            others.append((idx, 'S_sulfenamide'))
        elif sym == 'C':
            if nb.GetIsAromatic():
                thiols.append((idx, 'thiol_aromatic'))
            elif nb.GetHybridization().name == 'SP3':
                thiols.append((idx, 'thiol_aliphatic_1o2o' if nb.GetTotalNumHs() >= 1
                               else 'thiol_aliphatic_3o'))
            else:
                is_thioacid = any(
                    b.GetBondTypeAsDouble() == 2.0 and b.GetOtherAtom(nb).GetSymbol() == 'O'
                    for b in nb.GetBonds())
                thiols.append((idx, 'thioacid' if is_thioacid else 'thiol_sp2'))
        else:
            others.append((idx, 'S_unknown'))
    return thiols, others


def real_thiol_atoms(mol):
    """真正的游离硫醇 S 原子下标（排除硫代酸/硫代酰胺烯醇式）。"""
    thiols, _ = classify_s_atoms(mol)
    return [i for i, c in thiols if c in REAL_THIOL_CLASSES]


def thiol_class(mol):
    """(游离巯基数, 硫环境字符串)。字符串与筛选表的 ``SH_types`` 同口径。"""
    thiols, _ = classify_s_atoms(mol)
    cats = [c for _, c in thiols if c in REAL_THIOL_CLASSES]
    return len(cats), ';'.join(cats)


def deriv_tier(mol):
    """可衍生化分级：T1 脂肪族伯/仲；T2 芳香或叔；T3 多变/过大；X 不合格。"""
    if mol is None:
        return 'X'
    n_sh, _ = thiol_class(mol)
    if n_sh == 0:
        return 'X'
    mw = Descriptors.MolWt(mol)
    if mw < 76 or mw > 1200:
        return 'X'
    if any(a.GetSymbol() in METALS for a in mol.GetAtoms()):
        return 'X'
    cats = [c for _, c in classify_s_atoms(mol)[0]]
    tier = 'T1' if 'thiol_aliphatic_1o2o' in cats else 'T2'
    if mw > 800 or n_sh >= 2:
        tier = 'T3'
    n_hetero = sum(1 for a in mol.GetAtoms() if a.GetSymbol() in ('N', 'O'))
    if mw < 110 and n_hetero == 0:
        tier = 'T3'
    # 邻二硫醇 / α-巯基羰基：易氧化或成环，降级
    vicinal = Chem.MolFromSmarts('[SX2H][CX4][CX4][SX2H]')
    alpha = Chem.MolFromSmarts('[SX2H][CX4][CX3]=[OX1]')
    if (vicinal is not None and mol.HasSubstructMatch(vicinal)) or \
            (alpha is not None and mol.HasSubstructMatch(alpha)):
        tier = 'T3'
    return tier


# ------------------------------------------------------------------ 骨架
