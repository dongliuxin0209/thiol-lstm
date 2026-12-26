"""Freeze a new group split after cohort-wide exact-structure deduplication.

Only auxiliary records identical in connectivity to a target are excluded.
The rule is applied once before assigning folds and never depends on which
fold will be test. Similar structures, including other free thiols, stay.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from rdkit import Chem


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'source_inputs'
DEST = ROOT / 'inputs'
SPLIT_SEED = 20261226
N_FOLDS = 5


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def connectivity(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=False)


def assign_folds(thiols):
    sizes = Counter(row['family_id'] for row in thiols)
    order = sorted(sizes, key=lambda family: (
        -sizes[family],
        hashlib.sha256(f'{SPLIT_SEED}:{family}'.encode()).hexdigest()))
    loads = [0] * N_FOLDS
    family_fold = {}
    for family in order:
        fold = min(range(N_FOLDS), key=lambda index: loads[index])
        family_fold[family] = fold
        loads[fold] += sizes[family]
    for row in thiols:
        row['fold'] = str(family_fold[row['family_id']])
    return family_fold, loads


def clean_corpus(rows, smiles_column, target_keys):
    kept = []
    counts = Counter()
    for row in rows:
        key = connectivity(row[smiles_column])
        if key is None:
            counts['parse_failed'] += 1
            continue
        if key in target_keys:
            counts['exact_target_removed'] += 1
            continue
        row = dict(row)
        # Family labels from the old target cohort must not enter validation
        # partitioning. Use only this corpus member's own fixed scaffold.
        row['family_id'] = 'S:' + (row.get('family_scaffold') or
                                  row.get('connectivity_key') or row[smiles_column])
        row['leak_fold'] = ''
        row['connectivity_key'] = key
        kept.append(row)
        counts['kept'] += 1
    return kept, counts


def main():
    global SOURCE, DEST
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--out', type=Path, default=DEST)
    args = parser.parse_args()
    SOURCE, DEST = args.source.resolve(), args.out.resolve()
    DEST.mkdir(parents=True, exist_ok=True)
    source_paths = {name: SOURCE / name for name in
                    ('thiols.csv', 'metabolites.csv', 'chembl_syntax.csv')}
    target_rows = read_csv(source_paths['thiols.csv'])
    target_keys = {row['connectivity_key'] for row in target_rows}
    family_fold, loads = assign_folds(target_rows)
    write_csv(DEST / 'thiols.csv', target_rows, list(target_rows[0]))

    counts = {}
    for name, column in (('metabolites.csv', 'model_smiles'),
                         ('chembl_syntax.csv', 'smiles')):
        original = read_csv(source_paths[name])
        clean, count = clean_corpus(original, column, target_keys)
        fields = list(original[0])
        if 'connectivity_key' not in fields:
            fields.append('connectivity_key')
        write_csv(DEST / name, clean, fields)
        counts[name] = {'source': len(original), **count}

    overlap = {}
    for name in ('metabolites.csv', 'chembl_syntax.csv'):
        rows = read_csv(DEST / name)
        overlap[name] = len(target_keys & {row['connectivity_key'] for row in rows})
        if overlap[name]:
            raise RuntimeError(f'Target structure remains in {name}: {overlap[name]}')

    meta = {
        'protocol': 'cohort-wide exact-connectivity dedup before fold assignment; no per-fold corpus filtering',
        'split_seed': SPLIT_SEED,
        'model_seed': 17,
        'n_folds': N_FOLDS,
        'n_targets': len(target_rows),
        'n_families': len(family_fold),
        'fold_loads': loads,
        'family_fold': family_fold,
        'corpus_counts': counts,
        'target_overlap': overlap,
        'source_sha256': {name: sha256(path) for name, path in source_paths.items()},
        'output_sha256': {name: sha256(DEST / name) for name in source_paths},
    }
    (DEST / 'splits.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                     encoding='utf-8')
    print(json.dumps({key: value for key, value in meta.items() if key != 'family_fold'},
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
