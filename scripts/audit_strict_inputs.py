"""Fail before training if the frozen split or corpora violate the protocol."""
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT / 'inputs' / name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def keys(group):
    return {row['connectivity_key'] for row in group}


def families(group):
    return {row['family_id'] for row in group}


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    thiols = rows('thiols.csv')
    metabolites = rows('metabolites.csv')
    syntax = rows('chembl_syntax.csv')
    pre_keys, syn_keys = keys(metabolites), keys(syntax)
    meta = json.loads((ROOT / 'inputs' / 'splits.json').read_text(encoding='utf-8'))
    for name in ('thiols.csv', 'metabolites.csv', 'chembl_syntax.csv'):
        if sha256(ROOT / 'inputs' / name) != meta['output_sha256'][name]:
            raise RuntimeError(f'Frozen input changed: {name}')
    report = []
    for fold in range(5):
        train = [row for row in thiols if int(row['fold']) not in (fold, (fold + 1) % 5)]
        valid = [row for row in thiols if int(row['fold']) == (fold + 1) % 5]
        test = [row for row in thiols if int(row['fold']) == fold]
        entry = {
            'fold': fold, 'train': len(train), 'valid': len(valid), 'test': len(test),
            'train_test_structure': len(keys(train) & keys(test)),
            'train_valid_structure': len(keys(train) & keys(valid)),
            'train_test_family': len(families(train) & families(test)),
            'train_valid_family': len(families(train) & families(valid)),
            'pretrain_test_structure': len(pre_keys & keys(test)),
            'pretrain_valid_structure': len(pre_keys & keys(valid)),
            'syntax_test_structure': len(syn_keys & keys(test)),
            'syntax_valid_structure': len(syn_keys & keys(valid)),
        }
        if any(value for key, value in entry.items()
               if key not in {'fold', 'train', 'valid', 'test'}):
            raise RuntimeError(entry)
        report.append(entry)
    result = {'state': 'passed', 'folds': report,
              'corpus_counts': meta['corpus_counts']}
    dest = ROOT / 'work' / 'split_audit.json'
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
