"""Stream a large, held-out LSTM sampling evaluation with intermediate checkpoints.

The five fold checkpoints are already trained. This script measures generation
coverage only: test molecules are never inserted into its generated pool.
"""
import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.deepmet_lstm import GrammarMasker, RNN, read_csv, sample_denovo

MILESTONES = (8_000, 50_000, 100_000, 200_000, 500_000, 1_000_000)


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def save_counts(path, counts):
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(('flat_smiles', 'generation_count'))
        writer.writerows(sorted(counts.items(), key=lambda item: (-item[1], item[0])))
    temp.replace(path)


def load_counts(path):
    with path.open(newline='', encoding='utf-8') as handle:
        return Counter({row['flat_smiles']: int(row['generation_count'])
                        for row in csv.DictReader(handle)})


def metrics(counts, sampled, parsed, free_sh, train_keys, family_targets):
    generated = set(counts)
    clean = generated - train_keys
    families = [{'family': name, 'targets': len(targets),
                 'hits': len(targets & clean),
                 'recall': len(targets & clean) / len(targets)}
                for name, targets in sorted(family_targets.items())]
    n_targets = sum(row['targets'] for row in families)
    n_hits = sum(row['hits'] for row in families)
    return {'n_sampled': sampled, 'n_parsed': parsed, 'n_free_sh': free_sh,
            'parse_rate': parsed / sampled, 'free_sh_rate': free_sh / parsed if parsed else 0,
            'n_unique': len(generated), 'n_unique_novel': len(clean),
            'novelty': len(clean) / len(generated) if generated else 0,
            'targets': n_targets, 'hits': n_hits,
            'recall_micro': n_hits / n_targets,
            'recall_macro': sum(row['recall'] for row in families) / len(families),
            'per_family': families}


def evaluate(fold, profile, seed, n, chunk, out):
    if n not in MILESTONES:
        raise ValueError('n must be one of the fixed milestone values')
    path = ROOT / 'weights' / f'LSTM_f{fold}_s{seed}.pt'
    if not path.is_file():
        raise FileNotFoundError(path)
    thiols = read_csv(ROOT / 'inputs' / 'thiols.csv')
    valid_fold = (fold + 1) % 5
    train = [row for row in thiols if int(row['fold']) not in (fold, valid_fold)]
    test = [row for row in thiols if int(row['fold']) == fold and row['path_b_ok'] == 'True']
    train_keys = {row['connectivity_key'] for row in train}
    family_targets = {}
    for row in test:
        family_targets.setdefault(row['family_id'], set()).add(row['connectivity_key'])
    model, vocab, _ = RNN.load(path, map_location='cuda')
    model.to('cuda').eval()
    masker = GrammarMasker(vocab.chars) if profile == 'constrained' else None
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / 'state.json'
    counts_path = out / 'generated_counts.csv'
    if state_path.exists() and counts_path.exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        counts = load_counts(counts_path)
        if (state['fold'], state['profile'], state['seed'], state['chunk']) != (fold, profile, seed, chunk):
            raise ValueError('Existing state belongs to a different run')
        done, parsed, free_sh = state['sampled'], state['parsed'], state['free_sh']
        curves = state['milestones']
    else:
        done = parsed = free_sh = 0
        counts = Counter()
        curves = []
    target = min((m for m in MILESTONES if m > done), default=n)
    started = time.monotonic()
    while done < n:
        batch = min(chunk, n - done, target - done)
        # Each batch has an independent deterministic seed so a saved state can resume.
        batch_seed = int.from_bytes(hashlib.sha256(
            f'{fold}:{profile}:{seed}:{done}'.encode()).digest()[:4], 'big')
        samples = sample_denovo(model, vocab, batch, batch_seed, masker=masker)
        done += batch
        for row in samples:
            if row['smiles']:
                parsed += 1
                if row['ok']:
                    free_sh += 1
                    counts[row['flat_smiles']] += 1
        if done == target:
            result = metrics(counts, done, parsed, free_sh, train_keys, family_targets)
            curves.append(result)
            save_counts(counts_path, counts)
            save_json(state_path, {'fold': fold, 'profile': profile, 'seed': seed,
                                   'chunk': chunk, 'sampled': done, 'parsed': parsed,
                                   'free_sh': free_sh, 'milestones': curves,
                                   'checkpoint': str(path.relative_to(ROOT)),
                                   'seconds_since_start': round(time.monotonic()-started, 1)})
            print(f'{profile} fold={fold} samples={done} micro={result["recall_micro"]:.3f} '
                  f'macro={result["recall_macro"]:.3f} unique={result["n_unique"]}', flush=True)
            target = min((m for m in MILESTONES if m > done), default=n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fold', type=int, choices=range(5), required=True)
    parser.add_argument('--profile', choices=('migration', 'constrained'), required=True)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--n', type=int, default=1_000_000)
    parser.add_argument('--chunk', type=int, default=1024)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    out = args.out or ROOT / 'work' / 'large_sampling' / args.profile / f'f{args.fold}_s{args.seed}'
    if not torch.cuda.is_available():
        parser.error('This large sampling run requires the available CUDA GPU')
    evaluate(args.fold, args.profile, args.seed, args.n, args.chunk, out)


if __name__ == '__main__':
    main()
