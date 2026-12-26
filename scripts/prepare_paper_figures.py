"""Compute post-hoc figure data from frozen fold outputs, never refitting models."""
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
import random

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import AllChem, Descriptors, Draw, rdFingerprintGenerator
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '论文对照八图'
DATA = OUT / 'data'
WORK = ROOT / 'work' / 'large_sampling'
PROFILES = ('migration', 'constrained')
BINS = ('1', '2', '3–10', '11–30', '31–100', '>100')
SAMPLE_CAP = 1200
SPACE_CAP = 1000
SEED = 20261226
FP = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024)
rdBase.DisableLog('rdApp.warning')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def save(name, data):
    (DATA / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def write_csv(name, rows):
    with (DATA / name).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bin_number(count):
    return 0 if count == 1 else 1 if count == 2 else 2 if count <= 10 else 3 if count <= 30 else 4 if count <= 100 else 5


def reservoir(items, seen, item, cap, rng):
    if len(items) < cap:
        items.append(item)
    else:
        position = rng.randrange(seen)
        if position < cap:
            items[position] = item


def weighted_roc(positive, negative):
    npos, nneg = sum(positive.values()), sum(negative.values())
    if not npos or not nneg:
        return {'auc': None, 'n_positive': npos, 'n_background': nneg, 'fpr': [], 'tpr': []}
    scores = sorted(set(positive) | set(negative), reverse=True)
    tp = fp = 0
    fpr, tpr = [0.], [0.]
    for score in scores:
        tp += positive[score]
        fp += negative[score]
        tpr.append(tp/npos)
        fpr.append(fp/nneg)
    auc = float(np.trapezoid(tpr, fpr))
    return {'auc': auc, 'n_positive': npos, 'n_background': nneg,
            'fpr': fpr, 'tpr': tpr}


def fingerprint(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        raise ValueError(smi)
    return FP.GetFingerprint(mol)


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    (OUT / 'structure_images').mkdir(exist_ok=True)
    thiols = read_csv(ROOT / 'inputs' / 'thiols.csv')
    all_known = {r['connectivity_key'] for r in thiols}
    known_fp = {key: fingerprint(key) for key in all_known}
    fingerprints = dict(known_fp)
    histograms, roc_rows, sampling, similarity = [], [], [], []
    space_samples = {}
    query = next(r for r in thiols if r['thiol_id'] == 'HMDB0000742')
    query_fold = int(query['fold'])
    query_mass = Descriptors.ExactMolWt(Chem.MolFromSmiles(query['connectivity_key']))
    query_results = {}
    target_frequency_rows = []
    for fold in range(5):
        train_rows = [r for r in thiols if int(r['fold']) not in (fold, (fold+1)%5)]
        test_rows = [r for r in thiols if int(r['fold']) == fold]
        train = {r['connectivity_key'] for r in train_rows}
        test = {r['connectivity_key'] for r in test_rows}
        reference_fp = [known_fp[key] for key in sorted(train)]
        for pi, profile in enumerate(PROFILES):
            print(f'PREPARE fold={fold} profile={profile}', flush=True)
            rng = random.Random(SEED + fold*101 + pi)
            buckets = [[] for _ in BINS]
            populations = [0] * len(BINS)
            space = []
            space_seen = 0
            negative_hist, generated_hist, positives = Counter(), Counter(), {}
            query_candidates = []
            path = WORK / profile / f'f{fold}_s17' / 'generated_counts.csv'
            with path.open(encoding='utf-8-sig', newline='') as stream:
                for row in csv.DictReader(stream):
                    smi, count = row['flat_smiles'], int(row['generation_count'])
                    if smi in test:
                        positives[smi] = count
                    if smi in train:
                        continue
                    generated_hist[count] += 1
                    if smi not in all_known:
                        negative_hist[count] += 1
                        space_seen += 1
                        reservoir(space, space_seen, (smi, count), SPACE_CAP, rng)
                    bi = bin_number(count)
                    populations[bi] += 1
                    reservoir(buckets[bi], populations[bi], (smi, count), SAMPLE_CAP, rng)
                    if fold == query_fold:
                        mol = Chem.MolFromSmiles(smi)
                        exact = Descriptors.ExactMolWt(mol)
                        if abs(exact-query_mass) <= query_mass*10e-6:
                            query_candidates.append({'smiles': smi, 'count': count,
                                'mass': exact, 'error_ppm': (exact-query_mass)/query_mass*1e6,
                                'is_target': smi == query['connectivity_key']})
            positive_hist = Counter(positives.get(smi, 0) for smi in test)
            conditional_hist = Counter({count: n for count, n in positive_hist.items() if count > 0})
            for row in test_rows:
                target_frequency_rows.append({'fold': fold, 'profile': profile,
                    'thiol_id': row['thiol_id'], 'smiles': row['connectivity_key'],
                    'count': positives.get(row['connectivity_key'], 0)})
            for cls, hist in [('heldout', positive_hist), ('background', negative_hist), ('generated_nontraining', generated_hist)]:
                for count, number in sorted(hist.items()):
                    histograms.append({'fold': fold, 'profile': profile, 'class': cls,
                                       'count': count, 'n_structures': number})
            roc_rows.append({'fold': fold, 'profile': profile,
                'all_targets': weighted_roc(positive_hist, negative_hist),
                'generated_targets_only': weighted_roc(conditional_hist, negative_hist)})
            space_samples[profile, fold] = space
            for bi, bucket in enumerate(buckets):
                sampling.append({'fold': fold, 'profile': profile, 'bin': BINS[bi],
                                 'population': populations[bi], 'sampled': len(bucket)})
                for smi, count in bucket:
                    if smi not in fingerprints:
                        fingerprints[smi] = fingerprint(smi)
                    sims = DataStructs.BulkTanimotoSimilarity(fingerprints[smi], reference_fp)
                    similarity.append({'fold': fold, 'profile': profile, 'bin': BINS[bi],
                                       'count': count, 'smiles': smi, 'nearest_train_tc': max(sims)})
            if fold == query_fold:
                query_candidates.sort(key=lambda r: (-r['count'], abs(r['mass']-query_mass), r['smiles']))
                total = sum(r['count'] for r in query_candidates)
                for rank, row in enumerate(query_candidates, 1):
                    row['rank'] = rank
                    row['fraction'] = row['count']/total
                    if rank <= 6:
                        image_path = OUT / 'structure_images' / f'{profile}_rank{rank}.png'
                        mol = Chem.MolFromSmiles(row['smiles'])
                        image = Draw.MolToImage(mol, size=(600, 340))
                        image.save(image_path)
                query_results[profile] = {'candidate_count': len(query_candidates),
                    'generated_count_in_window': total,
                    'target_rank': next((r['rank'] for r in query_candidates if r['is_target']), None),
                    'candidates': query_candidates}
            print(f'FINISHED fold={fold} profile={profile}', flush=True)
    write_csv('frequency_histograms.csv', histograms)
    write_csv('target_frequencies.csv', target_frequency_rows)
    write_csv('nearest_neighbor_samples.csv', similarity)
    write_csv('nearest_neighbor_sampling.csv', sampling)
    save('roc.json', roc_rows)
    save('query_example.json', {'selection': 'identity-defined illustrative homocysteine example, not aggregate accuracy',
        'thiol_id': query['thiol_id'], 'name': query['name'], 'smiles': query['connectivity_key'],
        'fold': query_fold, 'mass': query_mass, 'ppm': 10, 'profiles': query_results})

    projections = []
    for fold in range(5):
        print(f'PROJECT fold={fold}', flush=True)
        records = []
        for row in thiols:
            role = 'test' if int(row['fold']) == fold else 'valid' if int(row['fold']) == (fold+1)%5 else 'train'
            records.append({'fold': fold, 'group': role, 'smiles': row['connectivity_key'], 'count': 0})
        for profile in PROFILES:
            for smi, count in space_samples[profile, fold]:
                records.append({'fold': fold, 'group': profile, 'smiles': smi, 'count': count})
        arrays = np.zeros((len(records), 1024), dtype=np.float32)
        for i, record in enumerate(records):
            smi = record['smiles']
            if smi not in fingerprints:
                fingerprints[smi] = fingerprint(smi)
            DataStructs.ConvertToNumpyArray(fingerprints[smi], arrays[i])
        reduced = PCA(n_components=50, random_state=SEED).fit_transform(arrays)
        # Joint embedding is descriptive only, and is never used in model fitting.
        try:
            embedder = TSNE(n_components=2, perplexity=30, init='pca', random_state=SEED,
                            learning_rate='auto', max_iter=750, n_jobs=1)
        except TypeError:
            embedder = TSNE(n_components=2, perplexity=30, init='pca', random_state=SEED,
                            learning_rate='auto', n_iter=750, n_jobs=1)
        coords = embedder.fit_transform(reduced)
        for record, (x, y) in zip(records, coords):
            projections.append({**record, 'x': float(x), 'y': float(y)})
    write_csv('chemical_space.csv', projections)
    rank_rows = read_csv(ROOT / '结果汇总' / '逐目标质量检索.csv')
    topk = []
    for profile in PROFILES:
        for fold in range(5):
            rows = [r for r in rank_rows if r['profile'] == profile and int(r['fold']) == fold]
            for k in range(1, 31):
                hit = sum(bool(r['rank']) and int(r['rank']) <= k for r in rows)
                topk.append({'profile': profile, 'fold': fold, 'k': k, 'hits': hit, 'targets': len(rows), 'accuracy': hit/len(rows)})
    write_csv('topk_1_to_30.csv', topk)
    save('methods.json', {'seed': SEED, 'folds': 5, 'training_seeds': 1, 'samples_per_fold_profile': 1000000,
        'fingerprint': 'Morgan radius 3, 1024 bits, RDKit', 'nn_sample_cap_per_fold_profile_bin': SAMPLE_CAP,
        'nn_bins': BINS, 'space_cap_per_fold_profile': SPACE_CAP,
        'chemical_space': 'joint PCA50 + t-SNE2 per fold; descriptive visualization only; differs from paper CDDD+UMAP',
        'ROC': 'per-fold heldout positives versus generated structures not in any of the 387 known targets; background is unlabelled, not proven negative',
        'ROC_primary': 'all heldout targets, assigning zero frequency to never-generated targets',
        'ROC_conditional': 'only generated heldout targets; explicitly conditional on generation',
        'NN_population': 'all generated free-thiol unique structures excluding that fold training structures; fixed uniform reservoir within each frequency bin',
        'query': 'homocysteine identity chosen for illustration; theoretical neutral mass, not observed spectrum',
        'rdkit_version': rdBase.rdkitVersion})
    print('ALL FIGURE DATA COMPLETE', flush=True)


if __name__ == '__main__':
    main()
