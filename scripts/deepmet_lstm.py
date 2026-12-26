import argparse
import csv
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lstm_shared import chem as C  # noqa: E402
from lstm_shared import config as CF  # noqa: E402
from lstm_shared import data_utils as TT  # noqa: E402
from lstm_shared.constraints import SmilesGrammar  # noqa: E402
from lstm_shared.constraints import _LOCAL as _SMI_LOCAL  # noqa: E402

NEM_MASS = 125.047678

# ------------------------------------------------------------------ 词表（同官方 CLM Vocabulary）
REGEXPS = [
    ('brackets', __import__('re').compile(r'(\[[^\]]*\])')),
    ('2_ring_nums', __import__('re').compile(r'(%\d{2})')),
    ('brcl', __import__('re').compile(r'(Br|Cl)')),
]


def tokenize(smi):
    """与 CLM datasets.Vocabulary.tokenize 同一规则：方括号环境、%nn、Br/Cl 各算一个 token。"""
    def split_by(s, regs):
        if not regs:
            return list(s)
        name, rx = regs[0]
        parts = rx.split(s)
        out = []
        for i, p in enumerate(parts):
            if i % 2 == 0:
                out += split_by(p, regs[1:])
            else:
                out.append(p)
        return out
    return split_by(smi, REGEXPS)


class Vocab:
    def __init__(self, smiles_list):
        chars = set()
        for s in smiles_list:
            chars.update(tokenize(s))
        chars.discard('SOS')
        chars.discard('EOS')
        self.chars = ['<PAD>'] + sorted(chars) + ['SOS', 'EOS']
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for c, i in self.stoi.items()}
        self.pad = self.stoi['<PAD>']
        self.sos = self.stoi['SOS']
        self.eos = self.stoi['EOS']
        self.V = len(self.chars)

    def encode(self, smi):
        ids = [self.sos] + [self.stoi[t] for t in tokenize(smi)] + [self.eos]
        return ids

    def decode(self, ids):
        out = []
        for i in ids:
            if i == self.eos:
                break
            if i != self.sos:
                out.append(self.itos[int(i)])
        return ''.join(out)


# ------------------------------------------------------------------ 模型（同 CLM models.RNN）
class RNN(nn.Module):
    def __init__(self, V, embedding_size=128, hidden_size=1024, n_layers=3,
                 dropout=0.0, rnn_type='LSTM'):
        super().__init__()
        self.embedding = nn.Embedding(V, embedding_size)
        self.rnn = getattr(nn, rnn_type)(input_size=embedding_size,
                                         hidden_size=hidden_size,
                                         num_layers=n_layers, dropout=dropout)
        self.decoder = nn.Linear(hidden_size, V)
        self.n_layers, self.hidden_size, self.rnn_type = n_layers, hidden_size, rnn_type
        self.embedding_size, self.dropout_p = embedding_size, dropout
        self.vocab_chars = None
        self.sos = 0
        self.eos = 0

    def loss(self, padded, lengths):
        embedded = self.embedding(padded)
        packed = pack_padded_sequence(embedded, lengths, enforce_sorted=False)
        packed_out, _ = self.rnn(packed)
        out, _ = pad_packed_sequence(packed_out)
        logits = self.decoder(out)
        targets = padded[1:]
        n = min(logits.shape[0], targets.shape[0])
        return F.cross_entropy(logits[:n].reshape(-1, logits.shape[-1]),
                               targets[:n].reshape(-1), ignore_index=0)

    @torch.no_grad()
    def sample(self, n, max_len=200, temperature=1.0):
        device = self.embedding.weight.device
        ids = torch.full((1, n), self.sos, dtype=torch.long, device=device)
        pad_id = 0
        h = None
        if self.rnn_type == 'LSTM':
            h = (torch.zeros(self.n_layers, n, self.hidden_size, device=device),
                 torch.zeros(self.n_layers, n, self.hidden_size, device=device))
        else:
            h = torch.zeros(self.n_layers, n, self.hidden_size, device=device)
        out = torch.full((max_len, n), pad_id, dtype=torch.long, device=device)
        fin = torch.zeros(n, dtype=torch.bool, device=device)
        for t in range(max_len):
            emb = self.embedding(ids)
            o, h = self.rnn(emb, h)
            logits = self.decoder(o.squeeze(0)) / max(float(temperature), 1e-4)
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1).squeeze(-1)
            nxt = torch.where(fin, torch.full_like(nxt, pad_id), nxt)
            # 已结束的位置不参与后续步（EOS 保留在 out 里，decode 遇 EOS 停止）
            out[t] = nxt
            fin |= (nxt == self.eos)
            if bool(fin.all()):
                break
            ids = nxt.view(1, n)
        return [self.decode(out[:, i].cpu().tolist()) for i in range(n)]

    def decode(self, ids):
        out = []
        for i in ids:
            if i == self.eos:
                break
            if i != self.sos:
                out.append(self.vocab_chars[int(i)])
        return ''.join(out)

    def save(self, path, extra=None):
        torch.save(dict(state=self.state_dict(), vocab=self.vocab_chars,
                        cfg=dict(embedding_size=self.embedding_size,
                                 hidden_size=self.hidden_size,
                                 n_layers=self.n_layers, dropout=self.dropout_p),
                        extra=extra or {}), path)

    @classmethod
    def load(cls, path, map_location='cpu'):
        ck = torch.load(path, map_location=map_location, weights_only=False)
        v = Vocab.__new__(Vocab)
        v.chars = ck['vocab']
        v.stoi = {c: i for i, c in enumerate(v.chars)}
        v.itos = {i: c for c, i in v.stoi.items()}
        v.pad, v.sos, v.eos, v.V = v.stoi['<PAD>'], v.stoi['SOS'], v.stoi['EOS'], len(v.chars)
        cfg = ck.get('cfg', {})
        m = cls(v.V, **cfg)
        m.vocab_chars = v.chars
        m.sos, m.eos = v.sos, v.eos
        m.load_state_dict(ck['state'])
        m.eval()
        return m, v, ck.get('extra', {})


# ------------------------------------------------------------------ 数据
def read_csv(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def split_rows(fold, n_folds):
    thiols = read_csv(ROOT / 'inputs/thiols.csv')
    mets = read_csv(ROOT / 'inputs/metabolites.csv')
    syn = read_csv(ROOT / 'inputs/chembl_syntax.csv')
    tr, va, te = TT.split_thiols(thiols, fold, n_folds)
    pre, _ = TT.split_metabolites(mets, tr, va, te)
    syn_keep, _ = TT.split_metabolites(syn, tr, va, te)
    leak = TT.check_folds(tr, va, te, pre, syn_keep)
    return tr, va, te, pre, syn_keep, leak


def random_variants(smi, n, rooted=False):
    out, seen = [smi], {smi}
    if n <= 1:
        return out
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return out
    root = 0 if rooted else -1
    for _ in range(max(8, n * 6)):
        try:
            v = Chem.MolToSmiles(mol, rootedAtAtom=root, canonical=False, doRandom=True)
        except Exception:
            break
        if v not in seen:
            seen.add(v)
            out.append(v)
        if len(out) >= n:
            break
    return out


def make_tensors(smiles, vocab, max_len=200):
    seqs = []
    for s in smiles:
        ids = vocab.encode(s)
        if len(ids) <= max_len:
            seqs.append(ids)
    if not seqs:
        return None
    seqs.sort(key=len, reverse=True)
    T = max(len(x) for x in seqs)
    pad = torch.zeros((T, len(seqs)), dtype=torch.long)
    lens = torch.tensor([len(x) for x in seqs], dtype=torch.long)
    for i, x in enumerate(seqs):
        pad[:len(x), i] = torch.tensor(x)
    return pad, lens


def batches(smiles, vocab, batch_size, rng, max_len=200):
    idx = list(range(len(smiles)))
    rng.shuffle(idx)
    out = []
    for i in range(0, len(idx), batch_size):
        chunk = [smiles[j] for j in idx[i:i + batch_size]]
        t = make_tensors(chunk, vocab, max_len)
        if t is not None:
            out.append(t)
    return out


def train_stage(model, smiles, vocab, stage, epochs, lr, args, device, log,
                replay=None, val_smiles=None):
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)
    rng = random.Random(args.seed + {'syntax': 0, 'pretrain': 1, 'finetune': 2}[stage])
    best, best_epoch = math.inf, 0
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        train_batches = batches(smiles, vocab, args.batch_size, rng)
        if replay and stage == 'finetune':
            n_replay = max(1, round(len(train_batches) * args.replay / (1 - args.replay)))
            for _ in range(n_replay):
                k = min(args.batch_size, len(replay))
                t = make_tensors(rng.sample(replay, k), vocab)
                if t is not None:
                    train_batches.append(t)
            rng.shuffle(train_batches)
        running, seen = 0.0, 0
        for pad, lens in train_batches:
            pad = pad.to(device)
            loss = model.loss(pad, lens)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += float(loss) * len(lens)
            seen += len(lens)
        model.eval()
        val_batches = batches(val_smiles, vocab, args.batch_size, random.Random(1234))
        with torch.no_grad():
            vloss = float(np.mean([float(model.loss(p.to(device), l)) for p, l in val_batches]))
        entry = dict(stage=stage, epoch=epoch, train_loss=running / max(1, seen),
                     valid_loss=vloss, seconds=round(time.time() - t0, 1))
        log.write(json.dumps(entry) + '\n')
        log.flush()
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                          for k, v in entry.items()}), flush=True)
        if vloss < best:
            best, best_epoch = vloss, epoch
            model.save(args.out / (stage + '.pt'),
                       extra=dict(epoch=epoch, stage=stage, valid_loss=vloss,
                                  cfg=dict(embedding_size=128, hidden_size=1024,
                                           n_layers=3, dropout=0.0)))
        if args.patience and epoch - best_epoch >= args.patience:
            print('[%s] 早停：%d 轮无改善' % (stage, args.patience), flush=True)
            break
    return best, best_epoch


def cmd_train(args):
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if hasattr(Chem.rdBase, 'SeedRandomNumberGenerator'):
        Chem.rdBase.SeedRandomNumberGenerator(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    tr, va, te, pre, syn, leak = split_rows(args.fold, 5)
    if any(leak.values()):
        raise SystemExit('泄漏断言失败：%s' % leak)

    # 硫醇用 S-rooted 串（与 LSTM 一致）；代谢物/ChEMBL 用规范串
    tr_smi = [r['rooted_smiles'] for r in tr if r.get('path_b_ok') == 'True']
    va_smi = [r['rooted_smiles'] for r in va if r.get('path_b_ok') == 'True']
    te_smi = [r['rooted_smiles'] for r in te if r.get('path_b_ok') == 'True']
    # Fit the token vocabulary on training material only. Auxiliary early-stop
    # validation rows and thiol valid/test rows cannot define model features.
    pre_tr, pre_va = TT.holdout_metabolites(pre, 0.05, args.seed)
    syn_tr, syn_va = TT.holdout_metabolites(syn, 0.01, args.seed)
    vocab = Vocab([r['smiles'] for r in syn_tr][:args.syntax_limit] +
                  [r['model_smiles'] for r in pre_tr] + tr_smi)
    print('词表 %d 个 token' % vocab.V, flush=True)
    # 留出折可能含训练侧没出现过的 token（如 [C]）；训练/验证时跳过这些分子
    def in_vocab(rows):
        return [x for x in rows if all(t in vocab.stoi for t in tokenize(x))]
    va_smi = in_vocab(va_smi)
    te_smi = in_vocab(te_smi)
    # The holdout split was made before vocabulary fitting above.
    pre_va = [r for r in pre_va if all(t in vocab.stoi for t in tokenize(r['model_smiles']))]
    syn_va = [r for r in syn_va if all(t in vocab.stoi for t in tokenize(r['smiles']))]
    met_smi_tr = [r['model_smiles'] for r in pre_tr]
    met_smi_va = [r['model_smiles'] for r in pre_va]
    syn_smi_tr = [r['smiles'] for r in syn_tr][:args.syntax_limit]
    syn_smi_va = [r['smiles'] for r in syn_va]

    # 枚举口径与 LSTM 对齐：硫醇 S-rooted × enum；代谢物/ChEMBL 只做规范串（enum=1），
    # 否则预训练阶段每轮样本数放大 5 倍、早停点与算力都不可比。
    enum = args.enum
    tr_enum = []
    for s in tr_smi:
        tr_enum += random_variants(s, enum, rooted=True)
    met_enum = list(met_smi_tr)
    syn_enum = list(syn_smi_tr)

    cfg = dict(embedding_size=128, hidden_size=1024, n_layers=3, dropout=0.0)
    model = RNN(vocab.V, **cfg).to(device)
    model.vocab_chars = vocab.chars
    model.sos, model.eos = vocab.sos, vocab.eos
    print('参数量 %d' % sum(p.numel() for p in model.parameters()), flush=True)

    with (args.out / 'epochs.jsonl').open('a', encoding='utf-8') as log:
        if args.syntax_epochs > 0 and syn_enum:
            b, e = train_stage(model, syn_enum, vocab, 'syntax', args.syntax_epochs,
                               args.lr, args, device, log, val_smiles=syn_smi_va)
            print('syntax 最佳 %.4f @ e%d' % (b, e), flush=True)
            model, _, _ = RNN.load(args.out / 'syntax.pt', map_location=device)
            model.to(device)
        if args.pretrain_epochs > 0:
            b, e = train_stage(model, met_enum, vocab, 'pretrain', args.pretrain_epochs,
                               args.lr, args, device, log, val_smiles=met_smi_va)
            print('pretrain 最佳 %.4f @ e%d' % (b, e), flush=True)
            model, _, _ = RNN.load(args.out / 'pretrain.pt', map_location=device)
            model.to(device)
        # 回放：按 replay 比例混入代谢物批次（与 LSTM 的 metabolite replay 同源）
        b, e = train_stage(model, tr_enum, vocab, 'finetune', args.finetune_epochs,
                           args.finetune_lr, args, device, log,
                           replay=met_enum if args.replay > 0 else None,
                           val_smiles=va_smi)
        print('finetune 最佳 %.4f @ e%d' % (b, e), flush=True)
        model, _, _ = RNN.load(args.out / 'finetune.pt', map_location=device)
        model.to(device)

    # 词表外 token（留出折独有的 [C] 等）的测试分子单独跳过并记录数量
    te_ok = [s for s in te_smi if all(t in vocab.stoi for t in tokenize(s))]
    test = make_tensors(te_ok, vocab)
    with torch.no_grad():
        tce = float(model.loss(test[0].to(device), test[1]))
    (args.out / 'test.json').write_text(json.dumps(dict(
        test_ce=tce, n_test=len(te_smi), n_test_scored=len(te_ok)), indent=1), encoding='utf-8')
    (args.out / 'leakage.json').write_text(json.dumps(dict(leakage=leak), indent=1), encoding='utf-8')
    print('测试 CE %.4f' % tce, flush=True)


_SMI_RE = __import__('re').compile(
    '|'.join(__import__('re').escape(t) for t in sorted(CF.SMILES_TOKENS, key=len, reverse=True)))


def _expand_token(tok):
    """LSTM token → LSTM 字符级 SMILES token 序列（方括号环境 / %nn 按字符级词表重切）。"""
    if tok.startswith('[') or tok.startswith('%'):
        return _SMI_RE.findall(tok)
    return [tok]


def _clone_grammar(g):
    h = SmilesGrammar.__new__(SmilesGrammar)
    h.paren, h.bracket, h.ring = g.paren, g.bracket, dict(g.ring)
    h.n, h.prev = g.n, g.prev
    h.min_len, h.forbid_dot = g.min_len, g.forbid_dot
    return h


class GrammarMasker:
    """把 LSTM 的 SmilesGrammar（S-root + SMILES 语法状态机）套到 LSTM 词表上。

    状态机本身完全复用 `lstm_shared.constraints.SmilesGrammar`：首 token 必须 S、
    第二 token 必须 C/c（保证游离巯基），括号/方括号/环编号/EOS 门控同 LSTM。
    LSTM 的词表是「方括号环境整体一个 token、%nn 一个 token」，这里在模拟时把
    这些 token 拆成字符级子 token 逐个喂给状态机；结果按状态签名缓存。
    """

    def __init__(self, vocab_chars, min_len=None, forbid_dot=True):
        self.chars = list(vocab_chars)
        self.V = len(self.chars)
        cfg = CF.GenConfig(forbid_dot=forbid_dot)
        if min_len is not None:
            cfg = CF.GenConfig(min_smiles_len=min_len, forbid_dot=forbid_dot)
        self.cfg = cfg
        self.eos = self.chars.index('EOS')
        self.expansions = {}
        for i, tok in enumerate(self.chars):
            if tok in ('<PAD>', 'SOS', 'EOS'):
                continue
            exp = _expand_token(tok)
            bad = [x for x in exp if x not in _SMI_LOCAL]
            if bad:
                raise ValueError('token %r 展开后含未知字符 %s' % (tok, bad))
            self.expansions[i] = exp
        self._char_cache = {}
        self._mask_cache = {}
        self._n_out = 1 + len(CF.SMILES_TOKENS)

    @staticmethod
    def _sig(g):
        n = g.n
        ncat = 0 if n == 0 else (1 if n == 1 else (g.min_len if n >= g.min_len else 2))
        return (g.paren, g.bracket, tuple(sorted(g.ring.items())), g.prev, ncat,
                g.min_len, g.forbid_dot)

    def _char_mask(self, g):
        key = self._sig(g)
        cm = self._char_cache.get(key)
        if cm is None:
            cm = g.allow(self._n_out)
            self._char_cache[key] = cm
        return cm

    def mask_for(self, g):
        key = self._sig(g)
        m = self._mask_cache.get(key)
        if m is not None:
            return m
        mask = np.zeros(self.V, dtype=bool)
        cm0 = self._char_mask(g)
        for idx, exp in self.expansions.items():
            if len(exp) == 1:
                if cm0[_SMI_LOCAL[exp[0]]]:
                    mask[idx] = True
                continue
            sim = _clone_grammar(g)
            ok = True
            for sub in exp:
                if not self._char_mask(sim)[_SMI_LOCAL[sub]]:
                    ok = False
                    break
                sim.update(sub)
            if ok:
                mask[idx] = True
        if g.n >= g.min_len and g.closed:
            mask[self.eos] = True
        self._mask_cache[key] = mask
        return mask


@torch.no_grad()
def sample_constrained(model, vocab_chars, masker, n, max_len=200, temperature=1.0):
    """与 `RNN.sample` 相同的逐 token 采样，但每步只从语法状态机放行的 token 中采样。"""
    device = model.embedding.weight.device
    ids = torch.full((1, n), model.sos, dtype=torch.long, device=device)
    h = (torch.zeros(model.n_layers, n, model.hidden_size, device=device),
         torch.zeros(model.n_layers, n, model.hidden_size, device=device))
    out = torch.zeros((max_len, n), dtype=torch.long, device=device)
    fin = torch.zeros(n, dtype=torch.bool, device=device)
    states = [SmilesGrammar(masker.cfg) for _ in range(n)]
    eos = model.eos
    for t in range(max_len):
        emb = model.embedding(ids)
        o, h = model.rnn(emb, h)
        logits = model.decoder(o.squeeze(0)) / max(float(temperature), 1e-4)
        fin_list = fin.cpu().tolist()
        allowed = np.zeros((n, masker.V), dtype=bool)
        for i in range(n):
            if fin_list[i]:
                continue
            allowed[i] = masker.mask_for(states[i])
        allowed_t = torch.from_numpy(allowed).to(device)
        logits = logits.masked_fill(~allowed_t, -1e9)
        if any(fin_list):
            logits[fin] = -1e9
            logits[fin, 0] = 0.0
        nxt = torch.multinomial(F.softmax(logits, dim=-1), 1).squeeze(-1)
        nxt_cpu = nxt.cpu().tolist()
        for i, tok_id in enumerate(nxt_cpu):
            if fin_list[i] or tok_id == eos:
                continue
            for sub in masker.expansions[tok_id]:
                states[i].update(sub)
        out[t] = nxt
        fin |= (nxt == eos)
        if bool(fin.all()):
            break
        ids = nxt.view(1, n)
    return [model.decode(out[:, i].cpu().tolist()) for i in range(n)]


def sample_denovo(model, vocab, n, seed, chunk=512, temperature=1.0, masker=None):
    torch.manual_seed(seed)
    out = []
    left = n
    while left > 0:
        k = min(chunk, left)
        if masker is None:
            raws = model.sample(k, temperature=temperature)
        else:
            raws = sample_constrained(model, vocab.chars, masker, k,
                                      temperature=temperature)
        for raw in raws:
            mol = Chem.MolFromSmiles(raw) if raw else None
            if mol is None:
                out.append(dict(raw=raw, smiles='', ok=False))
                continue
            flat = C.flat_smiles(mol)
            n_sh, cls = C.thiol_class(mol)
            ok = n_sh > 0
            out.append(dict(raw=raw, smiles=Chem.MolToSmiles(mol), flat_smiles=flat,
                            ok=ok, n_sh=n_sh, thiol_cls=cls,
                            tier=C.deriv_tier(mol),
                            mw=round(C.Descriptors.MolWt(mol), 2)))
        left -= k
    return out


def cmd_evaluate(args):
    device = torch.device(args.device)
    model, vocab, extra = RNN.load(args.checkpoint, map_location=device)
    model.to(device).eval()
    thiols = read_csv(ROOT / 'inputs/thiols.csv')
    test_f = args.fold
    train_rows = [r for r in thiols if int(r['fold']) not in (test_f, (test_f + 1) % 5)]
    test_rows = [r for r in thiols if int(r['fold']) == test_f and r['path_b_ok'] == 'True']
    train_keys = {r['connectivity_key'] for r in train_rows}

    masker = GrammarMasker(vocab.chars) if getattr(args, 'constrained', False) else None
    samples = sample_denovo(model, vocab, args.n, args.seed, masker=masker)
    parsed = [s for s in samples if s['smiles']]
    ok = [s for s in parsed if s['ok']]
    counts = Counter(s['flat_smiles'] for s in ok)
    clean = Counter({k: v for k, v in counts.items() if k not in train_keys})
    targets = {r['connectivity_key'] for r in test_rows}
    fam_targets = {}
    for r in test_rows:
        fam_targets.setdefault(r['family_id'], set()).add(r['connectivity_key'])
    per_fam = []
    for fam, t in sorted(fam_targets.items()):
        hit = len(t & set(clean))
        per_fam.append(dict(family=fam, targets=len(t), hits=hit, recall=hit / len(t)))
    macro = sum(p['recall'] for p in per_fam) / max(1, len(per_fam))
    micro = sum(p['hits'] for p in per_fam) / max(1, sum(p['targets'] for p in per_fam))
    res = dict(
        n_sampled=len(samples), n_parsed=len(parsed), n_free_sh=len(ok),
        parse_rate=len(parsed) / max(1, len(samples)),
        free_sh_rate=len(ok) / max(1, len(parsed)),
        n_unique=len(counts), novelty=1 - len({k for k in counts if k in train_keys}) / max(1, len(counts)),
        recall_micro=micro, recall_macro=macro, targets=len(targets),
        per_family=per_fam,
        top_counts=sorted(counts.items(), key=lambda kv: -kv[1])[:10],
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'eval.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    brief = {k: res[k] for k in ('n_sampled', 'parse_rate', 'free_sh_rate', 'n_unique',
                                 'novelty', 'recall_micro', 'recall_macro')}
    print(json.dumps(brief, ensure_ascii=False, indent=1), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train')
    t.add_argument('--fold', type=int, default=1)
    t.add_argument('--out', type=Path, required=True)
    t.add_argument('--seed', type=int, default=17)
    t.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    t.add_argument('--batch-size', type=int, default=64)
    t.add_argument('--lr', type=float, default=1e-3)
    t.add_argument('--finetune-lr', type=float, default=1e-3)
    t.add_argument('--syntax-epochs', type=int, default=2)
    t.add_argument('--syntax-limit', type=int, default=150000)
    t.add_argument('--pretrain-epochs', type=int, default=100)
    t.add_argument('--finetune-epochs', type=int, default=100)
    t.add_argument('--enum', type=int, default=5)
    t.add_argument('--replay', type=float, default=0.1)
    t.add_argument('--patience', type=int, default=20)
    t.set_defaults(func=cmd_train)

    e = sub.add_parser('evaluate')
    e.add_argument('--checkpoint', type=Path, required=True)
    e.add_argument('--fold', type=int, default=1)
    e.add_argument('--out', type=Path, required=True)
    e.add_argument('--n', type=int, default=8000)
    e.add_argument('--seed', type=int, default=17)
    e.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    e.add_argument('--constrained', action='store_true',
                   help='套用 LSTM 的 S-root + SMILES 语法状态机约束解码')
    e.set_defaults(func=cmd_evaluate)
    args = p.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
