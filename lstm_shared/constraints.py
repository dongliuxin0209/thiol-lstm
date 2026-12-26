import numpy as np
from . import config as CF
_LOCAL = {t: 1 + i for i, t in enumerate(CF.SMILES_TOKENS)}
_ELEM = frozenset(('Br', 'Cl', 'Si', 'Se', 'B', 'C', 'N', 'O', 'P', 'S', 'F', 'I',
                   'b', 'c', 'n', 'o', 'p', 's'))
_BOND = frozenset(('=', '#', '-', ':', '/', '\\'))
_DIGIT = frozenset('0123456789')
_IN_BRACKET = _ELEM | _DIGIT | frozenset(('H', '+', '-', ']'))


# ------------------------------------------------------------------ Path B
class SmilesGrammar:
    """Path B 的增量语法状态机：括号深度、方括号、环编号、EOS 门控。

    为什么不能只看步数
    ------------------
    「第 0 步 S、第 1 步 C/c、之后全放开」在随机权重下可解析率是 0/200：
    括号不闭合、环编号第三次出现、方括号里塞 ``=``、孤立 ``+`` —— 全是 RDKit 直接拒的串。
    这些不需要任何化学知识就能挡掉，而且挡在采样前比生成后过滤便宜得多。

    边界：只保证「SMILES 写法合法」，不保证价键合法（价键仍由 RDKit + G1 负责）。
    环编号按计数配对，不区分「开/闭」，因此 ``C11`` 这种同原子双开环也会被放行 —— 它本身
    是合法 SMILES（螺环），真正非法的是第三次出现，这一类被挡住了。
    """

    __slots__ = ('paren', 'bracket', 'ring', 'n', 'prev', 'min_len', 'forbid_dot')

    def __init__(self, cfg=None):
        cfg = cfg or CF.GenConfig()
        self.paren = 0
        self.bracket = False
        self.ring = {}
        self.n = 0
        self.prev = ''
        self.min_len = int(cfg.min_smiles_len)
        self.forbid_dot = bool(cfg.forbid_dot)

    # -------------------------------------------------- 掩码
    def allow(self, n_out=None):
        """当前状态下、SMILES 头局部下标上的合法集合。"""
        a = np.zeros(int(n_out or (1 + len(CF.SMILES_TOKENS))), dtype=bool)
        if self.n == 0:                                   # 定根：必须 S
            a[_LOCAL['S']] = True
            return a
        if self.n == 1:                                   # S 只能接单键碳
            a[_LOCAL['C']] = True
            a[_LOCAL['c']] = True
            return a
        if self.bracket:                                  # 方括号内：只允许原子式内容
            for ch in _IN_BRACKET:
                a[_LOCAL[ch]] = True
            if self.prev == '[':
                a[_LOCAL[']']] = False                    # [] 非法
            return a
        if self.prev == '(':                              # 分支开头允许带键级：C(=O) 合法
            for ch in _ELEM:
                a[_LOCAL[ch]] = True
            a[_LOCAL['[']] = True
            for ch in _BOND:
                a[_LOCAL[ch]] = True
            return a
        if self.prev in _BOND:                            # 键级之后必须接原子
            for ch in _ELEM:
                a[_LOCAL[ch]] = True
            a[_LOCAL['[']] = True
            return a
        for ch in _ELEM:
            a[_LOCAL[ch]] = True
        a[_LOCAL['[']] = True
        for ch in _BOND:
            a[_LOCAL[ch]] = True
        for ch in _DIGIT:
            if self.ring.get(ch, 0) < 2:                  # 第三次出现必然非法
                a[_LOCAL[ch]] = True
        if self.paren < 4:
            a[_LOCAL['(']] = True
        if self.paren > 0:
            a[_LOCAL[')']] = True
        if not self.forbid_dot:
            a[_LOCAL['.']] = True
        if self.n >= self.min_len and self.closed:        # 只有闭合且够长才允许收尾
            a[0] = True
        return a

    def update(self, ch):
        self.n += 1
        if self.bracket:
            if ch == ']':
                self.bracket = False
            self.prev = ch
            return
        if ch == '[':
            self.bracket = True
        elif ch == '(':
            self.paren += 1
        elif ch == ')':
            self.paren = max(0, self.paren - 1)
        elif ch in _DIGIT:
            self.ring[ch] = self.ring.get(ch, 0) + 1
        self.prev = ch

    @property
    def closed(self):
        return (self.paren == 0 and not self.bracket
                and all(v % 2 == 0 for v in self.ring.values()))
