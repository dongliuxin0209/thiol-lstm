from dataclasses import dataclass
SMILES_TOKENS = (
    'Br', 'Cl', 'Si', 'Se',
    'B', 'C', 'N', 'O', 'P', 'S', 'F', 'I',
    'b', 'c', 'n', 'o', 'p', 's',
    '(', ')', '[', ']', '=', '#', '-', '+', ':', '/', '\\', '.', '%',
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'H',
)

# 生成时默认禁用的字符：`.` 会把盐/多片段带进来，与「取最大片段」的预处理不一致

@dataclass
class GenConfig:
    forbid_dot: bool = True
    min_smiles_len: int = 4
