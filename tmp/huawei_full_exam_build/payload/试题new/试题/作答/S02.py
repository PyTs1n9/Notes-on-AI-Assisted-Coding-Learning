# S02 先删目标缺失，再按列填补
import pandas as pd

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
raw = pd.read_csv('D:/Code/HuaWeiBei/dataset/student-mat.csv', sep=';')

def fill(table):
    kept = __S02_01__
    kept['studytime'] = __S02_02__
    kept['school'] = __S02_03__
    return kept

for name, table in [('raw', raw), ('check', pd.read_csv(data / 'S02_填补_模拟.csv', sep=';'))]:
    filled = fill(table)
    print(name, 'deleted=', len(table) - len(filled), 'left=', filled[['studytime', 'school']].isna().sum().sum())
    if name == 'check':
        filled.to_csv(output / 'S02_filled.csv', index=False)
