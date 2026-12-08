# S01 按缺失量整理字段
import pandas as pd

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
raw = pd.read_csv('D:/Code/HuaWeiBei/dataset/student-mat.csv', sep=';')
check = pd.read_csv(data / 'S01_缺失_模拟.csv', sep=';')
rows = []
for name, table in [('raw', raw), ('check', check)]:
    counts = table.isna().sum()
    ordered = counts.sort_values(ascending=False, kind='stable')
    for field, count in ordered.items():
        rows.append((name, field, count, count * 100 / len(table)))
result = pd.DataFrame(rows, columns=['source', 'field', 'count', 'pct'])
result.to_csv(output / 'S01_missing.csv', index=False)
print(result.loc[result['source'].eq('check')].to_string(index=False))
