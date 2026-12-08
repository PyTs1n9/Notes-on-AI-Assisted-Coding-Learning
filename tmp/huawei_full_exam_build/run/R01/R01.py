# R01 审计缺失与重复的交集
import pandas as pd

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
raw = pd.read_csv('D:/Code/HuaWeiBei/dataset/student-mat.csv', sep=';')
check = pd.read_csv(data / 'R01_重复_模拟.csv', sep=';')
rows = []
for name, table in [('raw', raw), ('check', check)]:
    missing = table.isna().any(axis=1)
    duplicate = table.duplicated(keep='first')
    both = int((missing & duplicate).sum())
    rows.append((name, int(missing.sum()), int(duplicate.sum()), both))
result = pd.DataFrame(rows, columns=['source', 'missing_rows', 'duplicate_rows', 'both'])
result.to_csv(output / 'R01_audit.csv', index=False)
print(result.to_string(index=False))
