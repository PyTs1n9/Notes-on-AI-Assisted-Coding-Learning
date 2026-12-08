# V01 定位同时缺失的字段
import pandas as pd

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
raw = pd.read_csv('D:/Code/HuaWeiBei/dataset/student-mat.csv', sep=';')
check = pd.read_csv(data / 'V01_同行_模拟.csv', sep=';')
rows = []
for name, frame in [('raw', raw), ('check', check)]:
    a = frame['studytime'].isna()
    b = frame['absences'].isna()
    only_study = __V01_01__
    only_absences = __V01_02__
    both = __V01_03__
    rows.append((name, int(only_study.sum()), int(only_absences.sum()), int(both.sum()), int((~a & ~b).sum())))
    print(name, 'missing_per_field=', {'studytime': int(a.sum()), 'absences': int(b.sum())})
result = pd.DataFrame(rows, columns=['source', 'only_study', 'only_absences', 'both', 'neither'])
result.to_csv(output / 'V01_patterns.csv', index=False)
print(result.to_string(index=False))
