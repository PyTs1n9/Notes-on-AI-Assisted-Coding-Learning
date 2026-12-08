# V02 缺勤清洗前后的缺勤段迁移
import pandas as pd

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
raw = pd.read_csv('D:/Code/HuaWeiBei/dataset/student-mat.csv', sep=';')
check = pd.read_csv(data / 'V02_迁移_模拟.csv', sep=';')
rows = []
for name, frame in [('raw', raw), ('check', check)]:
    before = frame.loc[frame['G3'].notna(), 'absences'].astype(float)
    before = before.fillna(before.mean())
    median = before.median()
    after = before.mask(before.gt(30), median)
    dropped = before.ge(10) & after.lt(10)
    rows.append((name, int(before.ge(10).sum()), int(after.ge(10).sum()), int(dropped.sum())))
result = pd.DataFrame(rows, columns=['source', 'before_count', 'after_count', 'crossed_down'])
result.to_csv(output / 'V02_transitions.csv', index=False)
print(result.to_string(index=False))
