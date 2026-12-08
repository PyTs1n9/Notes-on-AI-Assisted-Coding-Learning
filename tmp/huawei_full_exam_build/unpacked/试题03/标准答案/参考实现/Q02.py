# Q02 追踪同一缺勤值的两次处理
import pandas as pd

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
raw = pd.read_csv('D:/Code/HuaWeiBei/dataset/student-mat.csv', sep=';')

def process(frame):
    kept = frame.dropna(subset=['G3']).copy()
    before = kept['absences'].astype(float)
    kept['filled_absence'] = before.isna()
    filled = before.fillna(before.mean())
    kept['replaced_absence'] = filled.gt(30)
    kept['absences'] = filled.mask(kept['replaced_absence'], filled.median())
    return kept

for name, frame in [('raw', raw), ('check', pd.read_csv(data / 'Q02_缺勤_模拟.csv', sep=';'))]:
    result = process(frame)
    print(name, result[['filled_absence', 'replaced_absence']].sum().to_dict())
    if name == 'check':
        result.to_csv(output / 'Q02_absence_check.csv', index=False)
