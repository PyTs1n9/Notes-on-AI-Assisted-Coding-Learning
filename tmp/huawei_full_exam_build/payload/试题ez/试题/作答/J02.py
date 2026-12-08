# J02 缺勤替换与 9/10 标签
import pandas as pd

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
raw = pd.read_csv('D:/Code/HuaWeiBei/dataset/student-mat.csv', sep=';')

def clean(frame):
    clean_rows = __J02_01__
    count = clean_rows['absences'].astype(float)
    count = count.fillna(count.mean())
    median = count.median()
    unusual = __J02_02__
    clean_rows['absences'] = count.mask(unusual, median)
    clean_rows['risk_label'] = __J02_03__
    return clean_rows

for name, table in [('raw', raw), ('check', pd.read_csv(data / 'J02_缺勤_模拟.csv', sep=';'))]:
    result = clean(table)
    result.to_csv(output / f'J02_{name}.csv', index=False)
    print(name, 'rows=', len(result), 'high=', result['risk_label'].sum())
