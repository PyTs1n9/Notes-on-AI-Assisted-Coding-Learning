# J02 缺勤替换与 9/10 标签
import pandas as pd

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
raw = pd.read_csv('D:/Code/HuaWeiBei/dataset/student-mat.csv', sep=';')

def clean(frame):
    clean_rows = frame.dropna(subset=['G3']).copy()
    count = clean_rows['absences'].astype(float)
    count = count.fillna(count.mean())
    median = count.median()
    unusual = count.gt(30)
    clean_rows['absences'] = count.mask(unusual, median)
    clean_rows['risk_label'] = clean_rows['G3'].lt(10).astype(int)
    return clean_rows

for name, table in [('raw', raw), ('check', pd.read_csv(data / 'J02_缺勤_模拟.csv', sep=';'))]:
    result = clean(table)
    result.to_csv(output / f'J02_{name}.csv', index=False)
    print(name, 'rows=', len(result), 'high=', result['risk_label'].sum())
