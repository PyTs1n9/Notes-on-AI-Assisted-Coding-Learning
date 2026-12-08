# R02 区分校内预警率与高风险构成
import pandas as pd

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
raw = pd.read_csv('D:/Code/HuaWeiBei/dataset/student-mat.csv', sep=';')
check = pd.read_csv(data / 'R02_学校_模拟.csv', sep=';')
for name, frame in [('raw', raw), ('check', check)]:
    kept = frame.dropna(subset=['G3']).copy()
    kept['risk_label'] = __R02_01__
    summary = kept.groupby('school')['risk_label'].agg(total='size', high='sum').reset_index()
    summary['within_school_rate'] = __R02_02__
    summary['share_of_all_high'] = __R02_03__
    summary.to_csv(output / f'R02_school_{name}.csv', index=False)
    print(name, summary.to_dict(orient='records'))
