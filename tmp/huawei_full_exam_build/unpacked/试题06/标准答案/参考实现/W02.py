# W02 同时核对清洗前分母与标签分母
import pandas as pd

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
raw = pd.read_csv('D:/Code/HuaWeiBei/dataset/student-mat.csv', sep=';')
check = pd.read_csv(data / 'W02_标签_模拟.csv', sep=';')
rows = []
for name, frame in [('raw', raw), ('check', check)]:
    kept = frame.dropna(subset=['G3']).copy()
    kept['risk_label'] = kept['G3'].lt(10).astype(int)
    high = int(kept['risk_label'].sum())
    retained = len(kept) / len(frame)
    risk_rate = high / len(kept)
    rows.append((name, len(frame), len(kept), high, retained, risk_rate))
result = pd.DataFrame(rows, columns=['source', 'raw_rows', 'kept_rows', 'high', 'retention', 'risk_rate'])
result.to_csv(output / 'W02_labels.csv', index=False)
print(result.to_string(index=False))
