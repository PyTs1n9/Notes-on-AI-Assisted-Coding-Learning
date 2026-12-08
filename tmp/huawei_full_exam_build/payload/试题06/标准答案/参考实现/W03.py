# W03 筛查会泄漏标签的候选特征
import json
import pandas as pd
from sklearn.model_selection import train_test_split

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
raw = pd.read_csv('D:/Code/HuaWeiBei/dataset/student-mat.csv', sep=';')
raw['risk_label'] = raw['G3'].lt(10).astype(int)
candidates = ['studytime', 'G1', 'failures', 'G3', 'age', 'G2', 'traveltime', 'risk_label']
forbidden = {'G1', 'G2', 'G3', 'risk_label'}
allowed = [name for name in candidates if name not in forbidden]
X = raw[allowed]
y = raw['risk_label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=84, stratify=y)
result = {'features': X_train.columns.tolist(), 'test_rows': len(X_test), 'test_high': int(y_test.sum())}
(output / 'W03_manifest.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(result)
