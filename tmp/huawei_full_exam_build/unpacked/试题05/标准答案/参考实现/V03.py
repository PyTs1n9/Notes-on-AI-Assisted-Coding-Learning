# V03 训练中位数填补未知样本
import json
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
raw = pd.read_csv('D:/Code/HuaWeiBei/dataset/student-mat.csv', sep=';')
features = ['studytime', 'absences']
X_train, _ = train_test_split(raw[features], test_size=0.25,
                              stratify=raw['G3'].lt(10), random_state=53)
imputer = SimpleImputer(strategy='median')
imputer.fit(X_train)
check = pd.read_csv(data / 'V03_预测输入_模拟.csv', sep=';')
filled = imputer.transform(check[features])
result = pd.DataFrame(filled, columns=features)
result.insert(0, 'case_id', check['case_id'])
learned = dict(zip(features, imputer.statistics_.tolist()))
result.to_csv(output / 'V03_filled.csv', index=False)
(output / 'V03_train_medians.json').write_text(json.dumps(learned, indent=2), encoding='utf-8')
print(learned, result.to_string(index=False))
