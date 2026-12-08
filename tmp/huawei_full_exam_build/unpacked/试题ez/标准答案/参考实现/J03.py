# J03 分层划分与标准化
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
raw = pd.read_csv('D:/Code/HuaWeiBei/dataset/student-mat.csv', sep=';')
X = raw[['studytime', 'failures', 'traveltime', 'age']]
y = (raw['G3'] < 10).astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=23, stratify=y
)
scaler = StandardScaler()
train_scaled = scaler.fit_transform(X_train)
test_scaled = scaler.transform(X_test)
result = {'train_rows': len(X_train), 'test_rows': len(X_test),
          'train_positive': int(y_train.sum()), 'test_positive': int(y_test.sum()),
          'train_center': train_scaled.mean(axis=0).tolist(),
          'test_center': test_scaled.mean(axis=0).tolist()}
(output / 'J03_split.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(result)
