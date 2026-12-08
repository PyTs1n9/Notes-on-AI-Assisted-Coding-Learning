# Q03 构造联合特征并划分三份数据
import pandas as pd
from sklearn.model_selection import train_test_split

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
raw = pd.read_csv('D:/Code/HuaWeiBei/dataset/student-mat.csv', sep=';')
X = raw[['studytime', 'failures', 'age']].assign(combined=(raw['failures'].gt(0) & raw['studytime'].le(2)).astype(int))
y = raw['G3'].lt(10).astype(int)
X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, random_state=43, stratify=y)
X_train, X_valid, y_train, y_valid = train_test_split(
    X_dev, y_dev, test_size=0.25, random_state=44, stratify=y_dev)
rows = []
for name, features, labels in [('train', X_train, y_train), ('valid', X_valid, y_valid), ('test', X_test, y_test)]:
    rows.append((name, len(features), int(labels.sum()), labels.mean(), int(features['combined'].sum())))
result = pd.DataFrame(rows, columns=['split', 'rows', 'positive', 'positive_rate', 'combined_flag'])
result.to_csv(output / 'Q03_splits.csv', index=False)
print(result.to_string(index=False))
