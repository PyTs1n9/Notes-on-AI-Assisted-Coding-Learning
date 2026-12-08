# S04 逻辑回归与 LightGBM 同场比较
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
raw = pd.read_csv('D:/Code/HuaWeiBei/dataset/student-mat.csv', sep=';')
X = raw[['studytime', 'traveltime', 'age']].assign(ever_failed=raw['failures'].gt(0).astype(int))
y = raw['G3'].lt(10).astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=29)
models = {'LogisticRegression': make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
          'LightGBM': LGBMClassifier(n_estimators=50, num_leaves=7, random_state=29, n_jobs=1, verbosity=-1)}
rows = []
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    rows.append((name, f1_score(y_test, pred, zero_division=0), recall_score(y_test, pred, zero_division=0), len(y_test), int(y_test.sum())))
result = pd.DataFrame(rows, columns=['model', 'f1', 'recall', 'n_test', 'positive_test'])
result.to_csv(output / 'S04_metrics.csv', index=False)
print(result.to_string(index=False))
