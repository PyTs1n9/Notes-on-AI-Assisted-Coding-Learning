# W04 按验证集 AP 选双模型
import json
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
raw = pd.read_csv('D:/Code/HuaWeiBei/dataset/student-mat.csv', sep=';')
X = raw[['studytime', 'failures', 'traveltime', 'age']]
y = (raw['G3'] < 10).astype(int)
X_dev, X_test, y_dev, y_test = train_test_split(X, y, stratify=y, test_size=0.20, random_state=85)
X_train, X_valid, y_train, y_valid = train_test_split(X_dev, y_dev, stratify=y_dev, test_size=0.25, random_state=86)
models = {'LR': make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
          'LightGBM': LGBMClassifier(n_estimators=35, num_leaves=7, n_jobs=1, verbosity=-1)}
rows = []
for name, model in models.items():
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_valid)[:, 1]
    rows.append((name, average_precision_score(y_valid, proba)))
scores = pd.DataFrame(rows, columns=['model', 'valid_ap'])
winner = scores.sort_values(['valid_ap', 'model'], ascending=[False, True]).iloc[0]['model']
best = models[winner]
prediction = best.predict_proba(X_test)[:, 1]
report = {'winner': winner, 'n_test': len(y_test), 'test_ap': average_precision_score(y_test, prediction)}
scores.to_csv(output / 'W04_valid_scores.csv', index=False)
(output / 'W04_selected.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(scores.to_string(index=False), '\n' + str(report))
