# Q04 有预警名额时在验证集选阈值
import json
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score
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
X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=43)
X_train, X_valid, y_train, y_valid = train_test_split(X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=44)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)
prob = model.predict_proba(X_valid)[:, 1]
rows = []
for threshold in (0.25, 0.35, 0.40, 0.50):
    pred = prob >= threshold
    rows.append((threshold, int(pred.sum()), recall_score(y_valid, pred, zero_division=0)))
trials = pd.DataFrame(rows, columns=['threshold', 'alerts', 'recall'])
budget = 20
feasible = trials.loc[trials['alerts'].le(budget)]
selected = feasible.sort_values(['recall', 'threshold'], ascending=False).iloc[0]
threshold = float(selected['threshold'])
test_pred = model.predict_proba(X_test)[:, 1] >= threshold
result = {'threshold': threshold, 'alert_budget': budget, 'n_test': len(y_test),
          'alerts': int(test_pred.sum()), 'recall': recall_score(y_test, test_pred, zero_division=0)}
trials.to_csv(output / 'Q04_valid_policy.csv', index=False)
(output / 'Q04_test.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(trials.to_string(index=False), '\n' + str(result))
