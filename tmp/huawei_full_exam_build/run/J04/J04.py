# J04 逻辑回归与正类召回率
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

raw = pd.read_csv('D:/Code/HuaWeiBei/dataset/student-mat.csv', sep=';')
X = raw[['studytime', 'failures', 'traveltime', 'age']]
y = (raw['G3'] < 10).astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=17, stratify=y
)

import json
from sklearn.metrics import accuracy_score, recall_score

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)
prediction = model.predict(X_test)
result = {'accuracy': accuracy_score(y_test, prediction), 'recall': recall_score(y_test, prediction, pos_label=1)}
(output / 'J04_metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(result)
