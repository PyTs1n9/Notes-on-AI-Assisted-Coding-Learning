# V04 比较均衡权重对漏报的影响
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

raw = pd.read_csv('D:/Code/HuaWeiBei/dataset/student-mat.csv', sep=';')
X = raw[['studytime', 'failures', 'traveltime', 'age']]
y = (raw['G3'] < 10).astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=57, stratify=y
)

from sklearn.metrics import precision_score, recall_score

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
rows = []
for weight in (None, 'balanced'):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight=weight))
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    precision = precision_score(y_test, pred, zero_division=0)
    recall = recall_score(y_test, pred, zero_division=0)
    missed = y_test.eq(1) & (pred == 0)
    rows.append((weight or 'none', precision, recall, int(missed.sum())))
result = pd.DataFrame(rows, columns=['weight', 'precision', 'recall', 'false_negative'])
result.to_csv(output / 'V04_weights.csv', index=False)
print(result.to_string(index=False))
