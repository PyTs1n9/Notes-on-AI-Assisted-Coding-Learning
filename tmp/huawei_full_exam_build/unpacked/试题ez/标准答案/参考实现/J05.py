# J05 阈值、漏报与误报
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

raw = pd.read_csv('D:/Code/HuaWeiBei/dataset/student-mat.csv', sep=';')
X = raw[['studytime', 'failures', 'traveltime', 'age']]
y = (raw['G3'] < 10).astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=31, stratify=y
)

from sklearn.metrics import confusion_matrix

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)
test_prob = model.predict_proba(X_test)[:, 1]
check = pd.read_csv(data / 'J05_概率_模拟.csv', sep=';')
rows = []
for name, truth, proba in [('test', y_test, test_prob), ('check', check['actual'], check['probability'])]:
    for threshold in (0.35, 0.50):
        pred = (proba >= threshold).astype(int)
        matrix = confusion_matrix(truth, pred, labels=[0, 1])
        false_negative = matrix[1, 0]
        rows.append((name, threshold, int(pred.sum()), false_negative, matrix[0, 1]))
result = pd.DataFrame(rows, columns=['source', 'threshold', 'alerts', 'false_negative', 'false_positive'])
result.to_csv(output / 'J05_thresholds.csv', index=False)
print(result.to_string(index=False))
