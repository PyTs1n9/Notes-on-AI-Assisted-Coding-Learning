# V05 导出最接近阈值的漏报错例
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

raw = pd.read_csv('D:/Code/HuaWeiBei/dataset/student-mat.csv', sep=';')
X = raw[['studytime', 'failures', 'traveltime', 'age']]
y = (raw['G3'] < 10).astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=65, stratify=y
)

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)
probability = model.predict_proba(X_test)[:, 1]
scored = pd.DataFrame({'sample_id': [f'U{i:03}' for i in X_test.index],
                       'actual': y_test.to_numpy(), 'probability': probability})
check = pd.read_csv(data / 'V05_错例_模拟.csv', sep=';')
for name, frame in [('test', scored), ('check', check)]:
    missed = frame['actual'].eq(1) & frame['probability'].lt(0.50)
    errors = frame.loc[missed].copy()
    errors['gap'] = 0.50 - errors['probability']
    top = errors.sort_values(['gap', 'sample_id']).head(2)
    top.to_csv(output / f'V05_{name}_errors.csv', index=False)
    print(name, top.to_string(index=False))
