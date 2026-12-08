# R03 训练集内搜索参数与类别权重
import json
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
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
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=73)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
grid = {'logisticregression__C': [0.2, 1.5, 8], 'logisticregression__class_weight': [None, 'balanced']}
folds = StratifiedKFold(n_splits=4, shuffle=True, random_state=74)
search = GridSearchCV(model, grid, scoring='average_precision', cv=folds, error_score='raise')
search.fit(X_train, y_train)
cv = search.cv_results_
rows = [(p['logisticregression__C'], p['logisticregression__class_weight'] or 'none', s, r)
        for p, s, r in zip(cv['params'], cv['mean_test_score'], cv['rank_test_score'])]
result = pd.DataFrame(rows, columns=['C', 'weight', 'mean_cv_ap', 'rank'])
best = search.best_estimator_.named_steps['logisticregression']
prob = search.predict_proba(X_test)[:, 1]
report = {'C': best.C, 'weight': best.class_weight or 'none', 'n_test': len(y_test), 'test_ap': average_precision_score(y_test, prob)}
result.to_csv(output / 'R03_cv.csv', index=False)
(output / 'R03_test.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(result.to_string(index=False), '\n' + str(report))
