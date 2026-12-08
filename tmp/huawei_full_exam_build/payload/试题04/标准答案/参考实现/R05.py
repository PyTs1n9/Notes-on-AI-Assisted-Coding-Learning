# R05 按校审计高风险漏报
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

raw = pd.read_csv('D:/Code/HuaWeiBei/dataset/student-mat.csv', sep=';')
X = raw[['studytime', 'failures', 'traveltime', 'age']]
y = (raw['G3'] < 10).astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=62, stratify=y
)

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight='balanced'))
model.fit(X_train, y_train)
scored = pd.DataFrame({'school': raw.loc[X_test.index, 'school'], 'actual': y_test, 'pred': model.predict(X_test)})
check = pd.read_csv(data / 'R05_漏报_模拟.csv', sep=';')
for filename, frame in [('R05_test_by_school.csv', scored), ('R05_school_check.csv', check)]:
    rows = []
    for school, block in frame.groupby('school'):
        positive = block['actual'].eq(1).sum()
        missed = (block['actual'].eq(1) & block['pred'].eq(0)).sum()
        miss_rate = missed / positive if positive else None
        rows.append((school, int(positive), int(missed), miss_rate))
    result = pd.DataFrame(rows, columns=['school', 'actual_high', 'false_negative', 'miss_rate'])
    result.to_csv(output / filename, index=False)
    print(filename, result.to_dict(orient='records'))
