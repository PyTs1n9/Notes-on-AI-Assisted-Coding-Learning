# Q05 高风险名单遇到并列
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

raw = pd.read_csv('D:/Code/HuaWeiBei/dataset/student-mat.csv', sep=';')
X = raw[['studytime', 'failures', 'traveltime', 'age']]
y = (raw['G3'] < 10).astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=47, stratify=y
)

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)
probability = model.predict_proba(X_test)[:, 1]
scored = pd.DataFrame({'sample_id': [f'U{i:03}' for i in X_test.index], 'probability': probability})
check = pd.read_csv(data / 'Q05_排序_模拟.csv', sep=';')
for filename, frame in [('Q05_top3.csv', scored), ('Q05_rank_check.csv', check)]:
    candidates = frame.loc[frame['probability'].ge(0.40)]
    result = candidates.sort_values(['probability', 'sample_id'], ascending=[False, True]).head(3)
    result.to_csv(output / filename, index=False)
    print(filename, result.to_dict(orient='records'))
