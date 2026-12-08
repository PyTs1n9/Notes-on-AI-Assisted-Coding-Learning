# W05 验证集冻结阈值并生成风险画像
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score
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
X_dev, X_test, y_dev, _ = train_test_split(X, y, stratify=y, test_size=0.20, random_state=88)
X_train, X_valid, y_train, y_valid = train_test_split(X_dev, y_dev, stratify=y_dev, test_size=0.25, random_state=89)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)
p = model.predict_proba(X_valid)[:, 1]
rows = []
for threshold in (0.30, 0.40, 0.50):
    flag = p >= threshold
    rows.append((threshold, fbeta_score(y_valid, flag, beta=2, zero_division=0)))
trials = pd.DataFrame(rows, columns=['threshold', 'valid_f2'])
frozen = float(trials.sort_values(['valid_f2', 'threshold'], ascending=False).iloc[0]['threshold'])
p_test = model.predict_proba(X_test)[:, 1]
profiles = X_test[['studytime', 'failures']].copy()
profiles.insert(0, 'sample_id', [f'U{i:03}' for i in X_test.index])
profiles = profiles.assign(probability=p_test, threshold=frozen)
top = profiles.loc[p_test >= frozen].sort_values(['probability', 'sample_id'], ascending=[False, True]).head(3)
trials.to_csv(output / 'W05_policy.csv', index=False)
top.to_csv(output / 'W05_profiles.csv', index=False)
print('threshold=', frozen, '\n' + top.to_string(index=False))
