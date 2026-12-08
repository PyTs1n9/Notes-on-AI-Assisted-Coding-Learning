# S05 LightGBM 按分裂增益排前三
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
raw = pd.read_csv('D:/Code/HuaWeiBei/dataset/student-mat.csv', sep=';')
X = raw[['studytime', 'failures', 'traveltime', 'age']]
y = (raw['G3'] < 10).astype(int)
X_train, _, y_train, _ = train_test_split(X, y, test_size=0.20, stratify=y, random_state=37)
model = LGBMClassifier(n_estimators=40, num_leaves=7, n_jobs=1, verbosity=-1, importance_type='gain')
model.fit(X_train, y_train)
scores = pd.DataFrame({'feature': X_train.columns, 'gain': model.feature_importances_})
top = scores.sort_values(['gain', 'feature'], ascending=[False, True]).head(3)
top.to_csv(output / 'S05_gain_top3.csv', index=False)
print(top.to_string(index=False))
