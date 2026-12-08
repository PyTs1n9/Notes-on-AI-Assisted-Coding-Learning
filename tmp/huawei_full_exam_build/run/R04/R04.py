# R04 保存整条管道并跨进程复用
import json
import subprocess
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
model_file = output / 'R04_model.joblib'
inputs_file = output / 'R04_inputs.csv'
probability_file = output / 'R04_child_probability.csv'

if '--reload' in sys.argv:
    recovered = joblib.load(model_file)
    incoming = pd.read_csv(inputs_file)
    prob = recovered.predict_proba(incoming)[:, 1]
    pd.DataFrame({'probability': prob}).to_csv(probability_file, index=False)
else:
    raw = pd.read_csv('D:/Code/HuaWeiBei/dataset/student-mat.csv', sep=';')
    X = raw[['studytime', 'failures', 'traveltime', 'age']]
    y = raw['G3'].lt(10).astype(int)
    X_train, X_test, y_train, _ = train_test_split(X, y, test_size=0.20, stratify=y, random_state=59)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)
    X_test.iloc[:5].to_csv(inputs_file, index=False)
    before = model.predict_proba(X_test.iloc[:5])[:, 1]
    joblib.dump(model, model_file)
    subprocess.run([sys.executable, '-E', str(Path(__file__).resolve()), '--reload'], check=True)
    after = pd.read_csv(probability_file)['probability'].to_numpy()
    result = {'rows': len(after), 'max_error': float(np.max(np.abs(after - before))),
              'same': bool(np.allclose(before, after, atol=1e-10, rtol=0))}
    (output / 'R04_reload.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(result)
