# S03 分列预处理与未知类别
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
raw = pd.read_csv('D:/Code/HuaWeiBei/dataset/student-mat.csv', sep=';')
features = ['studytime', 'traveltime', 'school']
X_train, _ = train_test_split(raw[features], test_size=0.25, random_state=32,
                              stratify=raw['G3'].lt(10))
encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
prep = ColumnTransformer([('num', StandardScaler(), ['studytime', 'traveltime']),
                          ('cat', encoder, ['school'])])
prep.fit(X_train)
check = pd.read_csv(data / 'S03_新校_模拟.csv', sep=';')
matrix = prep.transform(check[features])
result = pd.DataFrame(matrix, columns=prep.get_feature_names_out())
result.insert(0, 'case_id', check['case_id'])
result.to_csv(output / 'S03_unseen.csv', index=False)
print(result.to_string(index=False))
