import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, root_mean_squared_error, r2_score

base = os.path.dirname(os.path.abspath(__file__))
parent_base = os.path.dirname(base)
input_path = os.path.join(parent_base, '01_data_prepare', 'prep_clean.csv')

df = pd.read_csv(input_path, encoding='utf-8')
features = ['bookings', 'rain', 'temp_c', 'event']
X = df[features]
y = df['portions']

X_train, X_test, y_train, y_test = train_test_split(
	X, y, test_size=0.2, random_state=42
)
id_test = df.loc[X_test.index, "service_id"]

pre = ColumnTransformer([
	('num', Pipeline([
		('imputer', SimpleImputer(strategy='median')),
		('scaler', StandardScaler()),
	]), features)
])

models = {
	"linear": LinearRegression(),
	"ridge": Ridge(alpha=1.0)
}

results = {}
preds = {
	"service_id": id_test.values,
	"actual_portions": y_test.values
}
for name, model in models.items():
	pipe = Pipeline([('pre', pre), ('model', model)])
	pipe.fit(X_train, y_train)
	y_pred = pipe.predict(X_test)
	results[name] = {
		'MAE': mean_absolute_error(y_test, y_pred),
		'RMSE': root_mean_squared_error(y_test, y_pred),
		'R2': r2_score(y_test, y_pred)
	}
	preds[f"{name}_pred"] = y_pred

metrics = pd.DataFrame(results).T
metrics.index.name = 'model'
print(metrics.round(4))

metrics.to_csv("model_metrics.csv", encoding="utf-8-sig")
pd.DataFrame(preds).to_csv("predictions_by_service.csv", index=False, encoding="utf-8-sig")
print("\n已保存: model_metrics.csv, predictions_by_service.csv")
