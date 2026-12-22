import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_validate, KFold
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import (
	root_mean_squared_error,
	mean_absolute_error,
	r2_score,
	silhouette_score,
	davies_bouldin_score
)
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

base = Path(__file__).resolve().parents[1]
input_path = base / '01_data_prepare' / 'abalone_clean.csv'

df_raw = pd.read_csv(input_path, encoding='utf-8')
X = df_raw.drop(columns='rings')
y = df_raw['rings']

X_train, X_test, y_train, y_test = train_test_split(
	X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

linearregression = LinearRegression()
ridge = Ridge(alpha=1.0)

models = {
	'LinearRegression': linearregression,
	'Ridge': ridge
}

results = []

for name, model in models.items():
	model.fit(X_train_scaled, y_train)
	y_pred = model.predict(X_test_scaled)
	results.append({
		'Model': model,
		'Eval': 'eval',
		'Fold': '-',
		'RMSE': root_mean_squared_error(y_test, y_pred),
		'MAE': mean_absolute_error(y_test, y_pred),
		'R2': r2_score(y_test, y_pred),
	})

lasso_pipeline = make_pipeline(
	StandardScaler(),
	Lasso(alpha=1.0, max_iter=10000)
)

cv = KFold(n_splits=5, shuffle=True, random_state=42)
cv_results = cross_validate(
	lasso_pipeline,
	X_train,
	y_train,
	cv=cv,
	scoring={
		'RMSE': 'neg_root_mean_squared_error',
		'MAE': 'neg_mean_absolute_error',
		'R2': 'r2'
	}
)

lasso_scores = []

for i in range(5):
	scores = {
		'RMSE': -cv_results['test_RMSE'][i],
		'MAE': -cv_results['test_MAE'][i],
		'R2': cv_results['test_R2'][i],
	}
	lasso_scores.append(scores)
	results.append({
		'Model': 'Lasso',
		'Eval': 'cv',
		'Fold': i + 1,
		**scores
	})

lasso_mean_df = pd.DataFrame(lasso_scores).mean()
results.append({
	'Model': 'Lasso',
	'Eval': 'cv',
	'Fold': 'mean',
	'RMSE': lasso_mean_df['RMSE'],
	'MAE': lasso_mean_df['MAE'],
	'R2': lasso_mean_df['R2']
})

df = pd.DataFrame(results)
df.to_csv('regression_results.csv', encoding='utf-8', index=False)

cluster_input_path = base.parents[1] / '练习资源' / '数据表' / 'wholesale_cluster.csv'
df_cluster = pd.read_csv(cluster_input_path, encoding='utf-8')

spending_columns = ['Fresh', 'Milk', 'Grocery', 'Frozen', 'Detergents_Paper', 'Delicassen']

for col in df_cluster:
	df_cluster[col] = pd.to_numeric(
		df_cluster[col],
		errors='coerce'
	)
df_cluster.dropna(subset=spending_columns).copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(
	df_cluster[spending_columns]
)

metrics = []
models = {}

for k in range(2, 11):
	model = KMeans(
		n_clusters=k,
		random_state=42,
		n_init=10
	)

	labels = model.fit_transform(X_scaled)
	print(labels.shape)
	models[k] = model

	metrics.append({
		'K': k,
		'Inertia': model.inertia_,
		'Silhouette': silhouette_score(X_scaled, labels),
		'Davies_Bouldin': davies_bouldin_score(X_scaled, labels),
	})

metrics_df = pd.DataFrame(metrics)
metrics_df.to_csv('cluster_results.csv', encoding='utf-8', index=False)
