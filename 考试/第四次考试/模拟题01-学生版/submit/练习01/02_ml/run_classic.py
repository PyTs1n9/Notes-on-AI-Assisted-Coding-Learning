import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.cluster import KMeans
from sklearn.metrics import (
	root_mean_squared_error,
	mean_absolute_error,
	r2_score,
	silhouette_score,
	davies_bouldin_score
)

base = Path(__file__).resolve().parent
parent_base = base.parent / '01_data_prepare'
input_path = parent_base / 'abalone_clean.csv'
cluster_input_path = parent_base.parents[2] / '练习资源' / '数据表' / 'wholesale_cluster.csv'

# 回归预测
df = pd.read_csv(input_path, encoding='utf-8')
X = df.drop('rings', axis=1)
y = df['rings']

# 采用80/20训练集、验证集划分，random_state=42
X_train, X_test, y_train, y_test = train_test_split(
	X, y, test_size=0.2, random_state=42
)

# 特征标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 训练线性回归和岭回归，岭回归 alpha=1.0
lr = LinearRegression()
ri = Ridge(alpha=1.0)

models = {
	'LinearRegression': lr,
	'Ridge': ri
}

results = []

for name, model in models.items():
	model.fit(X_train_scaled, y_train)
	y_pred = model.predict(X_test_scaled)

	# 在验证集上计算 RMSE、MAE 和 R²，比较两种模型
	results.append({
		'Model': name,
		'Eval': 'Val',
		'K-Fold': '-',
		'RMSE': root_mean_squared_error(y_test, y_pred),
		'MAE': mean_absolute_error(y_test, y_pred),
		'R2': r2_score(y_test, y_pred),
	})

# 使用Lasso完成5折交叉验证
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
		'R2': 'r2',
	}
)

# 记录各折结果
lasso_scores = []

for i in range(5):
	scores = {
		'RMSE': -cv_results['test_RMSE'][i],
		'MAE': -cv_results['test_MAE'][i],
		'R2': cv_results['test_R2'][i],
	}
	lasso_scores.append(scores)
	results.append({
		'Model': "Lasso",
		'Eval': 'cv',
		'K-Fold': i + 1,
		**scores
	})

# 记录均值
lasso_mean_scores = pd.DataFrame(lasso_scores).mean()
results.append({
	'Model': "Lasso",
	'Eval': 'cv',
	'K-Fold': 'mean',
	'RMSE': lasso_mean_scores['RMSE'],
	'MAE': lasso_mean_scores['MAE'],
	'R2': lasso_mean_scores['R2']
})

new_df = pd.DataFrame(results)
new_df.to_csv('regression_results.csv', encoding='utf-8', index=False)

# 聚类分析
cluster_df = pd.read_csv(cluster_input_path, encoding='utf-8')

# 聚类特征,不将 Channel 和 Region 作为连续支出特征
spending_cols = [
	'Fresh',
	'Milk',
	'Grocery',
	'Frozen',
	'Detergents_Paper',
	'Delicassen'
]

# 对六个商品支出字段进行标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(cluster_df[spending_cols])

# 检查候选聚类数 K=2 至 K=10
K_list = [2, 3, 4, 5, 6, 7, 8, 9, 10]

# 计算并保存肘部法、轮廓系数和 Davies–Bouldin 指数结果 + 保存聚类标签
results = []

for k in K_list:
	model = KMeans(n_clusters=k, n_init=10, random_state=42)
	labels = model.fit_predict(X_scaled)

	results.append({
		'K': k,
		'inertia': model.inertia_,
		'silhouette_score': silhouette_score(X_scaled, labels),
		'davies_bouldin_score': davies_bouldin_score(X_scaled, labels),
	})
cluster_new_df = pd.DataFrame(results)
cluster_new_df.to_csv('cluster_results.csv', encoding='utf-8', index=False)
