from pathlib import Path
import pandas as pd
import numpy as np

base = Path(__file__).resolve().parent
parent_base = base.parents[2]
input_path = parent_base / '练习资源' / '数据表' / 'abalone_dirty.csv'

df_raw = pd.read_csv(input_path, encoding='utf-8')
# print(df_raw.shape)
# print(df_raw.isnull().sum().sum())
# print(df_raw.duplicated().sum())

# 处理目标值缺失记录和特征缺失值 + 处理重复记录
df = df_raw.copy()
df = df.dropna(subset="rings").drop_duplicates()
df[['length', 'diameter']] = df[['length', 'diameter']].fillna(df[['length', 'diameter']].median())

# 对 height 和重量相关字段中的异常值进行识别和处理
cols = ['height', 'whole_weight', 'shucked_weight', 'viscera_weight', 'shell_weight']
for col in cols:
	Q1 = df[col].quantile(0.25)
	Q3 = df[col].quantile(0.75)
	IQR = Q3 - Q1
	upper = Q3 + 1.5 * IQR
	lower = Q1 - 1.5 * IQR
	outlier = (df[col] <= 0) | (df[col] < lower) | (df[col] > upper)
	df.loc[outlier, col] = np.nan
	df[col] = df[col].fillna(df[col].median())

# 将类别字段转换成可用于回归的数值字段
X = pd.get_dummies(df, columns=['sex'], dtype=int)
# print(X.describe())
X.to_csv("abalone_clean.csv", encoding='utf-8', index=False)
# print(X.shape)
# print(X.isnull().sum().sum())
# print(X.duplicated().sum())
