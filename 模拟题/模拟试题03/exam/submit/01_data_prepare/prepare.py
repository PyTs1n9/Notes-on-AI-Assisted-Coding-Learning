import numpy as np
import pandas as pd
from pathlib import Path
import hashlib

base = Path(__file__).resolve().parent
parent_base = base.parents[1]
input_path = parent_base / '01_data_prepare' / 'wdbc.data'

# 设置列名
columns = ['id', 'diagnosis']
for i in range(1, 31):
	if i < 10:
		columns.append(f"feature_0{i}")
	else:
		columns.append(f"feature_{i}")

# 读取csv 并设置列名 id列读str
df = pd.read_csv(input_path, encoding='utf-8', names=columns, dtype={"id": str})

# 统计清洗前的行数 重复数 并去重
before = len(df)
duplicates_count = df.duplicated().sum()
df = df.drop_duplicates().copy()

# 类别字段清洗
# df = df[df["diagnosis"].isin(["M", "B"])].copy()
for index, diagnosis in df['diagnosis'].items():
	if (diagnosis != 'M') and (diagnosis != 'B'):
		df.loc[index, 'diagnosis'] = np.nan
df.dropna(subset=['diagnosis'], inplace=True)

# 数值特征处理 非数值特征转缺失值
feature_cols = df.columns.drop(['id', 'diagnosis'])
df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors='coerce')

# 哈希脱敏
id_record = []
for code in df['id']:
	data = hashlib.sha256(str(code).encode('utf-8')).hexdigest()
	id_record.append(data)
df['id'] = id_record
df.rename(columns={'id': 'id_hash'}, inplace=True)

df.to_csv("wdbc_clean.csv", encoding='utf-8', index=False)

# IQR异常统计
iqr_count = {}
for col in feature_cols:
	q1 = df[col].quantile(0.25)
	q3 = df[col].quantile(0.75)
	iqr = q3 - q1
	upper = q3 + iqr * 1.5
	lower = q1 - iqr * 1.5

	iqr_count[col] = int(((df[col] < lower) | (df[col] > upper)).sum())
