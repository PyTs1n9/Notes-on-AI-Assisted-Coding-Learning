import numpy as np
import pandas as pd
from pathlib import Path

base = Path(__file__).resolve().parent
parent_base = base.parent.parent.parent
input_path = parent_base / '练习资源' / '数据表' / 'abalone_dirty.csv'
output_path = parent_base / 'submit' / '练习01' / '01_data_prepare' / 'abalone_clean.csv'

df_raw = pd.read_csv(input_path)
df = df_raw.copy()
df = df.dropna(subset=['rings']).drop_duplicates()

for col in ['height', 'whole_weight', 'shucked_weight', 'viscera_weight', 'shell_weight']:
	q1 = df[col].quantile(0.25)
	q3 = df[col].quantile(0.75)
	iqr = q3 - q1
	lower = q1 - iqr * 1.5
	upper = q3 + iqr * 1.5

	outlier = (df[col] <= 0) | (df[col] < lower) | (df[col] > upper)
	df.loc[outlier, col] = np.nan
	df[col] = df[col].fillna(df[col].median())

X = pd.get_dummies(df, columns=['sex'], dtype=int)
X = X.fillna(X.median())
X.to_csv(output_path, encoding='utf-8', index=False)
