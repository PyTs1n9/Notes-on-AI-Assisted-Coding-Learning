import os
import pandas as pd

base = os.path.dirname(os.path.abspath(__file__))
input_path = os.path.join(base, 'data', 'student_scores.csv')
output_csv_path = os.path.join(base, 'output', 'data_head.csv')
output_txt_path = os.path.join(base, 'output', 'data_overview.txt')

df = pd.read_csv(input_path, encoding='utf-8')
missing = df.isnull().sum()
head = df.head(5)
print('行数：', df.shape[0])
print('列数：', df.shape[1])
print('前五行：', head)
print('字段类型：', df.dtypes)
print('缺失值：', missing)

head.to_csv(output_csv_path, encoding='utf-8')

with open(output_txt_path, 'w', encoding='utf-8') as f:
	f.write(f'行数：{df.shape[0]}')
	f.write(f'列数：{df.shape[1]}')
	f.write(f'缺失值：{missing}')
	f.write(f'字段类型：{df.dtypes}')
	f.write(f'字段类型：{head}')
