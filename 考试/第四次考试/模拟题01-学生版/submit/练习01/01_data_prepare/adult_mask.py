from pathlib import Path
import hashlib
import pandas as pd

base = Path(__file__).resolve().parent
parent_base = base.parents[2]
input_path = parent_base / '练习资源' / '数据表' / 'adult_private.csv'

df = pd.read_csv(input_path, encoding='utf-8')

# for i in df['age']:
# 	if i > 100:
# 		print(f'{i} warn')

# 对 age 字段进行掩码处理。
df['age'] = '**'
df.to_csv("adult_masked.csv", encoding='utf-8', index=False)

# 对 fnlwgt 字段进行 SHA-256 哈希处理。
hash_masked = []
for code in df['fnlwgt']:
	data = hashlib.sha256(str(code).encode('utf-8')).hexdigest()
	hash_masked.append(data)
df['fnlwgt'] = hash_masked
df.to_csv("adult_hashed.csv", encoding='utf-8', index=False)

print(df.shape)
print(df['age'].shape)
print(df['fnlwgt'].shape)

all_count = df.shape[0]
count = 0

for i in df['income']:
	if i == '<=50K':
		count += 1

print(f"<=50 = {count}")
print(f">50 = {all_count - count}")
