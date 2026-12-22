import hashlib
from pathlib import Path
import pandas as pd

base = Path(__file__).resolve().parent
parent_base = base.parent.parent.parent
input_path = parent_base / '练习资源' / '数据表' / 'adult_private.csv'
output_mask_path = parent_base / 'submit' / '练习01' / '01_data_prepare' / 'adult_masked.csv'
output_hash_path = parent_base / 'submit' / '练习01' / '01_data_prepare' / 'adult_hashed.csv'

df_raw = pd.read_csv(input_path)
df_mask = df_raw.copy()
df_mask['age'] = '**'
df_mask.to_csv(output_mask_path, encoding='utf-8')
df_hash = df_mask.copy()
hash_code = []
for code in df_hash['fnlwgt']:
	data = hashlib.sha256(str(code).encode('utf-8')).hexdigest()
	hash_code.append(data)
df_hash['fnlwgt'] = hash_code

df_hash.to_csv(output_hash_path, encoding='utf-8')
