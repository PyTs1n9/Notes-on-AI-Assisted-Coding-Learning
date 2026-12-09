# 处理 shift_contacts.csv。
# 联系号码只保留末四位，其余用星号遮盖。
# 人员代号做 SHA-256 哈希，同一代号对应同一哈希值。
# 保留其他字段，分区域统计脱敏前后的记录数和盘数。
import hashlib
from pathlib import Path

import pandas as pd

base = Path(__file__).resolve().parent
input_path = base.parent.parent / 'exam' / 'tables' / 'shift_contacts.csv'
output_masked_path = base / 'contacts_masked.csv'
output_check_path = base / 'privacy_check.csv'

df = pd.read_csv(input_path, dtype='string')

masked_df = df.copy()
phones = []
for phone in df['phone']:
	masked_phone = "*" * (len(phone) - 4) + phone[-4:]
	phones.append(masked_phone)
masked_df['phone'] = phones

operator_codes = []
for o_code in masked_df['operator_code']:
	data = hashlib.sha256(o_code.encode('utf-8')).hexdigest()
	operator_codes.append(data)
masked_df['operator_code'] = operator_codes

df['trays'] = df['trays'].astype(int)
masked_df['trays'] = masked_df['trays'].astype(int)

before = df.groupby('zone', dropna=False).agg(
	rows_before=('trays', 'size'),
	trays_before=('trays', 'sum'),
)
after = masked_df.groupby('zone', dropna=False).agg(
	rows_after=('trays', 'size'),
	trays_after=('trays', 'sum'),
)
report = before.join(after).reset_index()
report = report[['zone', 'rows_before', 'rows_after', 'trays_before', 'trays_after']]

masked_df.to_csv(output_masked_path, index=False, encoding='utf-8')
report.to_csv(output_check_path, index=False, encoding='utf-8')
