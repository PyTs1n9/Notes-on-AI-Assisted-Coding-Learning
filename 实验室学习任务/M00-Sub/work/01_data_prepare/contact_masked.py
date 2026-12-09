import pandas as pd
from pathlib import Path
import hashlib

input_path = Path(__file__).parent / '../../exam/tables/counter_contacts.csv'
output_path = Path(__file__).parent / 'contacts_masked.csv'
# 按文本读取，保留前导零和原有空白值
df = pd.read_csv(input_path, dtype=str, keep_default_na=False)

for i in range(len(df)):
    # 保留末四位，前面的每一位替换为星号
    phone = df.loc[i, 'phone']
    df.loc[i, 'phone'] = '*' * (len(phone) - 4) + phone[-4:]

    # 人员代号转换为 SHA-256 十六进制摘要
    operator_code = df.loc[i, 'operator_code']
    df.loc[i, 'operator_code'] = hashlib.sha256(
        operator_code.encode('utf-8')
    ).hexdigest()

# 保留原行顺序、列名和其余字段，不导出索引
df.to_csv(output_path, index=False, encoding='utf-8')
print(f'已保存 {len(df)} 行：{output_path}')
