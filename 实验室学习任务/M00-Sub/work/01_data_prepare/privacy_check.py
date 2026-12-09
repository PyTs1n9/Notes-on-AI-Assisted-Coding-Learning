import pandas as pd
from pathlib import Path

base = Path(__file__).parent
before_path = base / '../../exam/tables/counter_contacts.csv'
after_path = base / 'contacts_masked.csv'
output_path = base / 'privacy_check.csv'

# 只读取核对需要的区域和包裹数量
df_before = pd.read_csv(before_path, usecols=['zone', 'packages'], dtype={'zone': 'string'})
df_after = pd.read_csv(after_path, usecols=['zone', 'packages'], dtype={'zone': 'string'})

# 脱敏前：size 统计记录条数，sum 统计包裹总数
group_before = df_before.groupby('zone', sort=False, dropna=False)
before_stats = pd.DataFrame({
    'rows_before': group_before.size(),
    'units_before': group_before['packages'].sum(),
}).reset_index()

# 脱敏后：按相同方式统计
group_after = df_after.groupby('zone', sort=False, dropna=False)
after_stats = pd.DataFrame({
    'rows_after': group_after.size(),
    'units_after': group_after['packages'].sum(),
}).reset_index()

# 按区域对齐，两侧出现的区域均保留
result = pd.merge(before_stats, after_stats, on='zone', how='outer')
columns = ['zone', 'rows_before', 'rows_after', 'units_before', 'units_after']
result = result[columns]
result[columns[1:]] = result[columns[1:]].fillna(0)

# 按要求的列顺序保存，不导出索引
result.to_csv(output_path, index=False, encoding='utf-8')
print(result.to_string(index=False))
