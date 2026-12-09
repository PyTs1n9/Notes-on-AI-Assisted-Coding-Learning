import pandas as pd
import os
import json

base = os.path.dirname(os.path.abspath(__file__))
parent_base = os.path.dirname(os.path.dirname(base))
input_path = os.path.join(parent_base, 'exam', 'tables', 'dispatch_raw.csv')
output_path = os.path.join(base, 'dispatch_clean.csv')
report_path = os.path.join(base, 'prep_clean_report.json')

df_raw = pd.read_csv(input_path, dtype={'slot_id': 'string'})
# 先删除完全重复行，保留原缺失、编号、其他列及单位
df = df_raw.drop_duplicates().copy()

# 去重后统计超界，原有缺失不计入超界次数
arrivals_bad = (df['arrivals'] < 0) | (df['arrivals'] > 600)
temp_bad = (df['temp_c'] < -25) | (df['temp_c'] > 45)

# 置空前，用业务编号和原值保存超界明细
out_of_range_values = {
    'arrivals': df.loc[arrivals_bad, ['slot_id', 'arrivals']]
        .rename(columns={'arrivals': 'value'}).to_dict(orient='records'),
    'temp_c': df.loc[temp_bad, ['slot_id', 'temp_c']]
        .rename(columns={'temp_c': 'value'}).to_dict(orient='records'),
}

# 超界位置置空，两端均允许取到，原缺失继续保留
df['arrivals'] = df['arrivals'].where(df['arrivals'].between(0, 600))
df['temp_c'] = df['temp_c'].where(df['temp_c'].between(-25, 45))

report = {
    'raw_rows': len(df_raw),
    'removed_duplicates': len(df_raw) - len(df),
    'out_of_range': {
        'arrivals': int(arrivals_bad.sum()),
        'temp_c': int(temp_bad.sum()),
    },
    'out_of_range_values': out_of_range_values,
    'missing_after': df.isna().sum().to_dict(),
}

# 不导出 DataFrame 索引，缺失值在 CSV 中写为空白
df.to_csv(output_path, index=False, na_rep='', encoding='utf-8')
with open(report_path, 'w', encoding='utf-8') as f:
    json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)

print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
