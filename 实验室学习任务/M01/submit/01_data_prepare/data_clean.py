# 清理 prep_raw.csv。
# 删除完全重复的记录。
# 预约人数超出 0～500 人、气温超出 −20～50 ℃的值置空，原有缺失保留。
# 保留场次编号、备餐量及各字段原单位。
# 记录清洗前的行数、删去的行数，以及各字段的超界值和清洗后的缺失值数量。
import pandas as pd
from pathlib import Path

base = Path(__file__).resolve().parent
input_path = base.parent.parent / 'exam' / 'tables' / 'prep_raw.csv'
output_csv_path = base / 'prep_clean.csv'

df_raw = pd.read_csv(input_path)
df = df_raw.copy()
dup_count = df.duplicated().sum()
df = df.drop_duplicates()

outline_bookings = (df['bookings'] < 0) | (df['bookings'] > 500)
outline_bookings_count = outline_bookings.sum()
outline_bookings_value = df.loc[outline_bookings, "bookings"].tolist()
outline_temp = (df['temp_c'] < -20) | (df['temp_c'] > 50)
outline_temp_count = outline_temp.sum()
outline_temp_value = df.loc[outline_temp, "temp_c"].tolist()

df['bookings'] = df['bookings'].where(df['bookings'].between(0, 500))
df['temp_c'] = df['temp_c'].where(df['temp_c'].between(-20, 50))

report = {
	"清洗前行数": df_raw.shape[0],
	"清洗后行数": df.shape[0],
	"删去的行数": int(dup_count),
	"各字段超界数量": {'bookings': int(outline_bookings_count), 'temp_c': int(outline_temp_count)},
	"各字段的超界值": {'bookings': outline_bookings_value, 'temp_c': outline_temp_value},
	"清洗后的缺失值数量": int(df.isnull().sum().sum()),
}

df.to_csv(output_csv_path, encoding='utf-8', index=False)
