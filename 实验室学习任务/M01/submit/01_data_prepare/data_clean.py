from pathlib import Path
import json

import pandas as pd

output_dir = Path(__file__).resolve().parent
csv_path = output_dir.parent.parent / "exam" / "tables" / "prep_raw.csv"

# 按字符串读取，保留场次编号以及数值的原始写法。
df = pd.read_csv(csv_path, dtype="string")
rows_before = len(df)

# 按所有字段去重，保留第一次出现的记录及原有顺序。
df = df.drop_duplicates().copy()
rows_removed = rows_before - len(df)
missing_before = df.isna().sum().astype(int).to_dict()

limits = {"bookings": (0, 500), "temp_c": (-20, 50)}
out_of_range_counts = {}
out_of_range_details = {}

for column, (lower, upper) in limits.items():
	values = pd.to_numeric(df[column], errors="raise")
	invalid = ((values < lower) | (values > upper)).fillna(False)
	out_of_range_counts[column] = int(invalid.sum())
	out_of_range_details[column] = (
		df.loc[invalid, ["service_id", column]]
		.rename(columns={column: "原值"})
		.to_dict(orient="records")
	)
	df.loc[invalid, column] = pd.NA

report = {
	"清洗前行数": rows_before,
	"删除重复行数": rows_removed,
	"清洗后行数": len(df),
	"统计口径": "先按整行去重，再将超界值置空；字段统计基于去重后的记录。",
	"有效范围（包含端点）": {"bookings（人）": [0, 500], "temp_c（℃）": [-20, 50]},
	"超界值数量": out_of_range_counts,
	"超界值明细": out_of_range_details,
	"去重后原有缺失值数量": missing_before,
	"清洗后缺失值数量": df.isna().sum().astype(int).to_dict(),
}

df.to_csv(output_dir / "prep_clean.csv", index=False, encoding="utf-8-sig")
text = json.dumps(report, ensure_ascii=False, indent=2)
(output_dir / "prep_clean_report.json").write_text(text + "\n", encoding="utf-8")
print(text)
