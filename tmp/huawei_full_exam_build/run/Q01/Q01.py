# Q01 分校对照无效成绩比例
import pandas as pd

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
raw = pd.read_csv('D:/Code/HuaWeiBei/dataset/student-mat.csv', sep=';')
check = pd.read_csv(data / 'Q01_成绩_模拟.csv', sep=';')
rows = []
for name, frame in [('raw', raw), ('check', check)]:
    for school, block in frame.groupby('school'):
        grade = pd.to_numeric(block['G3'], errors='coerce')
        valid = grade.between(0, 20) & grade.mod(1).eq(0)
        count = int(valid.sum())
        invalid = len(block) - count
        rows.append((name, school, len(block), count, invalid, invalid * 100 / len(block)))
result = pd.DataFrame(rows, columns=['source', 'school', 'rows', 'valid', 'invalid', 'invalid_pct'])
result.to_csv(output / 'Q01_grade_audit.csv', index=False)
print(result.to_string(index=False))
