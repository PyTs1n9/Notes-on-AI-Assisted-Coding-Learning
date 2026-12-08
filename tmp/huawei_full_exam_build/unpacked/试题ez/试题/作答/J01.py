# J01 四段成绩与校内分母
import pandas as pd

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
raw = pd.read_csv('D:/Code/HuaWeiBei/dataset/student-mat.csv', sep=';')
grades = pd.to_numeric(raw['G3'], errors='coerce')
valid = grades.between(0, 20) & grades.mod(1).eq(0)
groups = raw.assign(G3=grades).loc[valid].groupby('school')
rows = []
for school, block in groups:
    for low, high in [(0, 5), (6, 10), (11, 15), (16, 20)]:
        count = int(block['G3'].between(low, high).sum())
        pct = (count * 10000 // len(block)) / 100
        rows.append((school, f'{low}--{high}', count, pct))
    total = sum(row[2] for row in rows if row[0] == school)
    print(school, 'four_bins_match=', total == len(block))
result = pd.DataFrame(rows, columns=['school', 'band', 'count', 'pct'])
result.to_csv(output / 'J01_bins.csv', index=False, float_format='%.2f')
print(result.to_string(index=False))
