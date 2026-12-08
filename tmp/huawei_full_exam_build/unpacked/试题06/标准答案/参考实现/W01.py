# W01 核验分数段边界与空段
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
raw = pd.read_csv('D:/Code/HuaWeiBei/dataset/student-mat.csv', sep=';')
check = pd.read_csv(data / 'W01_分段_模拟.csv', sep=';')
rows = []
for name, frame in [('raw', raw), ('check', check)]:
    score = pd.to_numeric(frame['G3'], errors='coerce')
    valid = score.loc[score.between(0, 20) & score.mod(1).eq(0)]
    intervals = [(0, 5), (6, 10), (11, 15), (16, 20)]
    counts = []
    for low, high in intervals:
        count = int(valid.between(low, high).sum())
        counts.append(count)
        rows.append((name, f'{low}--{high}', count))
    print(name, 'valid=', len(valid), 'sum=', sum(counts))
result = pd.DataFrame(rows, columns=['source', 'band', 'count'])
result.to_csv(output / 'W01_counts.csv', index=False)
raw_bins = result.loc[result['source'].eq('raw')]
fig, ax = plt.subplots()
ax.bar(raw_bins['band'], raw_bins['count'])
ax.set(title='Final Grade Distribution', xlabel='Score Range', ylabel='Student Count', ylim=(0, None))
fig.tight_layout()
fig.savefig(output / 'grade_distribution.png', dpi=150)
plt.close(fig)
print(result.to_string(index=False))
