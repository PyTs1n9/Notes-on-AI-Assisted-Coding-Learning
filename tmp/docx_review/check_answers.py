import re
from docx import Document

path = r"D:\Code\Python\人工智能基础\output\人工智能应用技术理论题题目与答案对照.docx"
d = Document(path)

mc = "".join([
    "A","D","A","D","B","D","A","C","A","C",
    "D","B","D","A","C","C","B","D","B","A",
    "C","C","B","B","A","A","B","B","A","C",
    "D","C","D","A","B","B","D","C","C","D",
    "A","D","C","A","A","B","C","D","B","B",
])
tf = "".join([
    "对","错","对","错","错","对","错","对","错","对",
    "错","错","对","对","错","对","对","错","对","错",
    "错","对","对","错","对","错","对","错","错","对",
    "对","错","对","错","对","错","对","错","错","对",
    "对","错","对","错","错","对","错","对","错","对",
])
mc2 = "".join([
    "B","D","D","B","A","A","B","C","A","C",
    "B","C","B","C","C","A","C","C","D","B",
    "D","B","C","B","A","D","A","B","B","C",
    "A","D","D","A","A","D","D","B","A","D",
    "C","B","C","C","D","A","D","A","B","A",
])
expected = {}
for i, a in enumerate(mc, 1): expected[i] = a
for i, a in enumerate(tf, 51): expected[i] = a
for i, a in enumerate(mc2, 101): expected[i] = a

rows = []
for ti, table in enumerate(d.tables):
    for ri, row in enumerate(table.rows):
        q = row.cells[0].text.strip()
        a = row.cells[1].text.strip() if len(row.cells) > 1 else ""
        m = re.match(r"^(\d{3})\.", q)
        if m:
            rows.append((int(m.group(1)), q, a, ti, ri))

found = {n: a.splitlines()[0].strip() if a.splitlines() else "" for n, q, a, ti, ri in rows}
missing = [n for n in range(1, 151) if n not in found]
dups = sorted({n for n, *_ in rows if sum(1 for x in rows if x[0] == n) > 1})
mismatch = [(n, found.get(n), expected[n]) for n in range(1, 151) if found.get(n) != expected[n]]

internal = []
for n, q, a, ti, ri in rows:
    first = a.splitlines()[0].strip() if a.splitlines() else ""
    detail = "\n".join(a.splitlines()[1:]).strip()
    if first in list("ABCD"):
        opts = dict(re.findall(r"^([A-D])\.\s*(.+)$", q, flags=re.M))
        if first in opts and detail and opts[first].strip() != detail:
            internal.append((n, first, detail, opts[first]))
    elif first in ("对", "错"):
        if detail and detail != first:
            internal.append((n, first, detail, first))

print("tables", len(d.tables), "rows", len(rows))
print("missing", missing)
print("duplicates", dups)
print("answer_mismatches", mismatch)
print("internal_mismatches", internal)
print("first_last", min(found) if found else None, max(found) if found else None)
