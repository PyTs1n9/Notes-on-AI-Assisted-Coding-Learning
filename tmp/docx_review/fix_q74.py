from pathlib import Path
from docx import Document

path = Path(r"D:\Code\Python\人工智能基础\output\人工智能应用技术理论题题目与答案对照.docx")
tmp = path.with_suffix(".tmp.docx")
doc = Document(path)
changed = []
for table in doc.tables:
    for row in table.rows:
        if len(row.cells) < 2:
            continue
        question = row.cells[0].text.strip()
        if question.startswith("074."):
            answer_cell = row.cells[1]
            old = answer_cell.text
            paragraph = answer_cell.paragraphs[0]
            if paragraph.runs:
                paragraph.runs[0].text = "错"
                for run in paragraph.runs[1:]:
                    run.text = ""
            else:
                paragraph.add_run("错")
            for extra in answer_cell.paragraphs[1:]:
                for run in extra.runs:
                    run.text = ""
            changed.append((old, answer_cell.text))
if len(changed) != 1:
    raise RuntimeError(f"Expected one Q74 row, found {len(changed)}")
doc.save(tmp)
tmp.replace(path)
print("changed", repr(changed[0][0]), "to", repr(changed[0][1]))
