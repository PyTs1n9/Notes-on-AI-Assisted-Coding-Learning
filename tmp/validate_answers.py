from docx import Document
p = r"D:\Code\Python\人工智能基础\output\人工智能应用技术理论题题目与答案对照.docx"
d = Document(p)
answers = []
for t in d.tables:
    for row in t.rows[1:]:
        answers.append(row.cells[1].paragraphs[0].text.strip())
invalid = []
for i, a in enumerate(answers):
    if i < 50 or i >= 100:
        if a not in "ABCD":
            invalid.append((i + 1, a))
    elif a not in ["对", "错"]:
        invalid.append((i + 1, a))
print("answer_count", len(answers))
print("first", answers[:10])
print("judgment_sample", answers[50:55])
print("last", answers[-10:])
print("invalid", invalid[:10])
