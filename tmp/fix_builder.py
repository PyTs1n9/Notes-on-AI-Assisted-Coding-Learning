from pathlib import Path
p = Path(r"D:\Code\Python\人工智能基础\build_qa_doc.py")
s = p.read_text(encoding="utf-8")
s = s.replace("    B D D A B A\n    B C A C C B", "    B D D B A A\n    B C A C B C")
s = s.replace('doc.add_page_break()`r`nadd_section_heading("三、备用单项选择题 101-150")', 'doc.add_page_break()\nadd_section_heading("三、备用单项选择题 101-150")')
p.write_text(s, encoding="utf-8")
print("patched")
