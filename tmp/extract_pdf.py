from pathlib import Path
from pypdf import PdfReader
import pypdfium2 as pdfium

src = Path(r"D:\桌面\赛项3 人工智能应用技术赛项说明(1).pdf")
out = Path(r"D:\Code\Python\人工智能基础\tmp\pdfs")
render_dir = Path(r"D:\Code\Python\人工智能基础\tmp\source_render")
reader = PdfReader(str(src))
parts = []
for i, page in enumerate(reader.pages, 1):
    text = page.extract_text() or ""
    parts.append(f"\n===== 第 {i} 页 =====\n{text}\n")
(out / "source_text.txt").write_text("".join(parts), encoding="utf-8")
pdf = pdfium.PdfDocument(str(src))
for i in range(len(pdf)):
    page = pdf[i]
    bitmap = page.render(scale=1.5)
    image = bitmap.to_pil()
    image.save(render_dir / f"page-{i+1}.png")
print(f"pages={len(reader.pages)}")
print(f"text_chars={sum(len(p) for p in parts)}")
print(f"images={len(list(render_dir.glob('page-*.png')))}")
