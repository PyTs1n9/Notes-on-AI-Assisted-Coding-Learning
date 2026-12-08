from PIL import Image, ImageDraw
from pathlib import Path
p = Path(r"D:\Code\Python\人工智能基础\tmp\render_qa_final2")
files = sorted(p.glob("final2page-*.png"))
print("pages", len(files))
thumb_w, gap, label_h, cols, rows = 520, 24, 30, 2, 2
thumbs = []
for f in files:
    im = Image.open(f).convert("RGB")
    thumbs.append(im.resize((thumb_w, round(im.height * thumb_w / im.width))))
th = max(im.height for im in thumbs)
sheet_h = rows * (th + label_h) + gap * (rows + 1)
sheet_w = cols * thumb_w + gap * (cols + 1)
for si in range((len(files) + 3) // 4):
    sh = Image.new("RGB", (sheet_w, sheet_h), "#d9dde3")
    d = ImageDraw.Draw(sh)
    for j in range(4):
        idx = si * 4 + j
        if idx >= len(files):
            break
        x = gap + (j % 2) * (thumb_w + gap)
        y = gap + (j // 2) * (th + label_h + gap)
        sh.paste(thumbs[idx], (x, y + label_h))
        d.text((x + 4, y + 6), f"Page {idx + 1}", fill="black")
    sh.save(p / f"contact-{si + 1}.png")
print("contacts", (len(files) + 3) // 4)
