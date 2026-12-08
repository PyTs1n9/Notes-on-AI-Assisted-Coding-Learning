from PIL import Image, ImageOps, ImageDraw
from pathlib import Path
files = sorted(Path(r"D:\Code\Python\人工智能基础\tmp\source_render").glob("page-*.png"), key=lambda p:int(p.stem.split("-")[1]))
thumbs=[]
for f in files:
    im=Image.open(f).convert("RGB")
    im.thumbnail((420,594))
    canvas=Image.new("RGB",(440,640),"white")
    canvas.paste(im,((440-im.width)//2,30))
    ImageDraw.Draw(canvas).text((15,10),f.stem,fill="black")
    thumbs.append(canvas)
cols=3
rows=(len(thumbs)+cols-1)//cols
sheet=Image.new("RGB",(cols*440,rows*640),(220,220,220))
for i,im in enumerate(thumbs):
    sheet.paste(im,((i%cols)*440,(i//cols)*640))
sheet.save(r"D:\Code\Python\人工智能基础\tmp\source_render\contact-sheet.png")
