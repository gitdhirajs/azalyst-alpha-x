from extract import cache, docs, BOOK_FILES
import re
import pymupdf
from PIL import Image, ImageDraw

out = cache / "renders"
out.mkdir(exist_ok=True)
for ix, (b, fs) in enumerate(BOOK_FILES[:5]):
    doc = pymupdf.open(docs[ix])
    targets = set()
    for n, p in enumerate(doc, 1):
        t = p.get_text()
        if (
            re.search(
                r"\b(?:Fig(?:ure)?|tabl[eE]|Exhibit|Chart)\s*\.?\s*[a-z0-9]+[.\-]\d",
                t,
                re.I,
            )
            or len(p.get_images()) > 1
            or (ix == 4 and re.search("Correct|Trades|Points|Grand Total", t))
        ):
            targets.add(n)
    targets.update(
        (
            [166, 167, 168, 169, 199, 210, 227, 410],
            [126, 144, 153, 157, 176, 181, 201],
            [51, 54, 75, 101, 142, 181, 208, 240, 262, 300, 324],
            [17, 27, 36, 41, 47, 53, 63, 68, 76, 79, 87, 94, 104, 114, 120],
            [64, 68, 75, 80, 83, 90, 95, 99, 102, 106, 108, 116],
        )[ix]
    )
    for j, n in enumerate(sorted(targets)):
        if j % 30 == 0:
            sheet = Image.new("RGB", (1200, 1500), "#dddddd")
        f = out / f"{b}-{n}.png"
        if not f.exists():
            doc[n - 1].get_pixmap(dpi=150, colorspace=pymupdf.csGRAY).save(f)
        im = Image.open(f)
        im.thumbnail((194, 278))
        x = j % 6 * 200
        y = j % 30 // 6 * 300
        sheet.paste(im, (x, y))
        ImageDraw.Draw(sheet).text((x, y + 278), f"{b} {n}", fill="black")
        if j % 30 == 29 or j == len(targets) - 1:
            sheet.save(out / f"{b}_sheet{j // 30}.jpg", quality=90)
    print(b, len(targets), flush=True)
