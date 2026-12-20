from schema import BOOK_FILES
from pathlib import Path
import pymupdf as fitz, json

base = Path.home() / "Downloads"
cache = Path("private")
docs = [
    next(f for f in base.glob(f"{n} *.pdf") if " - Part " not in f.name)
    for n in range(1, 12)
]
if __name__ == "__main__":
    cache.mkdir(exist_ok=True)
    for (name, files), pdf in zip(BOOK_FILES, docs):
        doc = fitz.open(pdf)
        pages = [p.get_text() for p in doc]
        print(
            name, len(pages), sum(map(len, pages)), str(doc.get_toc()[:2]), flush=True
        )
        (cache / (name + ".json")).write_text(json.dumps(pages), encoding="utf8")
        (cache / (name + ".txt")).write_text(
            "\n".join(f"{i + 1} " + " ".join(t.split()) for i, t in enumerate(pages)),
            encoding="utf8",
        )
