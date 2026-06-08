import json
import io
from pathlib import Path

import fitz
from markitdown import MarkItDown
from win32com.client import Dispatch


def _convert_doc_via_word(filepath):
    word = Dispatch("Word.Application")
    word.Visible = False
    doc = None
    try:
        doc = word.Documents.Open(str(filepath.resolve()), ReadOnly=True)
        return doc.Content.Text
    finally:
        if doc is not None:
            doc.Close()
        word.Quit()


def _convert_pdf_scanned(filepath):
    import easyocr
    reader = easyocr.Reader(["vi", "en"], gpu=False)
    doc = fitz.open(filepath)
    pages_text = []
    for i, page in enumerate(doc):
        pix = page.get_pixmap(dpi=200)
        img_bytes = pix.tobytes("png")
        blocks = reader.readtext(img_bytes, detail=0)
        pages_text.append("\n".join(blocks))
        print(f"  OCR page {i + 1}/{len(doc)}")
    return "\n\n".join(pages_text)


SRC_DIR = Path("data/landing")
DST_DIR = Path("data/standardized")
md = MarkItDown()

files = sorted(SRC_DIR.rglob("*"))
for src in files:
    if src.name.startswith(".") or not src.is_file():
        continue
    rel = src.relative_to(SRC_DIR)
    dst = DST_DIR / rel.with_suffix(".md")
    dst.parent.mkdir(parents=True, exist_ok=True)

    ext = src.suffix.lower()
    try:
        if ext == ".pdf":
            result = md.convert(str(src))
            text = result.text_content if (result and result.text_content) else None
            if not text:
                print(f"OCR needed for: {src.name}")
                text = _convert_pdf_scanned(src)
        elif ext == ".doc":
            text = _convert_doc_via_word(src)
        elif ext == ".json":
            data = json.loads(src.read_text(encoding="utf-8"))
            header = f"# {data.get('title', 'Unknown')}\n\n"
            header += f"**Source:** {data.get('url', 'N/A')}\n"
            header += f"**Crawled:** {data.get('date_crawled', 'N/A')}\n\n---\n\n"
            text = header + data.get("content_markdown", "")
        else:
            print(f"Skipped: {src.name}")
            continue
        dst.write_text(text, encoding="utf-8")
        print(f"OK: {src.name} -> {dst.name}")
    except Exception as e:
        print(f"Error: {src.name} -> {e}")
