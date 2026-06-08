"""
Task 3 — Convert toàn bộ file trong data/landing/ thành Markdown.

Sử dụng MarkItDown của Microsoft:
    https://github.com/microsoft/markitdown

Cài đặt:
    pip install markitdown pymupdf easyocr pywin32

Hướng dẫn:
    1. Scan toàn bộ file trong data/landing/ (PDF, DOC, JSON)
    2. Convert sang Markdown
    3. Lưu vào data/standardized/ giữ nguyên cấu trúc thư mục
"""

import io
import json
from pathlib import Path

import fitz
from markitdown import MarkItDown
from win32com.client import Dispatch


LANDING_DIR = Path(__file__).parent.parent / "data" / "landing"
OUTPUT_DIR = Path(__file__).parent.parent / "data" / "standardized"


def _extract_doc_via_word(filepath):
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


def _extract_pdf_via_ocr(filepath):
    import easyocr
    reader = easyocr.Reader(["vi", "en"], gpu=False)
    doc = fitz.open(filepath)
    pages_text = []
    for i, page in enumerate(doc):
        pix = page.get_pixmap(dpi=200)
        img_bytes = pix.tobytes("png")
        blocks = reader.readtext(img_bytes, detail=0)
        pages_text.append("\n".join(blocks))
        print(f"    OCR page {i + 1}/{len(doc)}: {len(blocks)} blocks")
    return "\n\n".join(pages_text)


def convert_legal_docs():
    """Convert PDF/DOC files trong data/landing/legal/ sang markdown."""
    legal_dir = LANDING_DIR / "legal"
    output_dir = OUTPUT_DIR / "legal"
    output_dir.mkdir(parents=True, exist_ok=True)

    md = MarkItDown()

    for filepath in legal_dir.iterdir():
        suffix = filepath.suffix.lower()
        if suffix not in (".pdf", ".doc"):
            continue

        print(f"Converting: {filepath.name}")
        output_path = output_dir / f"{filepath.stem}.md"

        try:
            if suffix == ".doc":
                text = _extract_doc_via_word(filepath)
            elif suffix == ".pdf":
                result = md.convert(str(filepath))
                text = result.text_content if (result and result.text_content) else None
                if not text:
                    print(f"  No text via MarkItDown, trying OCR...")
                    text = _extract_pdf_via_ocr(filepath)
            output_path.write_text(text, encoding="utf-8")
            print(f"  OK Saved: {output_path}")
        except Exception as e:
            print(f"  ERROR: {e}")


def convert_news_articles():
    """Convert JSON crawled articles trong data/landing/news/ sang markdown."""
    news_dir = LANDING_DIR / "news"
    output_dir = OUTPUT_DIR / "news"
    output_dir.mkdir(parents=True, exist_ok=True)

    for filepath in news_dir.iterdir():
        if filepath.suffix.lower() == ".json":
            print(f"Converting: {filepath.name}")
            data = json.loads(filepath.read_text(encoding="utf-8"))
            output_path = output_dir / f"{filepath.stem}.md"

            # Thêm metadata header
            header = f"# {data.get('title', 'Unknown')}\n\n"
            header += f"**Source:** {data.get('url', 'N/A')}\n"
            header += f"**Crawled:** {data.get('date_crawled', 'N/A')}\n\n---\n\n"

            content = header + data.get("content_markdown", "")
            output_path.write_text(content, encoding="utf-8")
            print(f"  OK Saved: {output_path}")


def convert_all():
    """Convert toàn bộ files."""
    print("=" * 50)
    print("Task 3: Convert to Markdown (MarkItDown)")
    print("=" * 50)

    print("\n--- Legal Documents ---")
    convert_legal_docs()

    print("\n--- News Articles ---")
    convert_news_articles()

    print("\nDone! Output tai:", OUTPUT_DIR)


if __name__ == "__main__":
    convert_all()
