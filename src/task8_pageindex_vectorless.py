"""
Task 8 — PageIndex Vectorless RAG.

Đăng ký tài khoản tại: https://pageindex.ai/
SDK & sample code: https://github.com/VectifyAI/PageIndex

PageIndex cho phép RAG mà không cần vector store — sử dụng
structural understanding của document thay vì embedding.

Cài đặt:
    pip install pageindex

Hướng dẫn:
    1. Đăng ký account tại pageindex.ai
    2. Lấy API key
    3. Upload documents
    4. Query sử dụng PageIndex API
"""

import os
import json
import re
from pathlib import Path
from dotenv import load_dotenv

from .task4_chunking_indexing import load_or_build_index

load_dotenv()

PAGEINDEX_API_KEY = os.getenv("PAGEINDEX_API_KEY", "")
USE_PAGEINDEX = os.getenv("USE_PAGEINDEX", "false").lower() == "true"
STANDARDIZED_DIR = Path(__file__).parent.parent / "data" / "standardized"
PAGEINDEX_MANIFEST = Path(__file__).parent.parent / "data" / "pageindex_manifest.json"


def upload_documents():
    """
    Upload toàn bộ markdown documents lên PageIndex.
    """
    docs = list(STANDARDIZED_DIR.rglob("*.md"))
    manifest = []

    if USE_PAGEINDEX and PAGEINDEX_API_KEY:
        try:
            from pageindex import PageIndex

            client = PageIndex(api_key=PAGEINDEX_API_KEY)
            for md_file in docs:
                content = md_file.read_text(encoding="utf-8")
                metadata = {"filename": md_file.name, "type": md_file.parent.name}
                if hasattr(client, "upload"):
                    client.upload(content=content, metadata=metadata)
                elif hasattr(client, "add_document"):
                    client.add_document(content=content, metadata=metadata)
                manifest.append(metadata)
                print(f"  ✓ Uploaded to PageIndex: {md_file.name}")
            PAGEINDEX_MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            return manifest
        except Exception as exc:
            print(f"  ⚠ PageIndex SDK upload unavailable, using local fallback: {exc}")

    for md_file in docs:
        print(f"  ✓ Ready for PageIndex/local fallback: {md_file.name}")
        manifest.append({"filename": md_file.name, "type": md_file.parent.name})
    PAGEINDEX_MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[\wÀ-ỹ]+", text.lower()))


def pageindex_search(query: str, top_k: int = 5) -> list[dict]:
    """
    Vectorless retrieval sử dụng PageIndex.
    Dùng làm fallback khi hybrid search không có kết quả tốt.

    Args:
        query: Câu truy vấn
        top_k: Số lượng kết quả tối đa

    Returns:
        List of {
            'content': str,
            'score': float,
            'metadata': dict,
            'source': 'pageindex'   # Đánh dấu nguồn retrieval
        }
    """
    if USE_PAGEINDEX and PAGEINDEX_API_KEY:
        try:
            from pageindex import PageIndex

            client = PageIndex(api_key=PAGEINDEX_API_KEY)
            raw_results = []
            if hasattr(client, "query"):
                raw_results = client.query(query=query, top_k=top_k)
            elif hasattr(client, "search"):
                raw_results = client.search(query=query, top_k=top_k)

            results = []
            for result in raw_results or []:
                if isinstance(result, dict):
                    content = result.get("content") or result.get("text") or result.get("answer", "")
                    score = result.get("score", 1.0)
                    metadata = result.get("metadata", {})
                else:
                    content = getattr(result, "content", None) or getattr(result, "text", "")
                    score = getattr(result, "score", 1.0)
                    metadata = getattr(result, "metadata", {})
                results.append({
                    "content": content,
                    "score": float(score),
                    "metadata": metadata,
                    "source": "pageindex",
                })
            if results:
                return results[:top_k]
        except Exception as exc:
            print(f"  ⚠ PageIndex SDK query unavailable, using local fallback: {exc}")

    query_tokens = _tokens(query)
    legal_intent = ("ma túy" in query.lower() or "ma tuý" in query.lower()) and any(
        term in query.lower()
        for term in ["đi tù", "phạt tù", "hình phạt", "bộ luật", "điều 249", "tàng trữ", "sử dụng"]
    )
    results = []
    for chunk in load_or_build_index():
        doc_tokens = _tokens(chunk["content"])
        overlap = len(query_tokens & doc_tokens)
        score = overlap / max(1, len(query_tokens))
        metadata = chunk.get("metadata", {})
        if legal_intent and metadata.get("type") == "legal":
            score += 0.35
        if legal_intent and "bo-luat-hinh-su" in metadata.get("source", ""):
            score += 0.25
        if score > 0 or not query_tokens:
            results.append({
                "content": chunk["content"],
                "score": float(score),
                "metadata": metadata,
                "source": "pageindex",
            })
    results.sort(key=lambda item: item["score"], reverse=True)
    return results[:top_k]


if __name__ == "__main__":
    if not PAGEINDEX_API_KEY:
        print("⚠ Hãy set PAGEINDEX_API_KEY trong file .env")
        print("  Đăng ký tại: https://pageindex.ai/")
    else:
        print("Uploading documents...")
        upload_documents()

        print("\nTest query:")
        results = pageindex_search("hình phạt sử dụng ma tuý", top_k=3)
        for r in results:
            print(f"[{r['score']:.3f}] {r['content'][:100]}...")
