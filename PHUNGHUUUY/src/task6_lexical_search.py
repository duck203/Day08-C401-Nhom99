from pathlib import Path

_bm25 = None
_corpus = []


def _load_corpus() -> list[dict]:
    std_dir = Path(__file__).parent.parent / "data" / "standardized"
    documents = []
    for md_file in std_dir.rglob("*.md"):
        content = md_file.read_text(encoding="utf-8")
        if not content.strip():
            continue
        doc_type = "legal" if "legal" in str(md_file) else "news"
        documents.append({
            "content": content,
            "metadata": {"source": md_file.name, "type": doc_type}
        })
    return documents


def _build_bm25_index(corpus: list[dict]):
    from rank_bm25 import BM25Okapi

    tokenized_corpus = [doc["content"].lower().split() for doc in corpus]
    bm25 = BM25Okapi(tokenized_corpus)
    return bm25


def _ensure_index():
    global _bm25, _corpus
    if _bm25 is None:
        _corpus = _load_corpus()
        _bm25 = _build_bm25_index(_corpus)


def lexical_search(query: str, top_k: int = 10) -> list[dict]:
    _ensure_index()
    global _bm25, _corpus

    tokenized_query = query.lower().split()
    scores = _bm25.get_scores(tokenized_query)

    import numpy as np
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        if scores[idx] > 0:
            results.append({
                "content": _corpus[idx]["content"],
                "score": float(scores[idx]),
                "metadata": _corpus[idx]["metadata"],
            })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results


if __name__ == "__main__":
    results = lexical_search("Điều 248 tàng trữ trái phép chất ma tuý", top_k=5)
    for r in results:
        print(f"[{r['score']:.3f}] {r['content'][:100]}...")
