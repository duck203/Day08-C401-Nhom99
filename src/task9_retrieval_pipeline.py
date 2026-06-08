"""
Task 9 — Retrieval Pipeline Hoàn Chỉnh.

Kết hợp semantic search + lexical search + reranking + PageIndex fallback
thành một pipeline thống nhất.

Logic:
    1. Chạy semantic_search + lexical_search song song
    2. Merge kết quả (RRF hoặc weighted fusion)
    3. Rerank
    4. Nếu top result score < threshold → fallback sang PageIndex
    5. Return top_k results
"""

from .task5_semantic_search import semantic_search
from .task6_lexical_search import lexical_search
from .task7_reranking import rerank, rerank_rrf
from .task8_pageindex_vectorless import pageindex_search


# =============================================================================
# CONFIGURATION
# =============================================================================

SCORE_THRESHOLD = 0.3   # Nếu best score < threshold → fallback PageIndex
DEFAULT_TOP_K = 5
RERANK_METHOD = "cross_encoder"  # "cross_encoder" | "mmr" | "rrf"


LEGAL_INTENT_TERMS = [
    "đi tù", "phạt tù", "hình phạt", "mức án", "bao nhiêu năm",
    "điều", "bộ luật", "luật", "nghị định", "tàng trữ", "sử dụng",
    "cai nghiện", "ma túy", "ma tuý",
]


def _is_legal_query(query: str) -> bool:
    text = query.lower()
    return any(term in text for term in LEGAL_INTENT_TERMS) and ("ma túy" in text or "ma tuý" in text)


def _expand_legal_query(query: str) -> str:
    if not _is_legal_query(query):
        return query
    return (
        f"{query}\n"
        "Từ khóa pháp lý liên quan: sử dụng trái phép chất ma túy, tàng trữ trái phép chất ma túy, "
        "Điều 249 Bộ luật Hình sự, phạt tù, cai nghiện, Luật Phòng chống ma túy 2021, "
        "Nghị định 105/2021, danh mục chất ma túy."
    )


def _boost_legal_results(query: str, results: list[dict]) -> list[dict]:
    if not _is_legal_query(query):
        return results
    boosted = []
    for item in results:
        copy = item.copy()
        metadata = copy.get("metadata", {})
        content = copy.get("content", "").lower()
        source = metadata.get("source", "").lower()
        if metadata.get("type") == "legal":
            copy["score"] = float(copy.get("score", 0.0)) + 0.35
        if "điều 249" in content or "dieu 249" in content or "bo-luat-hinh-su" in source:
            copy["score"] = float(copy.get("score", 0.0)) + 0.25
        if "luật phòng" in content or "luat-phong-chong-ma-tuy" in source:
            copy["score"] = float(copy.get("score", 0.0)) + 0.12
        boosted.append(copy)
    boosted.sort(key=lambda item: item.get("score", 0.0), reverse=True)
    return boosted


def retrieve(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    score_threshold: float = SCORE_THRESHOLD,
    use_reranking: bool = True,
) -> list[dict]:
    """
    Retrieval pipeline hoàn chỉnh với fallback logic.

    Pipeline:
        Query
          ├→ Semantic Search → results_dense
          ├→ Lexical Search  → results_sparse
          │
          ├→ Merge (RRF) → merged_results
          ├→ Rerank → reranked_results
          │
          └→ If best_score < threshold:
                └→ PageIndex Vectorless → fallback_results

    Args:
        query: Câu truy vấn
        top_k: Số lượng kết quả cuối cùng
        score_threshold: Ngưỡng điểm tối thiểu cho hybrid results
        use_reranking: Có áp dụng reranking hay không

    Returns:
        List of {
            'content': str,
            'score': float,
            'metadata': dict,
            'source': str  # 'hybrid' hoặc 'pageindex'
        }
    """
    retrieval_query = _expand_legal_query(query)
    dense_results = semantic_search(retrieval_query, top_k=top_k * 3)
    sparse_results = lexical_search(retrieval_query, top_k=top_k * 3)

    merged = rerank_rrf([dense_results, sparse_results], top_k=top_k * 3)
    for item in merged:
        item["source"] = "hybrid"
    merged = _boost_legal_results(query, merged)

    if use_reranking and merged:
        final_results = rerank(retrieval_query, merged, top_k=top_k, method=RERANK_METHOD)
        for item in final_results:
            item["source"] = "hybrid"
        final_results = _boost_legal_results(query, final_results)[:top_k]
    else:
        final_results = merged[:top_k]

    if not final_results or final_results[0]["score"] < score_threshold:
        fallback = pageindex_search(retrieval_query, top_k=top_k * 2)
        return _boost_legal_results(query, fallback)[:top_k]

    return final_results[:top_k]


if __name__ == "__main__":
    test_queries = [
        "Hình phạt cho tội tàng trữ trái phép chất ma tuý",
        "Nghệ sĩ nào bị bắt vì sử dụng ma tuý năm 2024",
        "Luật phòng chống ma tuý 2021 quy định gì về cai nghiện",
    ]

    for q in test_queries:
        print(f"\nQuery: {q}")
        print("-" * 60)
        results = retrieve(q, top_k=3)
        for i, r in enumerate(results, 1):
            print(f"  {i}. [{r['score']:.3f}] [{r['source']}] {r['content'][:80]}...")
