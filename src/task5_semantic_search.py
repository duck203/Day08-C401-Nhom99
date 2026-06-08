"""
Task 5 — Semantic Search Module.

Viết module tìm kiếm ngữ nghĩa (dense retrieval) trên vector store.

Yêu cầu:
    - Input: query string + top_k
    - Output: danh sách chunks có score, sorted descending
    - Phải tương thích với embedding model và vector store ở Task 4
"""

import math
import os

from .task4_chunking_indexing import _hash_embedding, load_or_build_index

_WEAVIATE_UNAVAILABLE = False


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (
        (math.sqrt(sum(x * x for x in a)) or 1.0) *
        (math.sqrt(sum(y * y for y in b)) or 1.0)
    )


def semantic_search(query: str, top_k: int = 10) -> list[dict]:
    """
    Tìm kiếm ngữ nghĩa sử dụng vector similarity.

    Args:
        query: Câu truy vấn
        top_k: Số lượng kết quả tối đa

    Returns:
        List of {
            'content': str,      # Nội dung chunk
            'score': float,      # Cosine similarity score
            'metadata': dict     # source, doc_type, chunk_index
        }
        Sorted by score descending.
    """
    query_embedding = _hash_embedding(query)

    weaviate_url = os.getenv("WEAVIATE_URL", "")
    weaviate_api_key = os.getenv("WEAVIATE_API_KEY", "")
    use_weaviate = os.getenv("USE_WEAVIATE", "false").lower() == "true"
    global _WEAVIATE_UNAVAILABLE
    if use_weaviate and weaviate_url and not _WEAVIATE_UNAVAILABLE:
        try:
            import weaviate
            from weaviate.auth import AuthApiKey
            from weaviate.classes.query import MetadataQuery

            client = weaviate.connect_to_weaviate_cloud(
                cluster_url=weaviate_url,
                auth_credentials=AuthApiKey(weaviate_api_key) if weaviate_api_key else None,
            )
            collection = client.collections.get("DrugLawDocs")
            response = collection.query.near_vector(
                near_vector=query_embedding,
                limit=top_k,
                return_metadata=MetadataQuery(distance=True),
            )
            results = []
            for obj in response.objects:
                distance = getattr(obj.metadata, "distance", 1.0) or 0.0
                results.append({
                    "content": obj.properties.get("content", ""),
                    "score": float(1 - distance),
                    "metadata": {
                        "source": obj.properties.get("source", ""),
                        "type": obj.properties.get("doc_type", ""),
                        "path": obj.properties.get("path", ""),
                    },
                })
            client.close()
            if results:
                return results
        except Exception as exc:
            _WEAVIATE_UNAVAILABLE = True
            print(f"⚠ Weaviate semantic search unavailable, using local index: {exc}")

    scored = []
    for chunk in load_or_build_index():
        score = _cosine(query_embedding, chunk.get("embedding", []))
        scored.append({
            "content": chunk["content"],
            "score": float(score),
            "metadata": chunk.get("metadata", {}),
            "embedding": chunk.get("embedding", []),
        })
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:top_k]


if __name__ == "__main__":
    # Test
    results = semantic_search("hình phạt cho tội tàng trữ ma tuý", top_k=5)
    for r in results:
        print(f"[{r['score']:.3f}] {r['content'][:100]}...")
