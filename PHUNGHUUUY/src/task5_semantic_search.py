import numpy as np

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

_model = None


def _get_embedding(text: str) -> list[float]:
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model.encode(text).tolist()


def semantic_search(query: str, top_k: int = 10) -> list[dict]:
    from src.task4_chunking_indexing import get_all_chunks, get_embeddings

    chunks = get_all_chunks()
    if not chunks:
        return []

    embeddings = get_embeddings()
    query_vec = np.array(_get_embedding(query), dtype=np.float32)

    norms = np.linalg.norm(embeddings, axis=1)
    query_norm = np.linalg.norm(query_vec)
    if norms.max() == 0 or query_norm == 0:
        similarities = np.zeros(len(chunks))
    else:
        similarities = np.dot(embeddings, query_vec) / (norms * query_norm + 1e-10)

    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []
    for idx in top_indices:
        results.append({
            "content": chunks[idx]["content"],
            "score": float(similarities[idx]),
            "metadata": {
                "source": chunks[idx]["metadata"].get("source", ""),
                "doc_type": chunks[idx]["metadata"].get("type", ""),
            }
        })

    return results


if __name__ == "__main__":
    results = semantic_search("hình phạt cho tội tàng trữ ma tuý", top_k=5)
    for r in results:
        print(f"[{r['score']:.3f}] {r['content'][:100]}...")
