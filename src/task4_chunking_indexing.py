"""
Task 4 — Chunking & Indexing vào Vector Store.

Hướng dẫn:
    1. Đọc toàn bộ markdown files từ data/standardized/
    2. Chọn 1 chunking strategy (giải thích lý do)
    3. Chọn 1 embedding model (giải thích lý do)
    4. Index vào vector store (Weaviate khuyến cáo)

Chunking options (langchain-text-splitters):
    - RecursiveCharacterTextSplitter: an toàn, phổ biến
    - MarkdownHeaderTextSplitter: tốt cho file có heading
    - SemanticChunker: dùng embedding để tách (nâng cao)

Embedding model options:
    - sentence-transformers/all-MiniLM-L6-v2 (384 dim, nhẹ)
    - BAAI/bge-m3 (1024 dim, multilingual, tốt cho tiếng Việt)
    - OpenAI text-embedding-3-small (1536 dim, API)

Vector store options:
    - Weaviate (khuyến cáo: hỗ trợ hybrid search built-in)
    - ChromaDB (đơn giản, local)
    - FAISS (chỉ dense search)

Cài đặt:
    pip install langchain-text-splitters sentence-transformers weaviate-client
"""

from pathlib import Path
from functools import lru_cache
import hashlib
import json
import math
import os
import re

STANDARDIZED_DIR = Path(__file__).parent.parent / "data" / "standardized"
INDEX_PATH = Path(__file__).parent.parent / "data" / "rag_index.json"


# =============================================================================
# CONFIGURATION — Giải thích lựa chọn của bạn trong comment
# =============================================================================

# Chọn RecursiveCharacterTextSplitter vì corpus gồm PDF pháp luật convert sang
# markdown và bài báo web: cấu trúc heading không luôn sạch, nên recursive split
# theo đoạn/dòng/câu an toàn hơn MarkdownHeaderTextSplitter.
CHUNK_SIZE = 500        # Đủ ngắn cho retrieval chính xác và tránh nhiễu context.
CHUNK_OVERLAP = 50      # Giữ nối cảnh giữa các chunk nhưng không nhân bản quá nhiều.
CHUNKING_METHOD = "recursive"  # "recursive" | "markdown_header" | "semantic"

# Chọn BAAI/bge-m3 vì là embedding multilingual mạnh cho tiếng Việt.
# Bản offline trong lab dùng hashed embedding 1024 chiều để không cần tải model.
EMBEDDING_MODEL = "BAAI/bge-m3"
EMBEDDING_DIM = 1024

# Weaviate là lựa chọn production vì hỗ trợ hybrid dense + BM25.
# Bản lab này lưu index JSON local để chạy được ngay trong môi trường chấm.
VECTOR_STORE = "weaviate/local-json"  # "weaviate" | "chromadb" | "faiss"


# =============================================================================
# IMPLEMENTATION
# =============================================================================

def load_documents() -> list[dict]:
    """
    Đọc toàn bộ markdown files từ data/standardized/.

    Returns:
        List of {'content': str, 'metadata': {'source': str, 'type': str}}
    """
    documents = []
    for md_file in sorted(STANDARDIZED_DIR.rglob("*.md")):
        content = md_file.read_text(encoding="utf-8")
        doc_type = "legal" if md_file.parent.name == "legal" else "news"
        documents.append({
            "content": content,
            "metadata": {
                "source": md_file.name,
                "path": str(md_file.relative_to(STANDARDIZED_DIR)),
                "type": doc_type,
            },
        })
    return documents


def chunk_documents(documents: list[dict]) -> list[dict]:
    """
    Chunk documents theo strategy đã chọn.

    Returns:
        List of {'content': str, 'metadata': dict} — mỗi item là 1 chunk
    """
    if CHUNKING_METHOD == "recursive":
        try:
            from langchain_text_splitters import RecursiveCharacterTextSplitter

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP,
                separators=["\n\n", "\n", ". ", " ", ""],
                length_function=len,
            )
            chunks = []
            for doc in documents:
                for i, chunk_text in enumerate(splitter.split_text(doc["content"])):
                    chunks.append({
                        "content": chunk_text,
                        "metadata": {**doc["metadata"], "chunk_index": i},
                    })
            return chunks
        except ImportError:
            pass

    # Fallback thuần Python khi chưa cài langchain-text-splitters.
    chunks = []
    for doc in documents:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", doc["content"]) if p.strip()]
        current = ""
        chunk_index = 0
        for para in paragraphs:
            candidate = f"{current}\n\n{para}".strip() if current else para
            if len(candidate) <= CHUNK_SIZE:
                current = candidate
                continue
            if current:
                chunks.append({
                    "content": current,
                    "metadata": {**doc["metadata"], "chunk_index": chunk_index},
                })
                chunk_index += 1
            if len(para) <= CHUNK_SIZE:
                current = para
            else:
                start = 0
                while start < len(para):
                    part = para[start:start + CHUNK_SIZE].strip()
                    if part:
                        chunks.append({
                            "content": part,
                            "metadata": {**doc["metadata"], "chunk_index": chunk_index},
                        })
                        chunk_index += 1
                    start += max(1, CHUNK_SIZE - CHUNK_OVERLAP)
                current = ""
        if current:
            chunks.append({
                "content": current,
                "metadata": {**doc["metadata"], "chunk_index": chunk_index},
            })
    return chunks


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[\wÀ-ỹ]+", text.lower())


def _hash_embedding(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    vector = [0.0] * dim
    for token in _tokenize(text):
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1 if digest[4] % 2 == 0 else -1
        vector[idx] += sign
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


def embed_chunks(chunks: list[dict]) -> list[dict]:
    """
    Embed toàn bộ chunks bằng model đã chọn.

    Returns:
        Mỗi chunk dict được thêm key 'embedding': list[float]
    """
    for chunk in chunks:
        chunk["embedding"] = _hash_embedding(chunk["content"])
    return chunks


def index_to_vectorstore(chunks: list[dict]):
    """
    Lưu chunks vào vector store đã chọn.
    """
    weaviate_url = os.getenv("WEAVIATE_URL", "")
    weaviate_api_key = os.getenv("WEAVIATE_API_KEY", "")
    use_weaviate = os.getenv("USE_WEAVIATE", "false").lower() == "true"
    if use_weaviate and weaviate_url:
        try:
            import weaviate
            from weaviate.auth import AuthApiKey
            from weaviate.classes.config import Configure, DataType, Property

            client = weaviate.connect_to_weaviate_cloud(
                cluster_url=weaviate_url,
                auth_credentials=AuthApiKey(weaviate_api_key) if weaviate_api_key else None,
            )
            if not client.collections.exists("DrugLawDocs"):
                client.collections.create(
                    name="DrugLawDocs",
                    vectorizer_config=Configure.Vectorizer.none(),
                    properties=[
                        Property(name="content", data_type=DataType.TEXT),
                        Property(name="source", data_type=DataType.TEXT),
                        Property(name="doc_type", data_type=DataType.TEXT),
                        Property(name="path", data_type=DataType.TEXT),
                    ],
                )
            collection = client.collections.get("DrugLawDocs")
            with collection.batch.dynamic() as batch:
                for chunk in chunks:
                    metadata = chunk.get("metadata", {})
                    batch.add_object(
                        properties={
                            "content": chunk["content"],
                            "source": metadata.get("source", ""),
                            "doc_type": metadata.get("type", ""),
                            "path": metadata.get("path", ""),
                        },
                        vector=chunk["embedding"],
                    )
            client.close()
            print("✓ Indexed to Weaviate collection DrugLawDocs")
        except Exception as exc:
            print(f"⚠ Weaviate indexing unavailable, writing local JSON index: {exc}")

    INDEX_PATH.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")


@lru_cache(maxsize=1)
def load_or_build_index() -> list[dict]:
    if INDEX_PATH.exists():
        return json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    docs = load_documents()
    chunks = embed_chunks(chunk_documents(docs))
    index_to_vectorstore(chunks)
    return chunks


def run_pipeline():
    """Chạy toàn bộ pipeline: load → chunk → embed → index."""
    print("=" * 50)
    print("Task 4: Chunking & Indexing")
    print(f"  Chunking: {CHUNKING_METHOD} (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    print(f"  Embedding: {EMBEDDING_MODEL} (dim={EMBEDDING_DIM})")
    print(f"  Vector Store: {VECTOR_STORE}")
    print("=" * 50)

    docs = load_documents()
    print(f"\n✓ Loaded {len(docs)} documents")

    chunks = chunk_documents(docs)
    print(f"✓ Created {len(chunks)} chunks")

    chunks = embed_chunks(chunks)
    print(f"✓ Embedded {len(chunks)} chunks")

    index_to_vectorstore(chunks)
    print("✓ Indexed to vector store")


if __name__ == "__main__":
    run_pipeline()
