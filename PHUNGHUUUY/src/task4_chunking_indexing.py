from pathlib import Path
import pickle
import numpy as np

STANDARDIZED_DIR = Path(__file__).parent.parent / "data" / "standardized"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
CHUNKING_METHOD = "markdown_header"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

VECTOR_STORE = "inmemory"

_chunks_cache = None


def load_documents() -> list[dict]:
    documents = []
    for md_file in STANDARDIZED_DIR.rglob("*.md"):
        content = md_file.read_text(encoding="utf-8")
        if not content.strip():
            continue
        doc_type = "legal" if "legal" in str(md_file) else "news"
        documents.append({
            "content": content,
            "metadata": {"source": md_file.name, "type": doc_type}
        })
    return documents


def chunk_documents(documents: list[dict]) -> list[dict]:
    from langchain_text_splitters import (
        MarkdownHeaderTextSplitter,
        RecursiveCharacterTextSplitter,
    )

    headers_to_split_on = [
        ("#", "H1"),
        ("##", "H2"),
        ("###", "H3"),
    ]

    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False,
    )

    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for doc in documents:
        splits = markdown_splitter.split_text(doc["content"])
        for split in splits:
            text = split.page_content.strip()
            if not text:
                continue
            sub_texts = recursive_splitter.split_text(text)
            for i, chunk_text in enumerate(sub_texts):
                metadata = {**doc["metadata"], "chunk_index": i}
                metadata.update(split.metadata)
                chunks.append({
                    "content": chunk_text,
                    "metadata": metadata,
                })
    return chunks


def get_embedding_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBEDDING_MODEL)


def embed_chunks(chunks: list[dict]) -> list[dict]:
    model = get_embedding_model()
    texts = [c["content"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True)
    for chunk, emb in zip(chunks, embeddings):
        chunk["embedding"] = emb.tolist()
    return chunks


def index_to_vectorstore(chunks: list[dict]):
    persist_dir = Path(__file__).parent.parent / "data" / "chroma_db"
    persist_dir.mkdir(parents=True, exist_ok=True)

    data = {
        "chunks": chunks,
        "embeddings": np.array([c["embedding"] for c in chunks], dtype=np.float32),
    }
    with open(persist_dir / "index.pkl", "wb") as f:
        pickle.dump(data, f)

    print(f"Saved {len(chunks)} vectors to in-memory index")
    global _chunks_cache
    _chunks_cache = data


def load_index():
    global _chunks_cache
    if _chunks_cache is not None:
        return _chunks_cache

    persist_dir = Path(__file__).parent.parent / "data" / "chroma_db"
    index_path = persist_dir / "index.pkl"
    if index_path.exists():
        with open(index_path, "rb") as f:
            _chunks_cache = pickle.load(f)
        return _chunks_cache
    return None


def get_all_chunks():
    data = load_index()
    if data is None:
        return []
    return data["chunks"]


def get_embeddings():
    data = load_index()
    if data is None:
        return np.array([])
    return data["embeddings"]


def run_pipeline():
    print("=" * 50)
    print("Task 4: Chunking & Indexing")
    print(f"  Chunking: {CHUNKING_METHOD} (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    print(f"  Embedding: {EMBEDDING_MODEL} (dim={EMBEDDING_DIM})")
    print(f"  Vector Store: {VECTOR_STORE}")
    print("=" * 50)

    docs = load_documents()
    print(f"Loaded {len(docs)} documents")

    chunks = chunk_documents(docs)
    print(f"Created {len(chunks)} chunks")

    chunks = embed_chunks(chunks)
    print(f"Embedded {len(chunks)} chunks")

    index_to_vectorstore(chunks)
    print("Indexed to in-memory store")


if __name__ == "__main__":
    run_pipeline()
