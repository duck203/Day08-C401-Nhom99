import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

PAGEINDEX_API_KEY = os.getenv("PAGEINDEX_API_KEY", "")
STANDARDIZED_DIR = Path(__file__).parent.parent / "data" / "standardized"


def pageindex_search(query: str, top_k: int = 5) -> list[dict]:
    if PAGEINDEX_API_KEY:
        try:
            from pageindex import PageIndex

            pi = PageIndex(api_key=PAGEINDEX_API_KEY)
            results = pi.query(query=query, top_k=top_k)

            return [
                {
                    "content": r.text,
                    "score": r.score,
                    "metadata": r.metadata,
                    "source": "pageindex"
                }
                for r in results
            ]
        except Exception as e:
            print(f"PageIndex query failed: {e}, using fallback")

    from src.task6_lexical_search import lexical_search
    results = lexical_search(query, top_k=top_k)
    for item in results:
        item["source"] = "pageindex"
    return results


if __name__ == "__main__":
    if not PAGEINDEX_API_KEY:
        print("Using local fallback (no PAGEINDEX_API_KEY in .env)")
    else:
        print("Using PageIndex API")

    print("\nTest query:")
    results = pageindex_search("hình phạt sử dụng ma tuý", top_k=3)
    for r in results:
        print(f"[{r['score']:.3f}] {r['content'][:100]}...")
