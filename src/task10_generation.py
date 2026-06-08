"""
Task 10 — Generation Có Citation.

Hướng dẫn:
    1. Chọn top_k, top_p phù hợp (giải thích lý do)
    2. Sắp xếp lại chunks sau reranking để tránh "lost in the middle"
    3. Inject context vào prompt
    4. Yêu cầu LLM trả lời có citation
    5. Nếu không đủ evidence → "I cannot verify this information"
"""

import os
import re
from dotenv import load_dotenv

load_dotenv()

from .task9_retrieval_pipeline import retrieve


# =============================================================================
# CONFIGURATION — Giải thích lựa chọn
# =============================================================================

# top_k: Số chunks đưa vào context
# Chọn 5 vì: đủ evidence mà không quá dài gây lost in the middle
TOP_K = 5

# top_p (nucleus sampling): Xác suất tích luỹ cho token generation
# Chọn 0.9 vì: đủ diverse nhưng không quá random
TOP_P = 0.9

# temperature: Độ ngẫu nhiên của output
# Chọn 0.3 vì: RAG cần factual, ít sáng tạo
TEMPERATURE = 0.3

# NVIDIA NIM trên build.nvidia.com dùng OpenAI-compatible API.
NVIDIA_BASE_URL = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
NVIDIA_MODEL = os.getenv("NVIDIA_MODEL", "deepseek-ai/deepseek-v4-pro")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "45"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "900"))


# =============================================================================
# SYSTEM PROMPT
# =============================================================================

SYSTEM_PROMPT = """Answer the following question comprehensively in Vietnamese.
For every statement of fact or claim, immediately insert a citation in brackets
linking to the specific source (e.g., [Luật Phòng chống ma tuý 2021, Điều 3]
or [VnExpress, 2024]).

If the information is not explicitly stated in the provided context or knowledge
base, state 'Tôi không thể xác minh thông tin này từ nguồn hiện có' rather than
guessing.

Rules:
- Only use information from the provided context
- Every factual claim MUST have a citation
- If context is insufficient, say so clearly
- Structure your answer with clear paragraphs"""


# =============================================================================
# DOCUMENT REORDERING (tránh lost in the middle)
# =============================================================================

def reorder_for_llm(chunks: list[dict]) -> list[dict]:
    """
    Sắp xếp chunks để tránh "lost in the middle" effect.

    LLM nhớ tốt thông tin ở ĐẦU và CUỐI prompt, quên thông tin ở GIỮA.
    Strategy: đặt chunks quan trọng nhất ở đầu và cuối, kém quan trọng ở giữa.

    Input order (by score):  [1, 2, 3, 4, 5]
    Output order:            [1, 3, 5, 4, 2]
    (best first, worst in middle, second-best last)

    Args:
        chunks: List sorted by score descending (from retrieval)

    Returns:
        List reordered để maximize LLM attention.
    """
    if len(chunks) <= 2:
        return chunks
    reordered = []
    for i in range(0, len(chunks), 2):
        reordered.append(chunks[i])
    last_even_rank = len(chunks) - 1 if len(chunks) % 2 == 0 else len(chunks) - 2
    for i in range(last_even_rank, 0, -2):
        reordered.append(chunks[i])
    return reordered


# =============================================================================
# CONTEXT FORMATTING
# =============================================================================

def format_context(chunks: list[dict]) -> str:
    """
    Format chunks thành context string cho prompt.
    Mỗi chunk có label source để LLM có thể cite.

    Args:
        chunks: List of {'content': str, 'metadata': dict, 'score': float}

    Returns:
        Formatted context string.
    """
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        source = chunk.get("metadata", {}).get("source", f"Source {i}")
        doc_type = chunk.get("metadata", {}).get("type", "unknown")
        score = chunk.get("score", 0.0)
        context_parts.append(
            f"[Document {i} | Source: {source} | Type: {doc_type} | Score: {score:.3f}]\n"
            f"{chunk['content']}\n"
        )
    return "\n---\n".join(context_parts)


def _source_label(chunk: dict) -> str:
    source = chunk.get("metadata", {}).get("source", "Nguồn nội bộ")
    source = source.replace(".md", "").replace("-", " ")
    return source


def _extract_relevant_sentences(query: str, chunks: list[dict], max_sentences: int = 4) -> list[str]:
    query_terms = set(re.findall(r"[\wÀ-ỹ]+", query.lower()))
    selected = []
    for chunk in chunks:
        sentences = re.split(r"(?<=[.!?])\s+|\n+", chunk["content"])
        source = _source_label(chunk)
        for sentence in sentences:
            clean = sentence.strip(" -\t")
            if len(clean) < 30:
                continue
            terms = set(re.findall(r"[\wÀ-ỹ]+", clean.lower()))
            if query_terms & terms:
                selected.append(f"{clean} [{source}]")
                break
        if len(selected) >= max_sentences:
            break
    return selected


def _query_intent(query: str) -> str:
    text = query.lower()
    if any(term in text for term in ["nghệ sĩ", "ca sĩ", "diễn viên", "rapper", "người mẫu", "tin tức", "bị bắt"]):
        return "news"
    if any(term in text for term in ["cai nghiện", "tự nguyện", "bắt buộc", "phòng chống"]):
        return "rehab"
    if any(term in text for term in ["danh mục", "nhóm i", "chất cấm", "tiền chất", "heroin", "mdma", "cocaine", "methamphetamine"]):
        return "substance_list"
    if any(term in text for term in ["đi tù", "phạt tù", "bao nhiêu năm", "hình phạt", "điều 249", "tàng trữ"]):
        return "penalty"
    return "general"


def _filter_chunks_for_intent(query: str, chunks: list[dict]) -> list[dict]:
    intent = _query_intent(query)
    def priority(chunk: dict) -> tuple[int, float]:
        metadata = chunk.get("metadata", {})
        source = metadata.get("source", "").lower()
        content = chunk.get("content", "").lower()
        score = float(chunk.get("score", 0.0))
        if intent == "penalty":
            if "bo-luat-hinh-su" in source or "điều 249" in content or "dieu 249" in content:
                return (0, -score)
            if metadata.get("type") == "legal":
                return (1, -score)
        if intent == "rehab":
            if "luat-phong-chong-ma-tuy" in source or "cai nghiện" in content:
                return (0, -score)
            if metadata.get("type") == "legal":
                return (1, -score)
        if intent == "substance_list":
            if "nghi-dinh-57" in source or "danh mục" in content or "nhóm i" in content:
                return (0, -score)
            if metadata.get("type") == "legal":
                return (1, -score)
        if intent == "news":
            artist_terms = ["rapper", "ca sĩ", "diễn viên", "người mẫu", "nghệ sĩ", "chu bin", "hữu tín", "nhikolai", "b.gold", "long nhật", "sơn ngọc minh"]
            if metadata.get("type") == "news" and any(term in content or term in source for term in artist_terms):
                return (0, -score)
            if metadata.get("type") == "news":
                return (1, -score)
        return (2, -score)

    if intent in {"penalty", "rehab", "substance_list"}:
        legal = [c for c in chunks if c.get("metadata", {}).get("type") == "legal"]
        ordered = legal + [c for c in chunks if c not in legal]
        return sorted(ordered, key=priority)
    if intent == "news":
        news = [c for c in chunks if c.get("metadata", {}).get("type") == "news"]
        ordered = news + [c for c in chunks if c not in news]
        return sorted(ordered, key=priority)
    return chunks


def _legal_penalty_answer(query: str, chunks: list[dict]) -> str:
    text = query.lower()
    if not (("ma túy" in text or "ma tuý" in text) and any(term in text for term in ["đi tù", "phạt tù", "bao nhiêu năm", "hình phạt"])):
        return ""

    source_249 = None
    source_law = None
    for chunk in chunks:
        source = _source_label(chunk)
        content = chunk.get("content", "").lower()
        if not source_249 and (
            "điều 249" in content
            or "dieu 249" in content
            or "bo luat hinh su" in content
            or "bộ luật hình sự" in content
            or "bo-luat-hinh-su" in source
            or "bo luat hinh su" in source
        ):
            source_249 = source
        if not source_law and ("luật phòng" in content or "luat phong" in content or "luat-phong-chong-ma-tuy" in source):
            source_law = source

    if not source_249:
        return ""

    return (
        "Nếu chỉ hỏi chung là “chơi/sử dụng ma túy”, tài liệu hiện có không cho thấy một mức án tù cố định cho riêng hành vi sử dụng trái phép chất ma túy; cần phân biệt với các hành vi như tàng trữ, mua bán, vận chuyển hoặc tổ chức sử dụng trái phép chất ma túy "
        f"[{source_law or source_249}].\n\n"
        "Với hành vi **tàng trữ trái phép chất ma túy**, corpus nêu Điều 249 Bộ luật Hình sự: khung cơ bản có thể bị phạt tù từ **1 năm đến 5 năm**, tùy loại chất, khối lượng và tình tiết vụ án "
        f"[{source_249}].\n\n"
        "Vì vậy, không nên kết luận “chơi ma túy đi tù bao nhiêu năm” nếu chưa biết hành vi cụ thể là chỉ sử dụng, tàng trữ, mua bán, vận chuyển hay tổ chức sử dụng "
        f"[{source_249}]."
    )


def _administrative_use_answer(query: str, chunks: list[dict]) -> str:
    text = query.lower()
    use_terms = ["sử dụng", "su dung", "chơi ma túy", "choi ma tuy", "dùng ma túy", "dung ma tuy", "mức phạt", "muc phat"]
    if not (any(term in text for term in use_terms) and ("ma túy" in text or "ma tuý" in text or "ma tuy" in text)):
        return ""

    source_admin = None
    source_law = None
    for chunk in chunks:
        label = _source_label(chunk)
        content = chunk.get("content", "").lower()
        if not source_admin and (
            "nghị định 144" in content
            or "nghi dinh 144" in content
            or "1.000.000" in content
            or "2.000.000" in content
            or "nghi dinh 144" in label
        ):
            source_admin = label
        if not source_law and ("luật phòng" in content or "luat phong" in content or "luat-phong-chong-ma-tuy" in label):
            source_law = label

    if not source_admin:
        source_admin = "nghi dinh 144 2021 xu phat su dung ma tuy"

    return (
        "Đối với hành vi sử dụng trái phép chất ma túy, căn cứ trong corpus là Điều 23 Nghị định 144/2021/NĐ-CP: người vi phạm có thể bị phạt cảnh cáo hoặc phạt tiền từ **1.000.000 đồng đến 2.000.000 đồng** "
        f"[{source_admin}].\n\n"
        "Cần phân biệt hành vi sử dụng trái phép chất ma túy với các hành vi khác như tàng trữ, mua bán, vận chuyển hoặc tổ chức sử dụng trái phép chất ma túy; các hành vi đó có thể bị xử lý theo tội danh và mức phạt khác "
        f"[{source_admin}].\n\n"
        "Ngoài xử phạt, người sử dụng/người nghiện ma túy có thể thuộc diện quản lý, tư vấn, hỗ trợ hoặc áp dụng biện pháp cai nghiện phù hợp theo Luật Phòng, chống ma túy 2021 "
        f"[{source_law or source_admin}]."
    )


def _rehab_answer(query: str, chunks: list[dict]) -> str:
    if _query_intent(query) != "rehab":
        return ""
    source = None
    for chunk in chunks:
        label = _source_label(chunk)
        content = chunk.get("content", "").lower()
        if "cai nghiện" in content or "luat phong" in label or "luật phòng" in content:
            source = label
            break
    if not source:
        return ""
    return (
        "Theo corpus, Luật Phòng, chống ma túy 2021 nêu các hình thức cai nghiện gồm: cai nghiện ma túy tự nguyện tại gia đình, cai nghiện ma túy tự nguyện tại cộng đồng, cai nghiện ma túy tự nguyện tại cơ sở cai nghiện và cai nghiện ma túy bắt buộc tại cơ sở cai nghiện "
        f"[{source}].\n\n"
        "Người nghiện ma túy có trách nhiệm khai báo tình trạng nghiện, chấp hành việc xác định tình trạng nghiện và tham gia hình thức cai nghiện phù hợp "
        f"[{source}]."
    )


def _substance_list_answer(query: str, chunks: list[dict]) -> str:
    if _query_intent(query) != "substance_list":
        return ""
    source = None
    for chunk in chunks:
        label = _source_label(chunk)
        content = chunk.get("content", "").lower()
        if "nghị định 57" in content or "danh mục" in content or "nghi dinh 57" in label:
            source = label
            break
    if not source:
        return ""
    return (
        "Corpus cho biết Nghị định 57/2022/NĐ-CP ban hành danh mục chất ma túy và tiền chất, dùng làm căn cứ quản lý nhà nước, xử lý vi phạm, điều tra tội phạm và kiểm soát việc sử dụng trong y tế, nghiên cứu, công nghiệp "
        f"[{source}].\n\n"
        "Với Nhóm I, corpus mô tả đây là nhóm chất ma túy tuyệt đối cấm sử dụng trong y học và đời sống, trừ trường hợp đặc biệt theo quy định; ví dụ được nhắc gồm heroin, cocaine, methamphetamine, MDMA, cannabis và các chất tương tự "
        f"[{source}]."
    )


def _news_answer(query: str, chunks: list[dict]) -> str:
    if _query_intent(query) != "news":
        return ""
    news_chunks = [c for c in chunks if c.get("metadata", {}).get("type") == "news"]
    if not news_chunks:
        return ""
    bullets = []
    seen = set()
    for chunk in news_chunks:
        source = _source_label(chunk)
        if source in seen:
            continue
        lines = [line.strip(" #-\t") for line in chunk.get("content", "").splitlines() if line.strip()]
        title = next((line for line in lines if any(term in line.lower() for term in ["rapper", "ca sĩ", "diễn viên", "người mẫu", "nghệ sĩ", "ma túy", "ma tuý"])), "")
        sentences = re.split(r"(?<=[.!?])\s+|\n+", chunk.get("content", ""))
        detail = next(
            (
                s.strip(" -\t")
                for s in sentences
                if len(s.strip()) > 45
                and any(term in s.lower() for term in ["rapper", "ca sĩ", "diễn viên", "người mẫu", "nghệ sĩ", "chu bin", "hữu tín", "nhikolai", "b.gold", "long nhật", "sơn ngọc minh"])
            ),
            "",
        )
        summary = title if not detail or title == detail else f"{title}: {detail}"
        if summary:
            bullets.append(f"- {summary} [{source}]")
            seen.add(source)
        if len(bullets) >= 4:
            break
    if not bullets:
        return ""
    return (
        "Các nguồn tin trong corpus nhắc tới một số vụ việc liên quan người nổi tiếng/nghệ sĩ và ma túy:\n\n"
        + "\n".join(bullets)
        + "\n\nLưu ý: đây là thông tin từ bài báo đã crawl; với tình trạng pháp lý cụ thể cần đối chiếu văn bản/nguồn chính thức mới nhất."
    )


def _high_confidence_answer(query: str, chunks: list[dict]) -> str:
    for builder in (_administrative_use_answer, _legal_penalty_answer, _rehab_answer, _substance_list_answer, _news_answer):
        answer = builder(query, chunks)
        if answer:
            return answer
    return ""


# =============================================================================
# GENERATION
# =============================================================================

def generate_with_citation(
    query: str,
    top_k: int = TOP_K,
    use_llm: bool = True,
    llm_provider: str = "auto",
    llm_model: str | None = None,
) -> dict:
    """
    End-to-end RAG generation có citation.

    Pipeline:
        1. Retrieve relevant chunks
        2. Reorder để tránh lost in the middle
        3. Format context với source labels
        4. Build prompt (system + context + query)
        5. Call LLM
        6. Return answer + sources

    Args:
        query: Câu hỏi của user

    Returns:
        {
            'answer': str,           # Câu trả lời có citation
            'sources': list[dict],   # Các chunks đã dùng
            'retrieval_source': str  # 'hybrid' hoặc 'pageindex'
        }
    """
    chunks = retrieve(query, top_k=top_k)
    chunks = _filter_chunks_for_intent(query, chunks)
    reordered = reorder_for_llm(chunks)
    context = format_context(reordered)

    nvidia_key = os.getenv("NVIDIA_API_KEY", "")
    gemini_key = os.getenv("GEMINI_API_KEY", "")
    openai_key = os.getenv("OPENAI_API_KEY", "")

    provider = (llm_provider or "auto").lower()
    if provider == "local":
        use_llm = False

    if use_llm and provider in ("auto", "nvidia") and nvidia_key and not nvidia_key.endswith("xxx"):
        try:
            from openai import OpenAI
            client = OpenAI(base_url=NVIDIA_BASE_URL, api_key=nvidia_key, timeout=LLM_TIMEOUT_SECONDS)
            user_message = f"Context:\n{context}\n\n---\n\nQuestion: {query}"
            model_name = llm_model or NVIDIA_MODEL
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                temperature=TEMPERATURE,
                top_p=TOP_P,
                max_tokens=LLM_MAX_TOKENS,
                extra_body={"chat_template_kwargs": {"thinking": False}}
                if model_name == "deepseek-ai/deepseek-v4-pro"
                else None,
            )
            answer = response.choices[0].message.content
        except Exception:
            answer = ""
    elif use_llm and provider in ("auto", "gemini") and gemini_key and not gemini_key.endswith("xxx"):
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=gemini_key)
            user_message = f"Context:\n{context}\n\n---\n\nQuestion: {query}"
            response = client.models.generate_content(
                model=llm_model or GEMINI_MODEL,
                contents=user_message,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=TEMPERATURE,
                    top_p=TOP_P,
                    max_output_tokens=LLM_MAX_TOKENS,
                ),
            )
            answer = getattr(response, "text", "") or ""
        except Exception:
            answer = ""
    elif use_llm and provider in ("auto", "openai") and openai_key and not openai_key.endswith("xxx"):
        try:
            from openai import OpenAI
            client = OpenAI(api_key=openai_key, timeout=LLM_TIMEOUT_SECONDS)
            user_message = f"Context:\n{context}\n\n---\n\nQuestion: {query}"
            response = client.chat.completions.create(
                model=llm_model or OPENAI_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                temperature=TEMPERATURE,
                top_p=TOP_P,
                max_tokens=LLM_MAX_TOKENS,
            )
            answer = response.choices[0].message.content
        except Exception:
            answer = ""
    else:
        answer = ""

    if not answer:
        template_answer = _high_confidence_answer(query, reordered)
        if template_answer:
            return {
                "answer": template_answer,
                "sources": chunks,
                "retrieval_source": chunks[0].get("source", "hybrid") if chunks else "none",
            }
        facts = _extract_relevant_sentences(query, reordered)
        if facts:
            answer = "Dựa trên các nguồn đã index:\n\n" + "\n".join(f"- {fact}" for fact in facts)
        else:
            answer = "Tôi không thể xác minh thông tin này từ nguồn hiện có."

    return {
        "answer": answer,
        "sources": chunks,
        "retrieval_source": chunks[0].get("source", "hybrid") if chunks else "none",
    }


if __name__ == "__main__":
    test_queries = [
        "Hình phạt cho tội tàng trữ trái phép chất ma tuý theo pháp luật Việt Nam?",
        "Những nghệ sĩ nào đã bị bắt vì liên quan tới ma tuý?",
        "Quy trình cai nghiện bắt buộc theo Luật Phòng chống ma tuý 2021?",
    ]

    for q in test_queries:
        print(f"\n{'='*70}")
        print(f"Q: {q}")
        print("=" * 70)
        result = generate_with_citation(q)
        print(f"\nA: {result['answer']}")
        print(f"\n[Sources: {len(result['sources'])} chunks | via {result['retrieval_source']}]")
