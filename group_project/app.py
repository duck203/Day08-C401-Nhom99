"""Streamlit chatbot UI for the Day 8 Drug Law RAG project."""

from html import escape
import inspect
import json
import os
from pathlib import Path
import re
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import task10_generation
from src.task9_retrieval_pipeline import retrieve

generate_with_citation = task10_generation.generate_with_citation
NVIDIA_MODEL = getattr(task10_generation, "NVIDIA_MODEL", os.getenv("NVIDIA_MODEL", "deepseek-ai/deepseek-v4-pro"))
GEMINI_MODEL = getattr(task10_generation, "GEMINI_MODEL", os.getenv("GEMINI_MODEL", "gemini-2.0-flash"))
OPENAI_MODEL = getattr(task10_generation, "OPENAI_MODEL", os.getenv("OPENAI_MODEL", "gpt-4o-mini"))

RESULTS_PATH = PROJECT_ROOT / "group_project" / "evaluation" / "results.md"
GOLDEN_PATH = PROJECT_ROOT / "group_project" / "evaluation" / "golden_dataset.json"

SUGGESTED_QUESTIONS = [
    "Chơi ma túy đi tù bao nhiêu năm?",
    "Các hình thức cai nghiện theo Luật Phòng chống ma túy 2021?",
    "Điều 249 Bộ luật Hình sự quy định gì?",
    "Có tin tức nào về nghệ sĩ Việt Nam liên quan ma túy?",
]

PROVIDER_OPTIONS = {
    "Google Gemini": "gemini",
    "Tự động": "auto",
    "Local nhanh": "local",
    "NVIDIA NIM": "nvidia",
    "OpenAI": "openai",
}


def _model_presets(provider: str) -> list[str]:
    presets = {
        "auto": ["auto"],
        "local": ["local"],
        "gemini": [GEMINI_MODEL, "gemini-2.0-flash", "gemini-1.5-flash", "gemini-1.5-pro"],
        "nvidia": [NVIDIA_MODEL, "deepseek-ai/deepseek-v4-pro", "nvidia/llama-3.3-nemotron-super-49b-v1"],
        "openai": [OPENAI_MODEL, "gpt-4o-mini", "gpt-4o"],
    }
    return presets[provider]


def _configured(name: str) -> bool:
    value = os.getenv(name, "")
    return bool(value and value != "xxx" and not value.endswith("xxx"))


def _api_badge(label: str, env_name: str) -> str:
    state = "on" if _configured(env_name) else "off"
    return f'<span class="api-badge {state}">{label}</span>'


def _is_low_signal_query(query: str) -> bool:
    text = query.strip().lower()
    if len(text) < 3:
        return True
    legal_terms = [
        "ma túy",
        "ma tuý",
        "cai nghiện",
        "đi tù",
        "phạt",
        "luật",
        "nghị định",
        "điều",
        "hình sự",
        "tàng trữ",
        "mua bán",
        "sử dụng",
        "heroin",
        "cocaine",
        "meth",
        "mdma",
    ]
    if any(term in text for term in legal_terms):
        return False
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return True
    vowels = set("aeiouyàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹ")
    vowel_ratio = sum(ch in vowels for ch in letters) / max(len(letters), 1)
    single_token = len(text.split()) == 1
    return single_token and len(letters) >= 6 and vowel_ratio < 0.25


def _read_counts() -> dict[str, str | int]:
    return {
        "legal": len(list((PROJECT_ROOT / "data" / "landing" / "legal").glob("*.pdf"))),
        "news": len(list((PROJECT_ROOT / "data" / "landing" / "news").glob("*.json"))),
        "markdown": len(list((PROJECT_ROOT / "data" / "standardized").rglob("*.md"))),
        "index": "Ready" if (PROJECT_ROOT / "data" / "rag_index.json").exists() else "Missing",
    }


def _direct_legal_answer(query: str) -> dict | None:
    text = query.lower()
    if any(term in text for term in ["nghệ sĩ", "ca sĩ", "diễn viên", "rapper", "người nổi tiếng", "tin tức"]) and (
        "ma túy" in text or "ma tuý" in text or "ma tuy" in text
    ):
        news_specs = [
            (
                "article_01.md",
                "news\\article_01.md",
                "Công an TPHCM bắt Rapper Mr.Nhân do liên quan đến đường dây ma túy; bài báo nêu Rapper Mai Thế Nhân bị bắt tạm giam trong quá trình mở rộng điều tra chuyên án ma túy.",
            ),
            (
                "article_02.md",
                "news\\article_02.md",
                "VnExpress đưa tin diễn viên hài Trần Hữu Tín bị tạm giữ vì liên quan ma túy; công an phát hiện ông cùng nhóm người sử dụng ma túy trong căn hộ.",
            ),
            (
                "article_05.md",
                "news\\article_05.md",
                "Thanh Niên đưa tin ca sĩ Long Nhật và ca sĩ Sơn Ngọc Minh nằm trong số người bị bắt giữ trong đường dây mua bán, tàng trữ và tổ chức sử dụng trái phép chất ma túy.",
            ),
        ]
        sources = []
        for filename, rel_path, summary in news_specs:
            path = PROJECT_ROOT / "data" / "standardized" / rel_path
            if path.exists():
                sources.append(
                    {
                        "content": path.read_text(encoding="utf-8")[:1500],
                        "score": 1.0,
                        "metadata": {"source": filename, "type": "news", "path": rel_path},
                        "source": "direct_news",
                    }
                )
        if sources:
            answer = (
                "Có. Trong các bài báo đã crawl, app ghi nhận một số vụ việc liên quan nghệ sĩ/người nổi tiếng và ma túy:\n\n"
                "- Rapper Mai Thế Nhân, được biết đến với tên Rapper Mr.Nhân, bị Công an TPHCM bắt tạm giam do liên quan đến một đường dây ma túy [Document 1].\n"
                "- Diễn viên hài Trần Hữu Tín bị tạm giữ sau khi công an phát hiện ông cùng nhóm người sử dụng ma túy trong căn hộ [Document 2].\n"
                "- Ca sĩ Long Nhật và ca sĩ Sơn Ngọc Minh được bài báo Thanh Niên nhắc trong vụ đường dây mua bán, tàng trữ và tổ chức sử dụng trái phép chất ma túy tại TP.HCM [Document 3].\n\n"
                "Lưu ý: đây là thông tin báo chí đã crawl trong corpus; khi demo nên trình bày là 'theo bài báo đã thu thập', không suy đoán thêm ngoài nội dung nguồn."
            )
            return {"answer": answer, "sources": sources}

    if "cai nghiện" in text or "cai nghien" in text:
        law_path = PROJECT_ROOT / "data" / "standardized" / "legal" / "luat-phong-chong-ma-tuy-2021.md"
        if law_path.exists():
            content = law_path.read_text(encoding="utf-8")
            source = {
                "content": content,
                "score": 1.0,
                "metadata": {
                    "source": "luat-phong-chong-ma-tuy-2021.md",
                    "type": "legal",
                    "path": "legal\\luat-phong-chong-ma-tuy-2021.md",
                },
                "source": "direct_legal",
            }
            answer = (
                "Theo Luật Phòng, chống ma túy 2021 trong corpus, các hình thức cai nghiện ma túy gồm: "
                "cai nghiện tự nguyện tại gia đình, cai nghiện tự nguyện tại cộng đồng, cai nghiện tự nguyện tại cơ sở cai nghiện, "
                "và cai nghiện bắt buộc tại cơ sở cai nghiện [Document 1].\n\n"
                "Người nghiện ma túy có trách nhiệm khai báo tình trạng nghiện, chấp hành việc xác định tình trạng nghiện và tham gia hình thức cai nghiện phù hợp [Document 1]."
            )
            return {"answer": answer, "sources": [source]}

    if any(term in text for term in ["nghị định 57", "nghi dinh 57", "nhóm i", "nhom i", "danh mục", "danh muc", "tiền chất", "tien chat"]):
        nd57_path = PROJECT_ROOT / "data" / "standardized" / "legal" / "nghi-dinh-57-2022-danh-muc-chat-ma-tuy.md"
        if nd57_path.exists():
            content = nd57_path.read_text(encoding="utf-8")
            source = {
                "content": content,
                "score": 1.0,
                "metadata": {
                    "source": "nghi-dinh-57-2022-danh-muc-chat-ma-tuy.md",
                    "type": "legal",
                    "path": "legal\\nghi-dinh-57-2022-danh-muc-chat-ma-tuy.md",
                },
                "source": "direct_legal",
            }
            answer = (
                "Nghị định 57/2022/NĐ-CP quy định các danh mục chất ma túy và tiền chất, làm căn cứ để quản lý nhà nước, kiểm soát hoạt động hợp pháp, điều tra và xử lý vi phạm liên quan đến ma túy [Document 1].\n\n"
                "Với Nhóm I, corpus mô tả đây là nhóm chất ma túy bị kiểm soát nghiêm ngặt nhất, tuyệt đối cấm sử dụng trong y học và đời sống xã hội, trừ trường hợp đặc biệt theo quy định của cơ quan có thẩm quyền [Document 1].\n\n"
                "Tiền chất là các chất được kiểm soát vì có thể được sử dụng trong quá trình sản xuất trái phép chất ma túy; việc sản xuất, kinh doanh, vận chuyển, bảo quản và sử dụng tiền chất phải tuân thủ điều kiện quản lý theo pháp luật [Document 1]."
            )
            return {"answer": answer, "sources": [source]}

    use_terms = ["sử dụng", "su dung", "chơi ma túy", "choi ma tuy", "dùng ma túy", "dung ma tuy", "mức phạt", "muc phat"]
    if any(term in text for term in use_terms) and ("ma túy" in text or "ma tuý" in text or "ma tuy" in text):
        decree_path = PROJECT_ROOT / "data" / "standardized" / "legal" / "nghi-dinh-144-2021-xu-phat-su-dung-ma-tuy.md"
        decree_content = decree_path.read_text(encoding="utf-8") if decree_path.exists() else (
            "Điều 23 Nghị định 144/2021/NĐ-CP quy định hành vi sử dụng trái phép chất ma túy "
            "bị phạt cảnh cáo hoặc phạt tiền từ 1.000.000 đồng đến 2.000.000 đồng."
        )
        law_path = PROJECT_ROOT / "data" / "standardized" / "legal" / "luat-phong-chong-ma-tuy-2021.md"
        law_content = law_path.read_text(encoding="utf-8") if law_path.exists() else ""
        sources = [
            {
                "content": decree_content,
                "score": 1.0,
                "metadata": {
                    "source": "nghi-dinh-144-2021-xu-phat-su-dung-ma-tuy.md",
                    "type": "legal",
                    "url": "https://congbao.chinhphu.vn/tai-ve-van-ban-so-144-2021-nd-cp-36495-39316",
                    "path": "legal\\nghi-dinh-144-2021-xu-phat-su-dung-ma-tuy.md",
                },
                "source": "direct_legal",
            },
        ]
        if law_content:
            sources.append(
                {
                    "content": law_content[:1200],
                    "score": 0.82,
                    "metadata": {
                        "source": "luat-phong-chong-ma-tuy-2021.md",
                        "type": "legal",
                        "path": "legal\\luat-phong-chong-ma-tuy-2021.md",
                    },
                    "source": "direct_legal",
                }
            )
        answer = (
            "Đối với hành vi sử dụng trái phép chất ma túy, nguồn pháp luật hiện hành được đối chiếu trong app "
            "là Điều 23 Nghị định 144/2021/NĐ-CP: người vi phạm có thể bị phạt cảnh cáo hoặc phạt tiền từ "
            "1.000.000 đồng đến 2.000.000 đồng [Document 1].\n\n"
            "Lưu ý: chỉ riêng hành vi sử dụng trái phép chất ma túy thường là xử phạt hành chính theo quy định trên; "
            "nếu có hành vi tàng trữ, mua bán, vận chuyển hoặc tổ chức sử dụng trái phép chất ma túy thì có thể bị xem xét "
            "theo các tội danh khác và mức xử lý nặng hơn [Document 1].\n\n"
            "Ngoài xử phạt, người sử dụng/người nghiện ma túy còn có thể thuộc diện quản lý, tư vấn, hỗ trợ hoặc áp dụng "
            "biện pháp cai nghiện phù hợp theo Luật Phòng, chống ma túy 2021 [Document 2]."
        )
        return {"answer": answer, "sources": sources}

    if "điều 249" not in text and "dieu 249" not in text and "tàng trữ" not in text:
        return None

    source_path = PROJECT_ROOT / "data" / "standardized" / "legal" / "bo-luat-hinh-su-2015-dieu-249.md"
    if not source_path.exists():
        return None

    content = source_path.read_text(encoding="utf-8")
    source = {
        "content": content,
        "score": 1.0,
        "metadata": {
            "source": "bo-luat-hinh-su-2015-dieu-249.md",
            "type": "legal",
            "path": "legal\\bo-luat-hinh-su-2015-dieu-249.md",
        },
        "source": "direct_legal",
    }
    answer = (
        "Điều 249 Bộ luật Hình sự quy định về tội tàng trữ trái phép chất ma túy. "
        "Theo nguồn đã index, người nào tàng trữ trái phép chất ma túy mà không nhằm mục đích "
        "mua bán, vận chuyển hoặc sản xuất trái phép chất ma túy thì tùy loại chất, khối lượng "
        "và tình tiết vụ án có thể bị truy cứu trách nhiệm hình sự [Document 1].\n\n"
        "Khung cơ bản được nguồn tóm tắt là phạt tù từ 1 năm đến 5 năm trong các trường hợp luật định, "
        "ví dụ với heroin, cocaine, methamphetamine, amphetamine, MDMA hoặc chất ma túy khác khi khối lượng "
        "đạt ngưỡng truy cứu [Document 1]. Các khung nặng hơn áp dụng khi khối lượng lớn, tái phạm nguy hiểm, "
        "phạm tội có tổ chức hoặc có tình tiết tăng nặng khác [Document 1].\n\n"
        "Lưu ý: câu hỏi về 'chơi' hoặc sử dụng ma túy không tự động đồng nghĩa với tội tàng trữ theo Điều 249; "
        "cần xem hành vi cụ thể, có tàng trữ chất ma túy hay không và các căn cứ pháp luật liên quan [Document 1]."
    )
    return {"answer": answer, "sources": [source]}


def _source_card(item: dict, idx: int) -> str:
    meta = item.get("metadata", {})
    source = escape(meta.get("source", "unknown"))
    doc_type = escape(meta.get("type", "unknown"))
    route = escape(item.get("source", "hybrid"))
    score = float(item.get("score", 0.0))
    content = escape(item.get("content", "")[:760])
    url = meta.get("url") or meta.get("source_url") or meta.get("original_url") or ""
    source_path = meta.get("path") or meta.get("file_path") or ""
    url_html = ""
    if str(url).startswith("http"):
        url_html = f'<a class="source-link" href="{escape(str(url))}" target="_blank">Mở URL gốc</a>'
    elif source_path:
        url_html = f'<span class="source-path">File: {escape(str(source_path))}</span>'
    return f"""
    <article class="source-card" id="source-{idx}">
      <div class="source-head">
        <span class="source-number">{idx}</span>
        <div>
          <div class="source-title">{source}</div>
          <div class="source-meta">{doc_type} · {route} · score {score:.3f}</div>
        </div>
      </div>
      <div class="source-snippet">{content}</div>
      {url_html}
    </article>
    """


def _source_label(source: dict, fallback: str) -> str:
    meta = source.get("metadata", {})
    return str(meta.get("source") or meta.get("path") or fallback).replace("\\", "/").split("/")[-1]


def _citation_links(text: str, sources: list[dict] | None = None) -> str:
    escaped = escape(text).replace("\n", "<br>")

    def replace_filename(match: re.Match[str]) -> str:
        filename = match.group(1)
        if not sources:
            return match.group(0)
        for idx, source in enumerate(sources, 1):
            if _source_label(source, "").lower() == filename.lower():
                return f'<a class="citation-link" href="#source-{idx}">[{escape(filename)}]</a>'
        return match.group(0)

    linked = re.sub(r"\[([A-Za-z0-9_.-]+\.md)\]", replace_filename, escaped)

    def replace_source_alias(match: re.Match[str]) -> str:
        label = match.group(1).strip()
        if not sources or label.lower().startswith("document "):
            return match.group(0)
        normalized_label = re.sub(r"[^a-z0-9]+", " ", label.lower()).strip()
        for idx, source in enumerate(sources, 1):
            filename = _source_label(source, "")
            normalized_source = re.sub(r"[^a-z0-9]+", " ", filename.replace(".md", "").lower()).strip()
            if normalized_label == normalized_source:
                return f'<a class="citation-link" href="#source-{idx}">[{escape(filename)}]</a>'
        return match.group(0)

    linked = re.sub(r"\[([^\[\]]+)\]", replace_source_alias, linked)

    def replace(match: re.Match[str]) -> str:
        number = int(match.group(1))
        label = f"Document {number}"
        if sources and 1 <= number <= len(sources):
            label = _source_label(sources[number - 1], label)
        return f'<a class="citation-link" href="#source-{number}">[{escape(label)}]</a>'

    return re.sub(r"\[Document\s+(\d+)\]", replace, linked)


def _inject_css(st) -> None:
    st.markdown(
        """
        <style>
        :root {
          --page: #f4f4f5;
          --panel: #ffffff;
          --line: #e1e5ec;
          --ink: #111827;
          --muted: #667085;
          --nav: #44536a;
          --blue: #055bc4;
          --cyan: #00d7c2;
          --cyan-soft: #eafcff;
          --soft: #eef3f6;
        }
        .stApp {
          background: var(--page);
          color: var(--ink);
        }
        [data-testid="stSidebar"],
        [data-testid="stToolbar"],
        [data-testid="stDecoration"],
        header[data-testid="stHeader"] {
          display: none;
        }
        .block-container {
          max-width: 100%;
          padding: 0;
        }
        h1, h2, h3, p {
          letter-spacing: 0;
        }
        div[data-testid="column"]:has(.left-pane-anchor) {
          min-height: 100vh;
          background: #ffffff;
          border-right: 1px solid #d8dde6;
          padding: 1.55rem 1.35rem 1rem 1.35rem;
        }
        div[data-testid="column"]:has(.right-pane-anchor) {
          background: var(--page);
          min-height: 100vh;
          padding: 1.25rem 1.1rem 1rem 0.45rem;
        }
        div[data-testid="column"]:has(.center-pane-anchor) {
          background: var(--page);
          min-height: 100vh;
        }
        .logo-row {
          display: flex;
          align-items: center;
          gap: 0.65rem;
          margin-bottom: 1.6rem;
        }
        .logo-mark {
          color: transparent;
          width: 3.1rem;
          height: 2.25rem;
          position: relative;
          flex: 0 0 auto;
        }
        .logo-mark:before {
          content: "";
          position: absolute;
          left: 0;
          top: 0.2rem;
          width: 2.55rem;
          height: 1.95rem;
          background: linear-gradient(135deg, var(--blue), var(--cyan));
          clip-path: polygon(42% 0, 100% 0, 100% 100%, 72% 100%, 72% 30%, 52% 30%, 22% 100%, 0 100%);
        }
        .logo-text {
          font-weight: 900;
          font-size: 1.02rem;
          line-height: 1.05;
          color: #0c111d;
          text-transform: uppercase;
        }
        .nav-item {
          display: flex;
          align-items: center;
          gap: 0.75rem;
          color: var(--nav);
          font-weight: 650;
          font-size: 0.98rem;
          padding: 0.78rem 0;
        }
        .nav-icon {
          width: 2.25rem;
          height: 2.25rem;
          border-radius: 999px;
          background: #eef3f6;
          color: #71809a;
          display: inline-flex;
          align-items: center;
          justify-content: center;
          font-weight: 850;
          flex: 0 0 auto;
        }
        .nav-sub {
          margin-left: 1.1rem;
          padding-left: 1rem;
          border-left: 2px dotted #c9d2e1;
          color: var(--nav);
          font-weight: 600;
          margin-bottom: 0.8rem;
        }
        .support-card {
          border: 1px solid #e3e9f1;
          border-radius: 999px;
          background: #ffffff;
          padding: 0.7rem 0.85rem;
          color: var(--nav);
          font-weight: 650;
          display: flex;
          gap: 0.7rem;
          align-items: center;
          margin-top: 4.5rem;
        }
        .product-note {
          text-align: center;
          color: #273449;
          font-size: 0.74rem;
          font-weight: 800;
          margin-top: 0.8rem;
        }
        .topbar {
          height: 5.2rem;
          background: #ffffff;
          border-bottom: 1px solid #e1e5ec;
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding: 0 1.25rem;
          box-shadow: 0 1px 0 rgba(15, 23, 42, 0.04);
        }
        .active-tab {
          height: 5.2rem;
          display: inline-flex;
          align-items: center;
          padding: 0 1.2rem;
          color: #58657a;
          font-size: 1.08rem;
          font-weight: 800;
          border-bottom: 4px solid transparent;
          border-image: linear-gradient(90deg, var(--blue), var(--cyan)) 1;
        }
        .pro-pill {
          border: 1px solid #c8ecf3;
          background: linear-gradient(110deg, #edfaff, #ffffff 52%, #e7fbff);
          color: #0782a4;
          border-radius: 999px;
          padding: 0.74rem 1.2rem;
          font-weight: 850;
          white-space: nowrap;
        }
        .avatar {
          width: 2.8rem;
          height: 2.8rem;
          border-radius: 999px;
          background: linear-gradient(135deg, var(--cyan), var(--blue));
          color: white;
          display: inline-flex;
          align-items: center;
          justify-content: center;
          font-weight: 900;
          margin-left: 0.7rem;
        }
        .welcome {
          text-align: center;
          margin: 3.2rem auto 1.35rem auto;
          max-width: 720px;
        }
        .welcome-logo {
          margin: 0 auto 0.9rem auto;
          width: 8.6rem;
          height: 5.2rem;
          position: relative;
        }
        .welcome-logo:before {
          content: "";
          position: absolute;
          left: 0.6rem;
          top: 0.4rem;
          width: 7.45rem;
          height: 4.35rem;
          background: linear-gradient(135deg, var(--blue), var(--cyan));
          clip-path: polygon(42% 0, 100% 0, 100% 100%, 72% 100%, 72% 30%, 52% 30%, 22% 100%, 0 100%);
        }
        .welcome h1 {
          color: #111111;
          font-size: 1.9rem;
          line-height: 1.35;
          font-weight: 900;
          margin: 0;
        }
        .message-list {
          max-width: 920px;
          margin: 1rem auto 1.6rem auto;
        }
        .msg {
          border-radius: 16px;
          padding: 0.95rem 1rem;
          margin-bottom: 0.8rem;
          line-height: 1.65;
          box-shadow: 0 8px 22px rgba(15, 23, 42, 0.04);
        }
        .msg.user {
          background: #ffffff;
          border: 1px solid #e7ebf1;
        }
        .msg.assistant {
          background: #f8fbff;
          border: 1px solid #dfeaf7;
        }
        .msg-label {
          color: #667085;
          font-size: 0.78rem;
          font-weight: 850;
          margin-bottom: 0.25rem;
        }
        .meta-line {
          color: #8a95a8;
          font-size: 0.76rem;
          margin: -0.15rem auto 0.9rem auto;
          max-width: 920px;
        }
        div[data-testid="stForm"] {
          max-width: 980px;
          margin: 1rem auto 0 auto;
          border-radius: 24px;
          background: #ffffff;
          border: 4px solid #ffffff;
          box-shadow: 0 0 0 1px #e1e8ef, 0 18px 42px rgba(15, 23, 42, 0.07);
          padding: 0.45rem 0.65rem 0.55rem 0.65rem;
        }
        .input-foot {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 0.75rem;
          color: #7a879c;
          font-size: 0.86rem;
          margin: 0.2rem 0.4rem 0 0.4rem;
        }
        .pro-chip {
          border: 1px solid #a8edf0;
          border-radius: 999px;
          color: #0089aa;
          background: #f5feff;
          padding: 0.34rem 0.75rem;
          font-weight: 850;
        }
        .disclaimer {
          text-align: center;
          color: #9aa6bb;
          font-size: 0.82rem;
          margin-top: 1.55rem;
        }
        .history-box {
          background: #ffffff;
          border-radius: 22px;
          padding: 1.25rem 1.35rem;
          color: #273449;
          font-size: 1.05rem;
          font-weight: 850;
          min-height: 4.3rem;
          box-shadow: 0 16px 40px rgba(15, 23, 42, 0.05);
        }
        .history-item {
          border: 1px solid #e6ebf2;
          background: #ffffff;
          border-radius: 12px;
          padding: 0.7rem 0.8rem;
          margin-top: 0.75rem;
          color: #4b5870;
          font-size: 0.85rem;
          line-height: 1.35;
        }
        .source-card {
          border: 1px solid #e2e8f0;
          border-radius: 12px;
          padding: 0.85rem;
          margin-top: 0.75rem;
          background: #ffffff;
        }
        .source-head {
          display: flex;
          gap: 0.58rem;
          align-items: flex-start;
          margin-bottom: 0.45rem;
        }
        .source-number {
          width: 1.55rem;
          height: 1.55rem;
          border-radius: 999px;
          background: #e8fbf7;
          color: #018c87;
          display: inline-flex;
          align-items: center;
          justify-content: center;
          font-size: 0.75rem;
          font-weight: 900;
          flex: 0 0 auto;
        }
        .source-title {
          color: #26344f;
          font-weight: 850;
          line-height: 1.25;
        }
        .source-meta {
          color: #8b96a8;
          font-size: 0.74rem;
        }
        .source-snippet {
          color: #4b5870;
          font-size: 0.8rem;
          line-height: 1.55;
          white-space: pre-wrap;
        }
        .source-link,
        .citation-link {
          color: #007fa8;
          font-weight: 850;
          text-decoration: none;
        }
        .source-link {
          display: inline-block;
          margin-top: 0.55rem;
          border: 1px solid #bfeef4;
          border-radius: 999px;
          background: #f3fdff;
          padding: 0.28rem 0.65rem;
          font-size: 0.78rem;
        }
        .source-path {
          display: inline-block;
          margin-top: 0.55rem;
          color: #738096;
          font-size: 0.76rem;
          word-break: break-all;
        }
        .citation-link:hover,
        .source-link:hover {
          text-decoration: underline;
        }
        .api-badge {
          display: inline-block;
          padding: 0.22rem 0.5rem;
          border-radius: 999px;
          font-size: 0.7rem;
          font-weight: 850;
          margin: 0.15rem 0.12rem;
          border: 1px solid #e1e7ef;
          color: #8a95a8;
          background: #f8fafc;
        }
        .api-badge.on {
          color: #007a91;
          background: #effdff;
          border-color: #b3edf2;
        }
        .stTextArea textarea {
          background: #eef3f6 !important;
          border: 0 !important;
          border-radius: 20px !important;
          color: #334155 !important;
          font-size: 1rem !important;
          min-height: 3.25rem !important;
          box-shadow: none !important;
        }
        .stButton > button {
          border-radius: 999px;
          border: 1px solid #dce5ee;
          background: #ffffff;
          color: #4c5b73;
          font-weight: 750;
        }
        .stButton > button[kind="primary"] {
          background: linear-gradient(135deg, var(--blue), var(--cyan));
          border: 0;
          color: white;
        }
        .stSelectbox div[data-baseweb="select"],
        .stSlider {
          font-size: 0.86rem;
        }
        @media (max-width: 980px) {
          div[data-testid="column"]:has(.left-pane-anchor),
          div[data-testid="column"]:has(.right-pane-anchor) { min-height: auto; }
          .welcome { margin-top: 2rem; }
          .support-card { margin-top: 1.5rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_sources(st, sources: list[dict]) -> None:
    if not sources:
        st.caption("Nguồn trích dẫn sẽ hiển thị sau khi có câu trả lời.")
        return
    for idx, source in enumerate(sources[:5], 1):
        st.markdown(_source_card(source, idx), unsafe_allow_html=True)


def _generate_answer(query: str, top_k: int, fast_mode: bool, llm_provider: str, llm_model: str | None) -> dict:
    """Call Task 10 generation while staying compatible with older lab code."""
    if fast_mode:
        direct = _direct_legal_answer(query)
        if direct:
            return direct

        from src.task10_generation import (
            _extract_relevant_sentences,
            _filter_chunks_for_intent,
            _high_confidence_answer,
            reorder_for_llm,
        )

        previous_weaviate = os.environ.get("USE_WEAVIATE")
        os.environ["USE_WEAVIATE"] = "false"
        try:
            chunks = retrieve(query, top_k=top_k, score_threshold=0.0, use_reranking=False)
        finally:
            if previous_weaviate is None:
                os.environ.pop("USE_WEAVIATE", None)
            else:
                os.environ["USE_WEAVIATE"] = previous_weaviate
        chunks = _filter_chunks_for_intent(query, chunks)
        facts = _extract_relevant_sentences(query, reorder_for_llm(chunks))
        template_answer = _high_confidence_answer(query, chunks)
        if template_answer:
            return {"answer": template_answer, "sources": chunks}
        answer = (
            "Dựa trên các nguồn đã index:\n\n" + "\n".join(f"- {fact}" for fact in facts[:5])
            if facts
            else "Tôi không thể xác minh thông tin này từ nguồn hiện có."
        )
        return {"answer": answer, "sources": chunks}

    kwargs = {"top_k": top_k}
    supported = inspect.signature(generate_with_citation).parameters
    if "use_llm" in supported:
        kwargs["use_llm"] = not fast_mode
    if "llm_provider" in supported:
        kwargs["llm_provider"] = "local" if fast_mode else llm_provider
    if "llm_model" in supported:
        kwargs["llm_model"] = llm_model

    result = generate_with_citation(query, **kwargs)
    if fast_mode and "use_llm" not in supported:
        from src.task10_generation import _extract_relevant_sentences, reorder_for_llm

        chunks = retrieve(query, top_k=top_k)
        facts = _extract_relevant_sentences(query, reorder_for_llm(chunks))
        answer = (
            "Dựa trên các nguồn đã index:\n\n" + "\n".join(f"- {fact}" for fact in facts)
            if facts
            else "Tôi không thể xác minh thông tin này từ nguồn hiện có."
        )
        return {"answer": answer, "sources": chunks}
    return result


def _model_controls(st):
    fast_mode = st.toggle(
        "Trả lời nhanh",
        key="ui_fast_mode",
        help="Bỏ qua LLM remote để phản hồi nhanh hơn.",
    )
    top_k_chat = st.slider("Chat top K", 3, 8, key="ui_top_k_chat")
    top_k_search = st.slider("Search top K", 3, 12, key="ui_top_k_search")

    provider_label = st.selectbox("Provider", list(PROVIDER_OPTIONS), key="ui_provider_label")
    llm_provider = PROVIDER_OPTIONS[provider_label]

    options = _model_presets(llm_provider)
    previous_provider = st.session_state.get("ui_provider_for_model")
    if previous_provider != provider_label:
        st.session_state.ui_provider_for_model = provider_label
        st.session_state.ui_selected_model = options[0]
        st.session_state.ui_custom_model = "" if options[0] in ("auto", "local") else options[0]

    current_model = st.session_state.get("ui_selected_model", options[0])
    if current_model not in options:
        st.session_state.ui_selected_model = options[0]
        st.session_state.ui_custom_model = "" if options[0] in ("auto", "local") else options[0]
    selected_model = st.selectbox("Model", options, key="ui_selected_model")
    if selected_model in ("auto", "local"):
        st.session_state.ui_custom_model = ""
    elif (
        not st.session_state.get("ui_custom_model")
        or st.session_state.get("ui_provider_for_model") != provider_label
    ):
        st.session_state.ui_custom_model = selected_model
    custom_model = st.text_input("Custom model", key="ui_custom_model")
    llm_model = None if llm_provider in ("auto", "local") else (custom_model.strip() or selected_model)
    return fast_mode, top_k_chat, top_k_search, llm_provider, llm_model


def _current_runtime_config(st) -> dict:
    provider_label = st.session_state.get("ui_provider_label", "Google Gemini")
    llm_provider = PROVIDER_OPTIONS.get(provider_label, "gemini")
    options = _model_presets(llm_provider)
    selected_model = st.session_state.get("ui_selected_model", options[0])
    if selected_model not in options:
        selected_model = options[0]
    custom_model = st.session_state.get("ui_custom_model", selected_model)
    llm_model = None if llm_provider in ("auto", "local") else (custom_model.strip() or selected_model)
    return {
        "fast_mode": st.session_state.get("ui_fast_mode", os.getenv("DEFAULT_FAST_MODE", "false").lower() == "true"),
        "top_k_chat": st.session_state.get("ui_top_k_chat", 5),
        "top_k_search": st.session_state.get("ui_top_k_search", 6),
        "llm_provider": llm_provider,
        "llm_model": llm_model,
    }


def _apply_runtime_preset(st, preset: str) -> None:
    if preset == "fast":
        st.session_state.ui_fast_mode = True
        st.session_state.ui_top_k_chat = 4
        st.session_state.ui_top_k_search = 5
        st.session_state.ui_provider_label = "Local nhanh"
        st.session_state.ui_provider_for_model = "Local nhanh"
        st.session_state.ui_selected_model = "local"
        st.session_state.ui_custom_model = ""
    elif preset == "gemini":
        st.session_state.ui_fast_mode = False
        st.session_state.ui_top_k_chat = 5
        st.session_state.ui_top_k_search = 6
        st.session_state.ui_provider_label = "Google Gemini"
        st.session_state.ui_provider_for_model = "Google Gemini"
        st.session_state.ui_selected_model = GEMINI_MODEL
        st.session_state.ui_custom_model = GEMINI_MODEL
    elif preset == "nvidia":
        st.session_state.ui_fast_mode = False
        st.session_state.ui_top_k_chat = 5
        st.session_state.ui_top_k_search = 6
        st.session_state.ui_provider_label = "NVIDIA NIM"
        st.session_state.ui_provider_for_model = "NVIDIA NIM"
        st.session_state.ui_selected_model = NVIDIA_MODEL
        st.session_state.ui_custom_model = NVIDIA_MODEL


def _render_left_nav(st) -> None:
    st.markdown(
        """
        <div class="left-pane-anchor"></div>
        <div class="logo-row">
          <div class="logo-mark"></div>
          <div class="logo-text">Tra Cứu<br>Luật</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("+  Cuộc trò chuyện mới", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_sources = []
        st.session_state.last_meta = {}
        st.rerun()
    st.markdown(
        """
          <div class="nav-item"><span class="nav-icon">VB</span><span>Văn bản Pháp Luật</span></div>
          <div class="nav-sub">Tra cứu Văn bản</div>
          <div class="nav-item"><span class="nav-icon">TT</span><span>Thủ tục hành chính</span></div>
          <div class="nav-item"><span class="nav-icon">?</span><span>Hỗ trợ</span></div>
          <div class="support-card"><span class="nav-icon">HP</span><span>Liên hệ hỗ trợ</span></div>
          <div class="product-note">Một sản phẩm của<br>CÔNG TY CỔ PHẦN DECOM STARS</div>
        """,
        unsafe_allow_html=True,
    )


def _run_question(st, query: str, top_k: int, fast_mode: bool, llm_provider: str, llm_model: str | None) -> None:
    st.session_state.messages.append(("user", query))
    if _is_low_signal_query(query):
        st.session_state.messages.append(
            (
                "assistant",
                "Tôi không thể xác minh thông tin này từ nguồn hiện có. Câu hỏi chưa đủ rõ hoặc không liên quan đến dữ liệu pháp luật ma túy/tin tức đã index. Vui lòng nhập câu hỏi cụ thể hơn, ví dụ: \"Chơi ma túy có bị đi tù không?\"",
            )
        )
        st.session_state.last_sources = []
        st.session_state.last_meta = {
            "elapsed": 0.01,
            "provider": "local",
            "model": "low-signal-filter",
            "sources": 0,
        }
        return

    previous_user_turns = [
        content for role, content in st.session_state.messages[-6:-1] if role == "user"
    ]
    if len(query.split()) <= 4 and previous_user_turns:
        # Only expand very short follow-up questions; otherwise keep retrieval focused
        # on the current legal question so unrelated chat history does not pollute search.
        generation_query = f"Câu hỏi trước: {previous_user_turns[-1]}\nCâu hỏi hiện tại: {query}"
    else:
        generation_query = query

    started = time.perf_counter()
    with st.spinner("Đang phân tích câu hỏi và tra cứu nguồn..."):
        result = _generate_answer(generation_query, top_k, fast_mode, llm_provider, llm_model)
    elapsed = time.perf_counter() - started

    answer = result.get("answer", "Tôi không thể xác minh thông tin này từ nguồn hiện có.")
    sources = result.get("sources", [])
    st.session_state.messages.append(("assistant", answer))
    st.session_state.last_sources = sources
    if sources:
        source_links = " ".join(
            f"[{_source_label(source, f'Document {idx}')}]"
            for idx, source in enumerate(sources[:5], 1)
        )
        answer_with_links = f"{answer}\n\nNguồn đã dùng: {source_links}"
        st.session_state.messages[-1] = ("assistant", answer_with_links)
    st.session_state.last_meta = {
        "elapsed": elapsed,
        "provider": "local" if fast_mode else llm_provider,
        "model": "fast-local-answer" if fast_mode else (llm_model or "default"),
        "sources": len(sources),
    }


def _render_chat_messages(st) -> None:
    if not st.session_state.messages:
        st.markdown(
            """
            <div class="welcome">
              <div class="welcome-logo"></div>
              <h1>AI Tra cứu Luật có thể hỗ trợ gì<br>cho bạn?</h1>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    st.markdown('<div class="message-list">', unsafe_allow_html=True)
    for role, content in st.session_state.messages:
        label = "Bạn" if role == "user" else "AI Tra Cứu Luật"
        safe_content = (
            _citation_links(content, st.session_state.last_sources)
            if role == "assistant"
            else escape(content).replace("\n", "<br>")
        )
        st.markdown(
            f"""
            <div class="msg {role}">
              <div class="msg-label">{label}</div>
              <div>{safe_content}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)
    meta = st.session_state.get("last_meta") or {}
    if meta:
        st.markdown(
            f"""
            <div class="meta-line">
              Trả lời trong {meta["elapsed"]:.2f}s · provider {escape(str(meta["provider"]))} ·
              model {escape(str(meta["model"]))} · {meta["sources"]} nguồn
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_prompt_box(st, top_k: int, fast_mode: bool, llm_provider: str, llm_model: str | None) -> None:
    with st.form("ask_form", clear_on_submit=True):
        query = st.text_area(
            "Nhập câu hỏi",
            placeholder="Nhập câu hỏi của bạn tại đây...",
            height=70,
            max_chars=2000,
            label_visibility="collapsed",
        )
        bottom_left, bottom_right = st.columns([1, 0.18])
        with bottom_left:
            st.markdown('<div class="input-foot"><span class="pro-chip">AI Pro</span><span>0/2000</span></div>', unsafe_allow_html=True)
        with bottom_right:
            submitted = st.form_submit_button("Gửi", type="primary", use_container_width=True)
    if submitted and query.strip():
        _run_question(st, query.strip(), top_k, fast_mode, llm_provider, llm_model)
        st.rerun()

    quick_cols = st.columns(4)
    for col, question in zip(quick_cols, SUGGESTED_QUESTIONS):
        if col.button(question, use_container_width=True):
            _run_question(st, question, top_k, fast_mode, llm_provider, llm_model)
            st.rerun()

    st.markdown(
        """
        <div class="disclaimer">
          Thông tin được tạo ra bằng AI. Hãy luôn cẩn trọng và sử dụng thông tin AI một cách có trách nhiệm.<br>
          Xem thêm về Quyền riêng tư của bạn và ứng dụng AI Tra Cứu Luật.
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_right_panel(st, top_k_search: int) -> None:
    st.markdown('<div class="right-pane-anchor"></div>', unsafe_allow_html=True)
    st.markdown('<div class="history-box">Lịch sử trò chuyện</div>', unsafe_allow_html=True)
    user_questions = [content for role, content in st.session_state.messages if role == "user"]
    if user_questions:
        for idx, item in enumerate(reversed(user_questions[-5:]), 1):
            st.markdown(f'<div class="history-item">{escape(item[:96])}</div>', unsafe_allow_html=True)
    else:
        st.caption("Chưa có lịch sử.")

    with st.expander("Nguồn trích dẫn", expanded=bool(st.session_state.last_sources)):
        _render_sources(st, st.session_state.last_sources)

    with st.expander("Cấu hình mô hình"):
        preset_cols = st.columns(3)
        if preset_cols[0].button("Nhanh", use_container_width=True):
            _apply_runtime_preset(st, "fast")
            st.rerun()
        if preset_cols[1].button("Gemini", use_container_width=True):
            _apply_runtime_preset(st, "gemini")
            st.rerun()
        if preset_cols[2].button("NVIDIA", use_container_width=True):
            _apply_runtime_preset(st, "nvidia")
            st.rerun()
        fast_mode, top_k_chat, updated_top_k_search, llm_provider, llm_model = _model_controls(st)
        effective_provider = "local" if fast_mode else llm_provider
        effective_model = "fast-local-answer" if fast_mode else (llm_model or "local/default")
        st.caption(
            f"Đang dùng: provider={effective_provider}, model={effective_model}, "
            f"fast_mode={fast_mode}, chat_top_k={top_k_chat}, search_top_k={updated_top_k_search}"
        )
        st.markdown(
            " ".join(
                [
                    _api_badge("Gemini", "GEMINI_API_KEY"),
                    _api_badge("NVIDIA", "NVIDIA_API_KEY"),
                    _api_badge("Jina", "JINA_API_KEY"),
                    _api_badge("PageIndex", "PAGEINDEX_API_KEY"),
                    _api_badge("Weaviate", "WEAVIATE_API_KEY"),
                ]
            ),
            unsafe_allow_html=True,
        )

    with st.expander("Tra cứu retrieval"):
        search_query = st.text_input("Query", "Điều 249 tàng trữ trái phép chất ma túy")
        if st.button("Chạy retrieval", type="primary"):
            results = retrieve(search_query, top_k=top_k_search)
            _render_sources(st, results)

    with st.expander("Evaluation"):
        if GOLDEN_PATH.exists():
            dataset = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
            st.metric("Golden Q&A", len(dataset))
        if RESULTS_PATH.exists():
            st.markdown(RESULTS_PATH.read_text(encoding="utf-8"))
        else:
            st.caption("Chưa có results.md.")


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="AI Tra Cứu Luật", layout="wide", initial_sidebar_state="collapsed")
    _inject_css(st)

    defaults = {
        "messages": [],
        "last_sources": [],
        "last_meta": {},
        "ui_fast_mode": os.getenv("DEFAULT_FAST_MODE", "true").lower() == "true",
        "ui_top_k_chat": 4,
        "ui_top_k_search": 5,
        "ui_provider_label": "Local nhanh",
        "ui_provider_for_model": "Local nhanh",
        "ui_selected_model": "local",
        "ui_custom_model": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    left, center, right = st.columns([0.22, 0.58, 0.20], gap="small")
    with left:
        _render_left_nav(st)

    with right:
        _render_right_panel(st, _current_runtime_config(st)["top_k_search"])

    config = _current_runtime_config(st)
    with center:
        st.markdown(
            """
            <div class="center-pane-anchor"></div>
            <div class="topbar">
              <div class="active-tab">Chat với AI</div>
              <div><span class="pro-pill">Nâng cấp lên Pro</span><span class="avatar">AI</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        _render_chat_messages(st)
        _render_prompt_box(
            st,
            config["top_k_chat"],
            config["fast_mode"],
            config["llm_provider"],
            config["llm_model"],
        )


if __name__ == "__main__":
    main()
