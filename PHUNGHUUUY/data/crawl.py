import asyncio
import json
from datetime import datetime
from pathlib import Path

from crawl4ai import AsyncWebCrawler

# Thư mục lưu dữ liệu
OUTPUT_DIR = Path(__file__).parent.parent / "data" / "landing" / "news"


async def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    url = "https://tuoitre.vn/ca-si-long-nhat-va-son-ngoc-minh-mua-ma-tuy-tu-dau-20260522101239371.htm"

    try:
        async with AsyncWebCrawler() as crawler:
            result = await crawler.arun(
                url=url,
                bypass_cache=True
            )

        article = {
            "url": url,
            "title": (
                result.metadata.get("title", "Unknown")
                if getattr(result, "metadata", None)
                else "Unknown"
            ),
            "date_crawled": datetime.now().isoformat(),
            "content_markdown": getattr(result, "markdown", ""),
        }

        filepath = OUTPUT_DIR / "article_02.json"

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(article, f, ensure_ascii=False, indent=2)

        print(f"✅ Saved: {filepath}")
        print(f"📄 Title: {article['title']}")
        print(f"📝 Content length: {len(article['content_markdown'])}")

    except Exception as e:
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    asyncio.run(main())