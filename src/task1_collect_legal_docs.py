"""
Task 1 — Thu thập văn bản pháp luật về ma tuý và các chất cấm.

Hướng dẫn:
    1. Tìm tối thiểu 3 văn bản pháp luật (PDF/DOCX) từ các nguồn chính thống.
    2. Tải về và lưu vào data/landing/legal/
    3. Đặt tên file rõ ràng, không dấu, có năm ban hành.

Gợi ý nguồn:
    - https://thuvienphapluat.vn
    - https://vanban.chinhphu.vn
    - https://luatvietnam.vn

Gợi ý văn bản:
    - Luật Phòng, chống ma tuý 2021 (73/2021/QH15)
    - Nghị định 105/2021/NĐ-CP
    - Bộ luật Hình sự 2015 (sửa đổi 2017) - Chương XX
    - Nghị định 57/2022/NĐ-CP về danh mục chất ma tuý
"""

from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data" / "landing" / "legal"

LEGAL_DOCS = {
    "luat-phong-chong-ma-tuy-2021.pdf": "https://congan.sonla.gov.vn/wp-content/uploads/2022/05/1.-Luat-PCMT-2021.pdf",
    "nghi-dinh-105-2021.pdf": "https://congan.sonla.gov.vn/wp-content/uploads/2022/05/2.-ND-105.pdf",
    "nghi-dinh-57-2022-danh-muc-chat-ma-tuy.pdf": "https://congbao.chinhphu.vn/tai-ve-van-ban-so-57-2022-nd-cp-37734-41623?format=pdf",
    "luat-sua-doi-bo-luat-hinh-su-2017.pdf": "https://congbao.chinhphu.vn/tai-ve-van-ban-so-12-2017-qh14-24289-18538?format=pdf",
}


def setup_directory():
    """Tạo thư mục data/landing/legal/ nếu chưa có."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"✓ Thư mục đã sẵn sàng: {DATA_DIR}")


def download_file(url: str, filename: str):
    """Tải một văn bản pháp luật từ URL công khai."""
    import requests

    response = requests.get(url, timeout=60)
    response.raise_for_status()
    filepath = DATA_DIR / filename
    filepath.write_bytes(response.content)
    print(f"✓ Đã tải: {filepath}")
    return filepath


def ensure_legal_documents():
    """Tải các văn bản pháp luật gốc nếu chưa có trong thư mục landing/legal."""
    setup_directory()
    downloaded = []
    for filename, url in LEGAL_DOCS.items():
        path = DATA_DIR / filename
        if path.exists() and path.stat().st_size > 1024:
            print(f"✓ Đã có: {path}")
            downloaded.append(path)
        else:
            downloaded.append(download_file(url, filename))
    return downloaded


# TODO: Tải file PDF/DOCX về DATA_DIR
# Có thể tải thủ công hoặc viết script download nếu có direct link.
#
# Ví dụ nếu có direct link:
#
# import requests
#
# def download_file(url: str, filename: str):
#     response = requests.get(url)
#     filepath = DATA_DIR / filename
#     filepath.write_bytes(response.content)
#     print(f"✓ Đã tải: {filepath}")


if __name__ == "__main__":
    ensure_legal_documents()
