"""Xuất `BAO_CAO_TV3.md` thành PDF bằng `markdown-it` và Chrome chạy ẩn (không cần mạng)."""

import shutil
import subprocess
from pathlib import Path

from markdown_it import MarkdownIt

HERE = Path(__file__).resolve().parent
CSS = """
@page { size: A4; margin: 18mm 16mm; @bottom-center { content: counter(page); font-size: 9pt; } }
body { font-family: "DejaVu Sans", sans-serif; font-size: 10pt; line-height: 1.45; color: #111; }
h1 { font-size: 17pt; line-height: 1.3; }
h2 { font-size: 13pt; margin-top: 18pt; border-bottom: 1px solid #999; padding-bottom: 2pt; }
h3 { font-size: 11pt; }
h1, h2, h3 { break-after: avoid; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0; font-size: 8.5pt; }
th, td { border: 1px solid #bbb; padding: 3pt 5pt; vertical-align: top; }
th { background: #eee; }
tr, img, pre, table { break-inside: avoid; }
img { display: block; max-width: 100%; max-height: 120mm; margin: 6pt auto; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 0.9em; }
pre {
  background: #f4f4f4; padding: 6pt 8pt;
  white-space: pre-wrap; font-size: 7pt; line-height: 1.4;
}
pre code { font-size: 1em; }
"""


def _find_browser() -> str:
    """Tìm Chrome/Edge/Chromium chạy ẩn tương thích Windows và Linux."""
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ]
    for candidate in candidates:
        if Path(candidate).is_file():
            return candidate
    for name in ("google-chrome", "chromium", "chromium-browser", "msedge"):
        found = shutil.which(name)
        if found:
            return found
    raise FileNotFoundError("Không tìm thấy Chrome/Edge/Chromium để xuất PDF.")


def main() -> None:
    """Dựng HTML tạm cạnh file nguồn (để đường dẫn ảnh đúng), in ra PDF rồi xóa HTML."""
    source = (HERE / "BAO_CAO_TV3.md").read_text(encoding="utf-8")
    body = MarkdownIt("commonmark").enable("table").render(source)
    html = HERE / "_tam.html"
    pdf = HERE / "BAO_CAO_TV3.pdf"
    browser = _find_browser()
    html.write_text(
        f'<!doctype html><html lang="vi"><meta charset="utf-8"><style>{CSS}</style>{body}',
        encoding="utf-8",
    )
    try:
        subprocess.run(
            [browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
             f"--print-to-pdf={pdf}", html.as_uri()],
            check=True,
            capture_output=True,
            timeout=120,
        )
    finally:
        html.unlink()
    print(pdf)


if __name__ == "__main__":
    main()
