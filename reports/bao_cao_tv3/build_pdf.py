"""Xuất `BAO_CAO_TV3.md` thành PDF bằng `markdown-it` và Chrome/Edge chạy ẩn (không cần mạng)."""

import os
import shutil
import subprocess
from pathlib import Path

from markdown_it import MarkdownIt

HERE = Path(__file__).resolve().parent


def find_browser() -> str:
    """Tìm trình duyệt Chromium (Chrome/Edge) đa nền tảng trên Linux, macOS và Windows."""
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge"):
        found = shutil.which(name)
        if found:
            return found
    candidates: list[Path] = []
    for env_var in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
        base = os.environ.get(env_var)
        if not base:
            continue
        root = Path(base)
        candidates.extend(
            [
                root / "Google" / "Chrome" / "Application" / "chrome.exe",
                root / "Microsoft" / "Edge" / "Application" / "msedge.exe",
            ]
        )
    for path in candidates:
        if path.is_file():
            return str(path)
    raise FileNotFoundError(
        "Không tìm thấy Chrome/Chromium/Edge để xuất PDF. Hãy cài Chrome hoặc thêm vào PATH."
    )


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
tr, img, pre { break-inside: avoid; }
img { display: block; max-width: 100%; max-height: 120mm; margin: 6pt auto; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 0.9em; }
pre { background: #f4f4f4; padding: 6pt 8pt; white-space: pre-wrap; }
"""


def render_pdf(source_md: Path, output_pdf: Path) -> Path:
    """Dựng HTML tạm cạnh file nguồn (để đường dẫn ảnh đúng), in ra PDF rồi xóa HTML."""
    source_path = source_md.resolve()
    pdf_path = output_pdf.resolve()
    source = source_path.read_text(encoding="utf-8")
    body = MarkdownIt("commonmark").enable("table").render(source)
    html = source_path.parent / "_tam.html"
    browser = find_browser()
    html.write_text(
        f'<!doctype html><html lang="vi"><meta charset="utf-8"><style>{CSS}</style>{body}',
        encoding="utf-8",
    )
    try:
        subprocess.run(
            [
                browser,
                "--headless=new",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path}",
                html.as_uri(),
            ],
            check=True,
            capture_output=True,
            timeout=120,
        )
    finally:
        html.unlink(missing_ok=True)
    return pdf_path


def main() -> None:
    """Xuất `BAO_CAO_TV3.md` sang `BAO_CAO_TV3.pdf` trong cùng thư mục."""
    pdf = render_pdf(HERE / "BAO_CAO_TV3.md", HERE / "BAO_CAO_TV3.pdf")
    print(pdf)


if __name__ == "__main__":
    main()
