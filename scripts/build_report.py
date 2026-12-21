"""Build REPORT.pdf from REPORT.md.

    pip install markdown
    python3 scripts/build_report.py

Needs a Chrome or Chromium binary to print the page. Set the CHROME environment
variable if it is not found automatically. Without one, REPORT.html is left in
place: open it in any browser and print it to PDF.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys

import markdown

ROOT = pathlib.Path(__file__).resolve().parent.parent

CSS = """
@page { size: A4; margin: 18mm 17mm; }
body { font-family: system-ui, -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;
       font-size: 10.5pt; line-height: 1.45; color: #191919; }
h1 { font-size: 20pt; margin: 0 0 10pt; }
h2 { font-size: 14pt; margin: 20pt 0 6pt; break-after: avoid; }
h3 { font-size: 11.5pt; margin: 14pt 0 4pt; break-after: avoid; }
p, li { orphans: 3; widows: 3; }
img { max-width: 100%; display: block; margin: 8pt auto; break-inside: avoid; }
table { border-collapse: collapse; margin: 8pt 0; font-size: 9.5pt; break-inside: avoid; }
th, td { border: 1px solid #c2c2c2; padding: 3pt 6pt; text-align: left; vertical-align: top; }
th { background: #f3f3f3; }
code { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 9pt;
       background: #f3f3f3; padding: 0 2pt; border-radius: 2pt; }
pre { background: #f3f3f3; padding: 6pt 8pt; border-radius: 3pt; break-inside: avoid;
      white-space: pre-wrap; }
pre code { background: none; padding: 0; }
blockquote { margin: 8pt 0; padding: 2pt 12pt; border-left: 3px solid #c2c2c2; color: #444; }
a { color: #1757ac; text-decoration: none; }
"""


def find_chrome() -> str | None:
    candidates = [
        os.environ.get("CHROME"),
        *(shutil.which(name) for name in ("chromium", "chromium-browser", "google-chrome", "chrome")),
        "/opt/pw-browsers/chromium",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ]
    return next((c for c in candidates if c and os.path.exists(c)), None)


def main() -> int:
    text = (ROOT / "REPORT.md").read_text()
    body = markdown.markdown(text, extensions=["tables", "fenced_code"])
    title = text.splitlines()[0].lstrip("# ").strip()
    html = ROOT / "REPORT.html"
    html.write_text(
        f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{title}</title>'
        f"<style>{CSS}</style></head><body>{body}</body></html>"
    )
    chrome = find_chrome()
    if chrome is None:
        print(f"No Chrome found. Open {html} in a browser and print it to PDF.")
        return 1
    pdf = ROOT / "REPORT.pdf"
    subprocess.run(
        [chrome, "--headless", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
         f"--print-to-pdf={pdf}", html.as_uri()],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    html.unlink()
    print(f"wrote {pdf}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
