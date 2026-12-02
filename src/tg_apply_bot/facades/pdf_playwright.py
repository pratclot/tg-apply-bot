"""PDF rendering facades: Playwright HTML->PDF and external command."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Literal

import markdown
from playwright.async_api import async_playwright

from tg_apply_bot.facades.base import PdfRenderer

_CV_CSS = """
@page { size: A4; margin: 14mm 16mm; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: 9.8pt;
  line-height: 1.44;
  color: #1a1a1a;
}
h1 { font-size: 18pt; margin: 0 0 6pt 0; letter-spacing: 0.4pt; color: #0f172a; }
h2 {
  font-size: 10.8pt;
  text-transform: uppercase;
  letter-spacing: 0.5pt;
  border-bottom: 1px solid #cbd5e1;
  padding-bottom: 2pt;
  margin: 12pt 0 6pt 0;
  color: #0f172a;
}
h3 { font-size: 10pt; margin: 8pt 0 3pt 0; color: #1e293b; }
p { margin: 0 0 5pt 0; }
ul { margin: 3pt 0 7pt 0; padding-left: 15pt; }
li { margin-bottom: 3pt; }
hr { border: none; border-top: 1px solid #e2e8f0; margin: 8pt 0; }
a { color: #2563eb; text-decoration: none; }
"""

_COVER_LETTER_CSS = """
@page { size: A4; margin: 20mm 22mm; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: 10.5pt;
  line-height: 1.55;
  color: #1e293b;
}
h1 { font-size: 16pt; margin: 0 0 4pt 0; color: #0f172a; }
h2 { font-size: 11.5pt; margin: 14pt 0 6pt 0; color: #0f172a; }
p { margin: 0 0 11pt 0; }
ul { margin: 4pt 0 11pt 0; padding-left: 18pt; }
li { margin-bottom: 4pt; }
a { color: #2563eb; text-decoration: none; }
"""


def sanitize_forbidden_text(text: str, forbidden_strings: list[str] | None) -> str:
    """Strip any forbidden strings (e.g. candidate phone number) before PDF rendering."""
    cleaned = text
    for item in forbidden_strings or []:
        if item and item.strip():
            cleaned = cleaned.replace(item.strip(), "")
    return cleaned


def markdown_to_html_document(
    markdown_text: str, doc_type: Literal["cv", "cover_letter"] = "cv"
) -> str:
    body = markdown.markdown(markdown_text, extensions=["extra", "sane_lists"])
    css = _COVER_LETTER_CSS if doc_type == "cover_letter" else _CV_CSS
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<style>{css}</style></head><body>{body}</body></html>"
    )


class PlaywrightHtmlPdfRenderer(PdfRenderer):
    """Renders Markdown -> styled HTML -> A4 PDF using Playwright Chromium."""

    async def render_pdf(
        self,
        markdown_text: str,
        output_path: Path,
        doc_type: Literal["cv", "cover_letter"],
        forbidden_strings: list[str] | None = None,
    ) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        safe_md = sanitize_forbidden_text(markdown_text, forbidden_strings)
        html = markdown_to_html_document(safe_md, doc_type=doc_type)

        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            try:
                page = await browser.new_page()
                await page.set_content(html, wait_until="load")
                await page.pdf(
                    path=str(output_path),
                    format="A4",
                    print_background=True,
                )
            finally:
                await browser.close()
        return output_path


class CommandPdfRenderer(PdfRenderer):
    """Delegates Markdown->PDF rendering to a user-provided CLI (e.g. pandoc, weasyprint)."""

    def __init__(self, command: str) -> None:
        if not command.strip():
            raise ValueError("facades.pdf_command is required when pdf_renderer is 'command'.")
        self._command = command

    async def render_pdf(
        self,
        markdown_text: str,
        output_path: Path,
        doc_type: Literal["cv", "cover_letter"],
        forbidden_strings: list[str] | None = None,
    ) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        safe_md = sanitize_forbidden_text(markdown_text, forbidden_strings)
        md_path = output_path.with_suffix(".md")
        md_path.write_text(safe_md, encoding="utf-8")

        cmd = self._command.format(input=str(md_path), output=str(output_path), doc_type=doc_type)
        proc = await asyncio.create_subprocess_shell(
            cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        _, stderr = await proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(
                f"pdf_command exited with {proc.returncode}: {stderr.decode('utf-8', 'replace')}"
            )
        return output_path
