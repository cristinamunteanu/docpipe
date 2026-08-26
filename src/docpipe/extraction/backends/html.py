"""HTML extraction backend — strips markup and returns semantic text."""

from __future__ import annotations

from uuid import UUID

from bs4 import BeautifulSoup

from docpipe.models import PageContent

# Tags whose content is never meaningful for LLM extraction.
_NOISE_TAGS = ["script", "style", "nav", "header", "footer", "aside"]


def extract(raw_bytes: bytes, document_id: UUID) -> tuple[list[PageContent], list[str]]:
    """Strip HTML markup and return the semantic text content as a single page.

    Returns ``(pages, warnings)``. HTML documents are treated as one page.
    Warns when no text content is found after stripping.
    """
    html = raw_bytes.decode("utf-8", errors="replace")
    soup = BeautifulSoup(html, "lxml")

    for tag in soup(_NOISE_TAGS):
        tag.decompose()

    text = soup.get_text(separator="\n", strip=True)

    warnings: list[str] = []
    if not text.strip():
        warnings.append("empty_html_content: no text found after stripping markup")

    return [PageContent(page_number=1, text=text)], warnings
