"""Per-page text from a PDF."""

from __future__ import annotations

import io
import logging
import re
from pathlib import Path

from pypdf import PdfReader

logging.getLogger("pypdf").setLevel(logging.ERROR)

_SPACES = re.compile(r"[ \t\u00a0]+")
_BLANKS = re.compile(r"\n{3,}")


def clean(page: str) -> str:
    page = page.replace("\r", "\n")
    page = _SPACES.sub(" ", page)
    page = "\n".join(line.strip() for line in page.split("\n"))
    return _BLANKS.sub("\n\n", page).strip()


def pdf_pages(src: str | Path | bytes) -> list[str]:
    """Text of each page. `src` is a path or the PDF's bytes."""
    reader = PdfReader(io.BytesIO(src) if isinstance(src, bytes) else str(src))
    return [clean(p.extract_text() or "") for p in reader.pages]
