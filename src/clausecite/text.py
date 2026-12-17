"""Text normalization and locating quotes on PDF pages.

PDF text extraction and the CUAD plain-text files differ in whitespace,
hyphenation, ligatures and quote marks. We compare on a "compact" form:
NFKC-normalized, lower-cased, letters and digits only. A quote is located by
searching its compact form in the compact form of the whole document, and the
match is mapped back to the pages it spans.
"""

from __future__ import annotations

import bisect
import re
import unicodedata
from dataclasses import dataclass

_WORD = re.compile(r"[a-z0-9]+")


def compact(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    return "".join(ch for ch in s if ch.isalnum())


def tokens(s: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFKC", s).lower())


def jaccard(a: str, b: str) -> float:
    """Token-set Jaccard similarity, the span match used by CUAD."""
    ta, tb = set(tokens(a)), set(tokens(b))
    if not ta and not tb:
        return 1.0
    return len(ta & tb) / len(ta | tb)


@dataclass
class Match:
    pages: tuple[int, ...]  # 1-based page numbers the match spans
    method: str  # "exact" | "anchors"


class PageIndex:
    """Compact text of a document with page boundaries."""

    def __init__(self, pages: list[str]):
        parts = [compact(p) for p in pages]
        self.starts: list[int] = []
        pos = 0
        for p in parts:
            self.starts.append(pos)
            pos += len(p)
        self.text = "".join(parts)
        self.n_pages = len(pages)

    def pages_of(self, start: int, end: int) -> tuple[int, ...]:
        first = bisect.bisect_right(self.starts, start) - 1
        last = bisect.bisect_right(self.starts, max(start, end - 1)) - 1
        return tuple(range(first + 1, last + 2))

    def find_all(self, quote: str, limit: int = 20) -> list[tuple[int, ...]]:
        """Pages spanned by every exact (compact) occurrence of the quote."""
        q = compact(quote)
        if not q:
            return []
        out, i = [], self.text.find(q)
        while i != -1 and len(out) < limit:
            out.append(self.pages_of(i, i + len(q)))
            i = self.text.find(q, i + 1)
        return out

    def locate(self, quote: str, anchor: int = 32, min_hit: float = 0.6) -> Match | None:
        """Find a quote: exactly if possible, else by fixed-length anchors.

        The anchor fallback handles small extraction differences inside long
        spans. It is used only to align gold labels, never to judge model
        quotes, which must match exactly.
        """
        hits = self.find_all(quote, limit=1)
        if hits:
            return Match(hits[0], "exact")
        q = compact(quote)
        if len(q) < anchor * 2:
            return None
        hits_at: list[tuple[int, int]] = []  # (offset in quote, position in document)
        n = 0
        for off in range(0, len(q) - anchor + 1, anchor):
            n += 1
            i = self.text.find(q[off : off + anchor])
            if i != -1:
                hits_at.append((off, i))
        if n == 0 or not hits_at:
            return None
        # Keep anchors that agree on where the quote starts; a common phrase
        # matched elsewhere in the document is dropped.
        starts = sorted(i - off for off, i in hits_at)
        center = starts[len(starts) // 2]
        agree = [(off, i) for off, i in hits_at if abs((i - off) - center) <= 200]
        if len(agree) / n < min_hit:
            return None
        # Measure each end from the anchor nearest to it, so an insertion or
        # deletion in the middle of the span does not shift the ends.
        first_off, first_i = min(agree)
        last_off, last_i = max(agree)
        start = max(0, first_i - first_off)
        end = min(len(self.text), last_i + (len(q) - last_off))
        return Match(self.pages_of(start, end), "anchors")
