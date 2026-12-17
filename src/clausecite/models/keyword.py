"""A keyword baseline with no model and no cost.

For each category it returns the first sentences that match the category's
regexes, with the page they are on. It sets the floor every model should
clear, and lets the whole pipeline run end to end for free.
"""

from __future__ import annotations

import re

from ..categories import CATEGORIES
from ..prompt import MAX_EXCERPTS, Clause, Excerpt, Prediction
from .base import ModelConfig, Outcome

_SENT = re.compile(r"(?<=[.;])\s+(?=[A-Z(\d])")


def sentences(page: str) -> list[str]:
    flat = re.sub(r"\s*\n\s*", " ", page)
    return [s.strip() for s in _SENT.split(flat) if s.strip()]


class KeywordAdapter:
    def __init__(self, config: ModelConfig):
        self.config = config
        self.patterns = {c.name: [re.compile(k, re.I) for k in c.keywords] for c in CATEGORIES}

    async def extract(self, pages: list[str]) -> Outcome:
        split = [sentences(p) for p in pages]
        clauses = []
        for name, pats in self.patterns.items():
            hits: list[Excerpt] = []
            for page_no, sents in enumerate(split, 1):
                for s in sents:
                    if any(p.search(s) for p in pats):
                        hits.append(Excerpt(quote=" ".join(s.split()[:60]), page=page_no))
                        if len(hits) == MAX_EXCERPTS:
                            break
                if len(hits) == MAX_EXCERPTS:
                    break
            clauses.append(Clause(category=name, present=bool(hits), excerpts=hits))
        return Outcome("ok", prediction=Prediction(clauses=clauses), served_by="keyword")
