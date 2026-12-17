"""The one prompt and output schema every model gets."""

from __future__ import annotations

import json
import re

from pydantic import BaseModel, Field, ValidationError

from .categories import CATEGORIES, NAMES

PROMPT_VERSION = "v1"
MAX_EXCERPTS = 3


def system_prompt() -> str:
    cats = "\n".join(f"- {c.name}: {c.definition}" for c in CATEGORIES)
    return f"""You review commercial contracts for a lawyer. The contract is given page by page, each page inside <page number="N"> tags.

For each category below, decide whether the contract contains language of that kind.
- If it does, set present to true and give up to {MAX_EXCERPTS} excerpts that show it. Copy each excerpt exactly as it appears in the contract: one contiguous passage, at most about 60 words, with no ellipses, no paraphrase and no added words. Give the number of the page the excerpt is on. If it runs across two pages, give the page where it starts.
- If it does not, set present to false and give no excerpts.

Answer every category, once each.

Categories:
{cats}"""


def render_document(pages: list[str]) -> str:
    return "\n".join(f'<page number="{i}">\n{p}\n</page>' for i, p in enumerate(pages, 1))


def user_message(pages: list[str]) -> str:
    return render_document(pages) + "\n\nExtract the clauses for every category, as specified."


SCHEMA: dict = {
    "type": "object",
    "properties": {
        "clauses": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "category": {"type": "string", "enum": list(NAMES)},
                    "present": {"type": "boolean"},
                    "excerpts": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "quote": {"type": "string"},
                                "page": {"type": "integer"},
                            },
                            "required": ["quote", "page"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["category", "present", "excerpts"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["clauses"],
    "additionalProperties": False,
}


class Excerpt(BaseModel):
    quote: str
    page: int


class Clause(BaseModel):
    category: str
    present: bool
    excerpts: list[Excerpt] = Field(default_factory=list)


class Prediction(BaseModel):
    clauses: list[Clause]

    def by_category(self) -> dict[str, Clause]:
        """One clause per known category. A missing category reads as absent;
        a repeated one keeps its first answer; excerpts past the limit are
        dropped, so no model gains from quoting more."""
        out: dict[str, Clause] = {}
        for c in self.clauses:
            if c.category in NAMES and c.category not in out:
                c.excerpts = c.excerpts[:MAX_EXCERPTS] if c.present else []
                out[c.category] = c
        for name in NAMES:
            out.setdefault(name, Clause(category=name, present=False))
        return out


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse(text: str) -> Prediction:
    """Parse a model's JSON answer. Tolerates a Markdown code fence and
    leading prose, for providers without schema-constrained output."""
    s = _FENCE.sub("", text.strip())
    if not s.startswith("{"):
        i = s.find("{")
        s = s[i:] if i != -1 else s
    try:
        return Prediction.model_validate(json.loads(s))
    except (json.JSONDecodeError, ValidationError) as e:
        raise ValueError(f"unparseable answer: {e}") from e
