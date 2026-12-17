"""Scoring.

Every (contract, category) pair is one decision. For each model we report:

- Presence F1: did the model say the category is present when CUAD's
  annotators labeled it, ignoring the excerpts.
- Evidence F1: a "present" answer counts as correct only if one of its
  excerpts matches a gold span (token Jaccard >= 0.5, CUAD's own threshold).
- Verbatim rate: share of excerpts found word for word in the contract
  (ignoring case, spacing and punctuation). The rest are paraphrased or
  invented.
- Citation accuracy: share of excerpts that are verbatim *and* on the page
  the model cited. This is checked against the PDF text itself, so it holds
  for every excerpt, including ones the annotators did not label.
- Cost and latency per contract.

A contract the model failed on (error, refusal, truncated or unparseable
answer) counts as "absent" for every category, so failures lower recall
instead of disappearing from the denominator.
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass, field

from .categories import NAMES
from .prompt import Prediction
from .text import PageIndex, jaccard

MATCH = 0.5


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, o: "Counts") -> None:
        self.tp += o.tp
        self.fp += o.fp
        self.fn += o.fn

    @property
    def p(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def r(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        return 2 * self.p * self.r / (self.p + self.r) if self.p + self.r else 0.0


@dataclass
class DocScore:
    presence: Counts = field(default_factory=Counts)
    evidence: Counts = field(default_factory=Counts)
    per_cat: dict[str, Counts] = field(default_factory=dict)
    quotes: int = 0
    verbatim: int = 0
    cited_ok: int = 0


def score_doc(doc: dict, pred: Prediction | None) -> DocScore:
    s = DocScore()
    index = PageIndex(doc["pages"])
    clauses = pred.by_category() if pred else {}
    for cat in NAMES:
        gold = [g["text"] for g in doc["gold"].get(cat, [])]
        c = clauses.get(cat)
        present = bool(c and c.present)
        quotes = [e for e in c.excerpts] if present else []
        # presence
        if gold and present:
            s.presence.tp += 1
        elif present:
            s.presence.fp += 1
        elif gold:
            s.presence.fn += 1
        # evidence
        hit = bool(gold) and any(jaccard(q.quote, g) >= MATCH for q in quotes for g in gold)
        ev = Counts(tp=int(hit), fp=int(present and not hit), fn=int(bool(gold) and not hit))
        s.evidence.add(ev)
        s.per_cat[cat] = ev
        # citations
        for q in quotes:
            s.quotes += 1
            spans = index.find_all(q.quote)
            if spans:
                s.verbatim += 1
                if any(q.page in pages for pages in spans):
                    s.cited_ok += 1
    return s


def _ok_prediction(rec: dict | None) -> Prediction | None:
    if not rec or rec["status"] != "ok" or not rec.get("prediction"):
        return None
    return Prediction.model_validate(rec["prediction"])


def _f1_of(scores: list[DocScore]) -> float:
    c = Counts()
    for s in scores:
        c.add(s.evidence)
    return c.f1


def score_model(docs: list[dict], runs: dict[str, dict], *, boot: int = 1000, seed: int = 0) -> dict:
    per_doc = [score_doc(d, _ok_prediction(runs.get(d["id"]))) for d in docs]
    presence, evidence = Counts(), Counts()
    per_cat = {c: Counts() for c in NAMES}
    quotes = verbatim = cited = 0
    for s in per_doc:
        presence.add(s.presence)
        evidence.add(s.evidence)
        for c in NAMES:
            per_cat[c].add(s.per_cat[c])
        quotes += s.quotes
        verbatim += s.verbatim
        cited += s.cited_ok

    rng = random.Random(seed)
    samples = sorted(_f1_of([per_doc[rng.randrange(len(per_doc))] for _ in per_doc]) for _ in range(boot)) if per_doc else []
    ci = (samples[int(0.025 * boot)], samples[int(0.975 * boot) - 1]) if samples else (0.0, 0.0)

    recs = [runs[d["id"]] for d in docs if d["id"] in runs]
    statuses: dict[str, int] = {}
    for r in recs:
        statuses[r["status"]] = statuses.get(r["status"], 0) + 1
    costs = [r["cost_usd"] for r in recs if r.get("cost_usd") is not None]
    lat = sorted(r["latency_s"] for r in recs)
    return {
        "docs": len(docs),
        "answered": statuses.get("ok", 0),
        "missing": len(docs) - len(recs),
        "statuses": statuses,
        "fallback_answers": sum(1 for r in recs if r.get("fallback")),
        "presence": {"p": presence.p, "r": presence.r, "f1": presence.f1},
        "evidence": {"p": evidence.p, "r": evidence.r, "f1": evidence.f1, "ci95": list(ci)},
        "per_category_f1": {c: per_cat[c].f1 for c in NAMES},
        "per_category_support": {c: per_cat[c].tp + per_cat[c].fn for c in NAMES},
        "quotes": quotes,
        "verbatim_rate": verbatim / quotes if quotes else None,
        "citation_accuracy": cited / quotes if quotes else None,
        "cost_usd_total": round(sum(costs), 4) if costs else None,
        "cost_usd_per_doc": (sum(costs) / len(costs)) if costs else None,
        "latency_s_median": statistics.median(lat) if lat else None,
        "latency_s_p90": lat[min(len(lat) - 1, int(0.9 * len(lat)))] if lat else None,
        "input_tokens": sum(r["input_tokens"] for r in recs),
        "output_tokens": sum(r["output_tokens"] for r in recs),
    }


def gold_stats(docs: list[dict]) -> dict:
    spans = [g for d in docs for c in NAMES for g in d["gold"].get(c, [])]
    pages = [d["n_pages"] for d in docs]
    return {
        "docs": len(docs),
        "pages_total": sum(pages),
        "pages_median": statistics.median(pages) if pages else 0,
        "pages_max": max(pages) if pages else 0,
        "labeled_pairs": sum(1 for d in docs for c in NAMES if d["gold"].get(c)),
        "pairs": len(docs) * len(NAMES),
        "spans": len(spans),
        "spans_multi_page": sum(1 for g in spans if len(g["pages"]) > 1),
        "spans_anchor_aligned": sum(1 for g in spans if g["method"] == "anchors"),
        "support": {c: sum(1 for d in docs if d["gold"].get(c)) for c in NAMES},
    }
