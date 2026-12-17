from __future__ import annotations

import json
from pathlib import Path

import pytest

from clausecite.cuad import make_split, prepare, read_docs

FIXTURE = Path(__file__).parent / "fixtures" / "CUAD_mini.zip"


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("data")
    prepare(FIXTURE, d)
    make_split(d / "docs.jsonl", d / "split.json", n=10, max_pages=40)
    return d


@pytest.fixture(scope="session")
def docs(data_dir) -> list[dict]:
    ids = json.loads((data_dir / "split.json").read_text())["ids"]
    return list(read_docs(data_dir / "docs.jsonl", ids))


def oracle(doc: dict) -> dict:
    """A perfect answer built from the gold labels."""
    from clausecite.categories import NAMES

    return {"clauses": [
        {"category": c, "present": bool(doc["gold"][c]),
         "excerpts": [{"quote": g["text"], "page": g["pages"][0]} for g in doc["gold"][c]]}
        for c in NAMES
    ]}
