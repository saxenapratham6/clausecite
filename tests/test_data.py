import json

from clausecite.categories import NAMES
from clausecite.cuad import make_split


def test_every_gold_span_lands_on_its_page(docs):
    by_title = {d["title"].split("_")[0]: d for d in docs}
    acme = by_title["ACMEWIDGETS"]
    assert acme["n_pages"] == 3
    assert acme["gold"]["Governing Law"][0]["pages"] == [3]
    assert acme["gold"]["Expiration Date"][0]["pages"] == [1]
    assert acme["gold"]["Insurance"] == []
    audit = by_title["NORTHWINDSOFT"]["gold"]["Audit Rights"][0]
    assert audit["pages"] == [2, 3]  # runs across the page break
    assert all(d["unaligned"] == 0 for d in docs)
    assert set(acme["gold"]) == set(NAMES)


def test_split_is_deterministic_and_respects_page_limit(data_dir, tmp_path):
    a = make_split(data_dir / "docs.jsonl", tmp_path / "a.json", n=10, max_pages=40)
    b = make_split(data_dir / "docs.jsonl", tmp_path / "b.json", n=10, max_pages=40)
    assert a == b and len(a) == 3
    short = make_split(data_dir / "docs.jsonl", tmp_path / "c.json", n=10, max_pages=2)
    assert len(short) == 1
    assert json.loads((tmp_path / "c.json").read_text())["eligible"] == 1
