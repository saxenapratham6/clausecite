import json

import pytest

from clausecite.categories import NAMES
from clausecite.prompt import SCHEMA, parse, render_document, system_prompt


def _objects(schema):
    if schema.get("type") == "object":
        yield schema
        for v in schema["properties"].values():
            yield from _objects(v)
    if schema.get("type") == "array":
        yield from _objects(schema["items"])


def test_schema_is_strict_mode_compatible():
    for obj in _objects(SCHEMA):
        assert obj["additionalProperties"] is False
        assert set(obj["required"]) == set(obj["properties"])


def test_prompt_names_every_category_and_tags_pages():
    p = system_prompt()
    assert all(n in p for n in NAMES)
    doc = render_document(["first", "second"])
    assert '<page number="1">\nfirst\n</page>' in doc and '<page number="2">' in doc


def test_parse_accepts_fenced_or_prefixed_json():
    body = {"clauses": [{"category": "Governing Law", "present": True, "excerpts": [{"quote": "q", "page": 2}]}]}
    assert parse(json.dumps(body)).clauses[0].excerpts[0].page == 2
    assert parse("```json\n" + json.dumps(body) + "\n```").clauses[0].present
    assert parse("Here you go:\n" + json.dumps(body)).clauses[0].category == "Governing Law"
    by = parse(json.dumps(body)).by_category()
    assert set(by) == set(NAMES) and not by["Insurance"].present
    with pytest.raises(ValueError):
        parse("not json")
    with pytest.raises(ValueError):
        parse('{"clauses": [{"category": "Governing Law"}]}')
