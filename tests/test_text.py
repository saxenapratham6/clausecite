from clausecite.text import PageIndex, compact, jaccard, tokens


def test_compact_ignores_case_space_punctuation_and_ligatures():
    assert compact("The  Term,\nshall\u00a0be “one” year.") == compact("the term shall be \"one\" year")
    assert compact("ﬁnal") == "final"


def test_jaccard_matches_cuad_style():
    assert jaccard("governed by the laws of Delaware", "the laws of Delaware govern") == 4 / 7
    assert jaccard("", "") == 1.0
    assert tokens("Section 2.1(a)") == ["section", "2", "1", "a"]


def test_find_all_maps_spans_to_pages():
    idx = PageIndex(["alpha beta gamma", "delta epsilon", "zeta beta gamma"])
    assert idx.find_all("beta gamma") == [(1,), (3,)]
    assert idx.find_all("gamma delta") == [(1, 2)]
    assert idx.find_all("omega") == []
    assert idx.find_all("   ") == []


def test_locate_tolerates_small_extraction_differences():
    page = ("Licensor may audit the books and records of Licensee once in any twelve month period upon "
            "reasonable advance written notice during normal business hours at Licensor's own expense.")
    idx = PageIndex(["intro " * 50, page])
    garbled = page.replace("month", "rnonth")  # a typical OCR slip that compact() cannot undo
    m = idx.locate(garbled)
    assert m is not None and m.pages == (2,) and m.method == "anchors"
    assert idx.locate(page).method == "exact"


def test_locate_rejects_unrelated_text():
    idx = PageIndex(["the parties agree " * 40])
    assert idx.locate("an entirely different clause about insurance coverage and indemnity obligations here") is None
