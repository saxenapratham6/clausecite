import copy

from conftest import oracle

from clausecite.score import gold_stats, score_model


def runs_from(docs, make):
    return {d["id"]: {"status": "ok", "prediction": make(d), "input_tokens": 100, "output_tokens": 10,
                      "cost_usd": 0.01, "latency_s": 1.0, "fallback": False} for d in docs}


def test_perfect_answers_score_100(docs):
    m = score_model(docs, runs_from(docs, oracle))
    assert m["evidence"]["f1"] == 1.0 and m["presence"]["f1"] == 1.0
    assert m["verbatim_rate"] == 1.0 and m["citation_accuracy"] == 1.0
    assert m["answered"] == 3 and m["cost_usd_per_doc"] == 0.01


def test_wrong_page_counts_against_citation_accuracy_only(docs):
    def shifted(d):
        o = oracle(d)
        for c in o["clauses"]:
            for e in c["excerpts"]:
                e["page"] += 1
        return o

    m = score_model(docs, runs_from(docs, shifted))
    assert m["evidence"]["f1"] == 1.0
    assert m["verbatim_rate"] == 1.0
    # Only the span that runs over pages 2-3 is still cited on a page it touches.
    assert 0 < m["citation_accuracy"] < 0.2


def test_paraphrase_is_not_verbatim(docs):
    def paraphrased(d):
        o = oracle(d)
        for c in o["clauses"]:
            for e in c["excerpts"]:
                e["quote"] = "In summary: " + e["quote"]
        return o

    m = score_model(docs, runs_from(docs, paraphrased))
    assert m["verbatim_rate"] == 0.0 and m["citation_accuracy"] == 0.0
    assert m["evidence"]["f1"] > 0.9  # still overlaps the gold span


def test_failures_count_as_absent(docs):
    runs = runs_from(docs, oracle)
    first = docs[0]["id"]
    runs[first] = {**runs[first], "status": "refusal", "prediction": None}
    m = score_model(docs, runs)
    assert m["answered"] == 2 and m["statuses"] == {"ok": 2, "refusal": 1}
    assert m["evidence"]["p"] == 1.0 and m["evidence"]["r"] < 1.0


def test_missing_runs_and_false_positives(docs):
    def everything(d):
        o = oracle(d)
        for c in o["clauses"]:
            if not c["present"]:
                c["present"] = True
                c["excerpts"] = [{"quote": "made up text", "page": 1}]
        return o

    m = score_model(docs, runs_from(docs[:2], everything))
    assert m["missing"] == 1
    assert m["presence"]["p"] < 0.5
    lo, hi = m["evidence"]["ci95"]
    assert 0 <= lo <= m["evidence"]["f1"] <= hi <= 1


def test_extra_excerpts_and_repeated_categories_are_ignored(docs):
    d = docs[0]

    def noisy(doc):
        o = oracle(doc)
        o["clauses"].append(copy.deepcopy(o["clauses"][0]) | {"present": False})
        for c in o["clauses"]:
            c["excerpts"] = c["excerpts"] + [{"quote": "x y z", "page": 1}] * 5 if c["present"] else []
        return o

    m = score_model([d], runs_from([d], noisy))
    assert m["presence"]["f1"] == 1.0
    assert m["quotes"] == 3 * sum(1 for g in d["gold"].values() if g)


def test_gold_stats(docs):
    g = gold_stats(docs)
    assert g["docs"] == 3 and g["pages_total"] == 8 and g["spans"] == 12
    assert g["spans_multi_page"] == 1 and g["labeled_pairs"] == 12
