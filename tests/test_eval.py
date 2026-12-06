from eval.answers import citations, is_refusal, score, summarize
from eval.common import load_questions, matches
from rag.prompt import REFUSAL


def test_questions_file_is_well_formed():
    qs = load_questions()
    assert len(qs) == 100 and len({q["id"] for q in qs}) == 100
    assert sum(q["split"] == "tune" for q in qs) == 30
    for q in qs:
        if q["type"] == "oos":
            assert q["gold"] == [] and q["must_contain"] is None
        else:
            assert q["gold"] and q["must_contain"]
            assert not matches(q["must_contain"], q["question"]), q["id"]


def test_citation_parsing():
    assert citations("a [1]. b [2, 3] c [12]") == [1, 2, 3, 12]
    assert citations("no cites") == []


def test_scoring():
    q = {"type": "api", "gold": ["a.html#x"], "must_contain": "KeyError"}
    r = {"answer": "It raises KeyError [2]. Also [1].", "sources": ["b.html#y", "a.html#x"], "finish_reason": "stop",
         "first_token_ms": 10, "error": None}
    s = score(q, r)
    assert s["correct"] and s["n_cites"] == 2 and s["n_good_cites"] == 1 and s["retrieved_gold"] and s["cited_gold"]
    refusal = {**r, "answer": REFUSAL}
    assert is_refusal(REFUSAL) and not score(q, refusal)["correct"]
    oos = score({"type": "oos", "gold": [], "must_contain": None}, refusal)
    summ = summarize([{**r, **s}, {**refusal, **oos}])
    assert summ["correct"] == "1/1" and summ["refused_out_of_scope"] == "1/1" and summ["citation_precision"] == 0.5
