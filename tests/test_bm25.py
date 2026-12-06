import numpy as np

from rag.bm25 import BM25, tokenize


def test_tokenizer_keeps_dotted_names_and_parts():
    t = tokenize("What does functools.lru_cache do?")
    assert "functools.lru_cache" in t and "functools" in t and "lru_cache" in t
    assert "lru" in t and "cache" in t
    assert "what" not in t and "does" not in t


def test_tokenizer_handles_dunders_and_numbers():
    t = tokenize("__init__ and PEP 8")
    assert "init" in t and "pep" in t and "8" in t


DOCS = [
    "functools.lru_cache decorator wraps a function with a memoizing callable",
    "The list type is a mutable sequence",
    "A tuple is an immutable sequence; tuple tuple tuple",
    "Caching results: see functools.cache",
]


def test_exact_identifier_ranks_first():
    bm = BM25(DOCS)
    assert bm.search("functools.lru_cache", 2)[0][0] == 0


def test_term_frequency_and_filter():
    bm = BM25(DOCS)
    assert bm.search("tuple", 1)[0][0] == 2
    allowed = np.array([True, True, False, True])
    assert all(i != 2 for i, _ in bm.search("tuple sequence", 4, allowed))


def test_no_match_and_deterministic_ties():
    bm = BM25(["same words here", "same words here"])
    assert bm.search("zebra", 5) == []
    assert [i for i, _ in bm.search("same", 2)] == [0, 1]


def test_matches_reference_formula():
    docs = ["a b c d", "b b x", "c y z w v"]
    bm = BM25(docs, k1=1.2, b=0.75)
    s = bm.scores("b")
    # doc 1: tf=2, len=3; avg len = (3 + 3 + 5)/3 (a is a stopword, so doc 0 has 3 tokens)
    import math
    avg = (3 + 3 + 5) / 3
    idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    want = idf * 2 * 2.2 / (2 + 1.2 * (1 - 0.75 + 0.75 * 3 / avg))
    assert abs(s[1] - want) < 1e-5
