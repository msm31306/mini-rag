import numpy as np
import pytest

from rag.chunker import Chunk, chunk_id
from rag.prompt import REFUSAL, build_messages
from rag.retrieve import Retriever, fuse


def mk(url, text, area="library", part=0):
    return Chunk(chunk_id(url, part), url, area, url, text, part)


CHUNKS = [
    mk("library/functools.html#functools.lru_cache", "functools.lru_cache memoizing decorator"),
    mk("library/functools.html#functools.lru_cache", "more about lru_cache maxsize typed", part=1),
    mk("library/stdtypes.html#list", "list mutable sequence"),
    mk("tutorial/datastructures.html#tuples", "tuples are immutable sequences", area="tutorial"),
]


class FakeEmbedder:
    def encode_query(self, q, prefix=True):
        return np.zeros(4, dtype=np.float32)


class FakeVDB:
    """Returns a fixed ranking, honoring the area filter like mini-vectordb does."""

    def __init__(self, order):
        self.order = order
        self.calls = []

    async def search(self, vec, k, ef, area, exact):
        self.calls.append((k, ef, area, exact))
        ids = [c.id for c in self.order if area is None or c.area == area]
        return [(i, 0.1 * r) for r, i in enumerate(ids[:k])]


def test_fuse_sums_reciprocal_ranks_and_breaks_ties_by_id():
    out = fuse({"vector": [10, 20, 30], "bm25": [20, 10]}, rrf_k=60)
    s = {cid: score for cid, score, _ in out}
    assert s[10] == pytest.approx(1 / 61 + 1 / 62) and s[30] == pytest.approx(1 / 63)
    assert [cid for cid, *_ in out][:2] == [10, 20]  # equal scores: lower id first
    assert out[0][2] == {"vector": 1, "bm25": 2}


async def test_hybrid_dedupes_split_entries_and_reports_ranks():
    vdb = FakeVDB([CHUNKS[2], CHUNKS[1], CHUNKS[0], CHUNKS[3]])
    r = Retriever(CHUNKS, FakeEmbedder(), vdb, top_k=3)
    hits, ms = await r.search("functools.lru_cache", None)
    urls = [h.chunk.url for h in hits]
    assert len(urls) == len(set(urls)) == 3
    top = hits[0]
    assert top.chunk.url.endswith("functools.lru_cache") and top.bm25_rank == 1 and top.vector_rank is not None
    assert ms >= 0


async def test_area_filter_applies_to_both_retrievers():
    vdb = FakeVDB(CHUNKS)
    r = Retriever(CHUNKS, FakeEmbedder(), vdb, top_k=5)
    hits, _ = await r.search("sequences immutable list", "tutorial")
    assert {h.chunk.area for h in hits} == {"tutorial"}
    assert vdb.calls[-1][2] == "tutorial"
    hits, _ = await r.search("anything", "no-such-area", mode="bm25")
    assert hits == []


async def test_single_modes():
    r = Retriever(CHUNKS, FakeEmbedder(), FakeVDB([CHUNKS[3]]), top_k=5)
    v, _ = await r.search("x", mode="vector")
    assert [h.chunk for h in v] == [CHUNKS[3]] and v[0].bm25_rank is None
    b, _ = await r.search("list", mode="bm25")
    assert b[0].chunk == CHUNKS[2] and b[0].vector_rank is None
    with pytest.raises(ValueError):
        await r.search("x", mode="magic")


async def test_prompt_numbers_sources_and_puts_question_last():
    r = Retriever(CHUNKS, FakeEmbedder(), FakeVDB(CHUNKS), top_k=2)
    hits, _ = await r.search("lru_cache")
    msgs = build_messages("What is lru_cache?", hits)
    assert msgs[0]["role"] == "system" and REFUSAL in msgs[0]["content"]
    user = msgs[1]["content"]
    assert user.index("[1] ") < user.index("[2] ") < user.index("Question: What is lru_cache?") < user.index(REFUSAL)
