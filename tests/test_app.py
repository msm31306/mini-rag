import json

import httpx
import pytest

from rag.app import app
from rag.config import Settings
from rag.retrieve import Retriever
from tests.test_retrieve import CHUNKS, FakeEmbedder, FakeVDB


class FakeLLM:
    def __init__(self, fail=False):
        self.fail = fail
        self.messages = None

    async def stream_chat(self, messages, max_tokens, temperature=0.0):
        self.messages = messages
        if self.fail:
            raise RuntimeError("boom")
        for i, t in enumerate(["`lru_cache` ", "memoizes ", "calls [1]."]):
            yield t, ("stop" if i == 2 else None), ({"completion_tokens": 3} if i == 2 else None)


def parse(body: str):
    events = []
    for block in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.split("\n"))
        events.append((lines["event"], json.loads(lines["data"])))
    return events


@pytest.fixture
def client():
    app.state.settings = Settings()
    app.state.meta = {"docs_version": "3.13.0"}
    app.state.llm = FakeLLM()
    app.state.retriever = Retriever(CHUNKS, FakeEmbedder(), FakeVDB(CHUNKS), top_k=2)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


async def test_ask_streams_sources_tokens_done(client):
    r = await client.post("/api/ask", json={"question": "what is lru_cache"})
    ev = parse(r.text)
    assert [e for e, _ in ev] == ["sources", "token", "token", "token", "done"]
    sources = ev[0][1]
    assert [s["n"] for s in sources] == [1, 2]
    assert sources[0]["url"].startswith("https://docs.python.org/3.13/library/")
    assert "".join(d for e, d in ev if e == "token") == "`lru_cache` memoizes calls [1]."
    done = ev[-1][1]
    assert done["finish_reason"] == "stop" and done["tokens"] == 3 and done["first_token_ms"] >= 0


async def test_llm_failure_is_reported_in_band(client):
    app.state.llm = FakeLLM(fail=True)
    ev = parse((await client.post("/api/ask", json={"question": "x"})).text)
    assert [e for e, _ in ev] == ["sources", "error"]


async def test_validation_and_search(client):
    assert (await client.post("/api/ask", json={"question": ""})).status_code == 422
    assert (await client.post("/api/search", json={"question": "x", "mode": "nope"})).status_code == 422
    r = (await client.post("/api/search", json={"question": "list", "mode": "bm25", "k": 1})).json()
    assert r["results"][0]["bm25_rank"] == 1 and r["results"][0]["vector_rank"] is None


async def test_info(client):
    r = (await client.get("/api/info")).json()
    assert r["chunks"] == 4 and r["areas"] == ["library", "tutorial"]


async def test_weak_match_refuses_without_calling_the_model(client):
    from dataclasses import replace

    from rag.prompt import REFUSAL

    class FarVDB(FakeVDB):
        async def search(self, vec, k, ef, area, exact):
            return [(cid, 0.9) for cid, _ in await super().search(vec, k, ef, area, exact)]  # similarity 0.1

    app.state.settings = replace(Settings(), min_similarity=0.5)
    app.state.retriever = Retriever(CHUNKS, FakeEmbedder(), FarVDB(CHUNKS), top_k=2)
    app.state.llm = FakeLLM(fail=True)  # must not be called
    ev = parse((await client.post("/api/ask", json={"question": "pandas merge"})).text)
    assert [e for e, _ in ev] == ["sources", "token", "done"]
    assert ev[1][1] == REFUSAL and ev[2][1]["finish_reason"] == "no_close_match"
    assert ev[2][1]["best_similarity"] == 0.1
