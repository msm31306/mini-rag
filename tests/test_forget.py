
import httpx
import pytest

from rag import store
from rag.app import app
from rag.clients import VectorDB
from rag.config import Settings
from rag.retrieve import Retriever
from tests.test_retrieve import CHUNKS, FakeEmbedder, FakeVDB

PAGE = "library/functools.html"


class DeletingVDB(FakeVDB):
    fail = False

    async def delete(self, ids):
        if self.fail:
            raise httpx.ConnectError("down")
        n = len(self.order)
        self.order = [c for c in self.order if c.id not in ids]
        return n - len(self.order)


@pytest.fixture
def client(tmp_path):
    app.state.settings = Settings(data_dir=str(tmp_path), forget_token="t0ken")
    app.state.vdb = DeletingVDB(CHUNKS)
    app.state.retriever = Retriever(CHUNKS, FakeEmbedder(), app.state.vdb, top_k=5)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


AUTH = {"Authorization": "Bearer t0ken"}


async def test_forget_a_page_removes_it_everywhere(client, tmp_path):
    r = await client.post("/api/forget", json={"url": PAGE}, headers=AUTH)
    assert r.json() == {"forgotten": 2}
    for mode in ("bm25", "vector", "hybrid"):
        hits = (await client.post("/api/search", json={"question": "lru_cache memoizing", "mode": mode})).json()
        assert not any(h["path"].startswith(PAGE) for h in hits["results"])
    ret = app.state.retriever
    assert "memoizing" not in ret.bm25.index and len(ret.chunks) == 2
    assert store.forgotten(tmp_path) == {CHUNKS[0].id, CHUNKS[1].id}
    assert (await client.post("/api/forget", json={"url": PAGE}, headers=AUTH)).status_code == 404


async def test_forget_needs_the_token(client):
    body = {"url": PAGE}
    assert (await client.post("/api/forget", json=body)).status_code == 401
    assert (await client.post("/api/forget", json=body, headers={"Authorization": "Bearer é".encode()})).status_code == 401
    app.state.settings = Settings()
    assert (await client.post("/api/forget", json=body, headers=AUTH)).status_code == 403
    assert len(app.state.retriever.chunks) == len(CHUNKS)


async def test_failed_delete_is_not_reported_as_done(client):
    app.state.vdb.fail = True
    assert (await client.post("/api/forget", json={"url": PAGE}, headers=AUTH)).status_code == 502
    app.state.vdb.fail = False  # nothing was dropped here, so a retry works
    assert (await client.post("/api/forget", json={"url": PAGE}, headers=AUTH)).json() == {"forgotten": 2}


async def test_text_survives_a_round_trip_and_dies_with_its_record(tmp_path, monkeypatch):
    """Against the real mini-vectordb, when it is installed."""
    server = pytest.importorskip("minivectordb.server")
    monkeypatch.setenv("MVDB_DATA", str(tmp_path / "db"))
    monkeypatch.delenv("MVDB_KEYS", raising=False)
    async with server.app.router.lifespan_context(server.app):
        vdb = VectorDB("http://v", "docs", httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app)))
        await vdb.recreate(4)
        rng = __import__("numpy").random.default_rng(0)
        await vdb.upsert([c.id for c in CHUNKS], rng.random((len(CHUNKS), 4), "float32"),
                         [{"area": c.area} for c in CHUNKS], [store.to_document(c) for c in CHUNKS])
        await vdb.snapshot()
        chunks = await store.load(vdb)
        assert chunks == sorted(CHUNKS, key=lambda c: c.id)
        raw = b"".join(p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())
        assert b"memoizing" not in raw
        r = Retriever(chunks, FakeEmbedder(), vdb)
        assert await r.forget({CHUNKS[0].id}) == 1
        assert await store.load(vdb) == [c for c in chunks if c.id != CHUNKS[0].id]


def test_meta_write_removes_the_old_sqlite_file(tmp_path):
    (tmp_path / store.LEGACY).write_bytes(b"old")
    store.write_meta(tmp_path, {"docs_version": "3.13.1"})
    assert store.read_meta(tmp_path) == {"docs_version": "3.13.1"} and not (tmp_path / store.LEGACY).exists()
