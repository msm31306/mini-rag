"""mini-rag: the web app. One endpoint does the work:

POST /api/ask  {"question": "...", "area": "library" | null}
  -> Server-Sent Events:
     sources  the numbered sources (sent before the model starts)
     token    a piece of the answer
     done     timing and finish reason
     error    something upstream failed

Run:  uvicorn rag.app:app --port 8200
"""

from __future__ import annotations

import hmac
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import httpx
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag import store
from rag.clients import LLM, VectorDB
from rag.config import Settings
from rag.embed import Embedder
from rag.prompt import REFUSAL, build_messages
from rag.retrieve import MODES, Hit, Retriever

WEB = Path(__file__).resolve().parent.parent / "web"


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = Settings.from_env()
    http = httpx.AsyncClient(timeout=httpx.Timeout(10, read=300))
    app.state.settings = s
    app.state.meta = store.read_meta(s.data_dir)
    app.state.llm = LLM(s.llm_url, http)
    vdb = VectorDB(s.vectordb_url, s.collection, http)
    app.state.retriever = Retriever(await store.load(vdb), Embedder(s.embed_model, s.embed_device), vdb,
                                    candidates=s.candidates, top_k=s.top_k, rrf_k=s.rrf_k, ef=s.ef,
                                    query_prefix=s.query_prefix)
    yield
    await http.aclose()


app = FastAPI(title="mini-rag", lifespan=lifespan)


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    area: str | None = None
    max_tokens: int | None = Field(None, ge=1, le=2048)


class Search(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    area: str | None = None
    mode: str = "hybrid"
    exact: bool = False
    prefix: bool | None = None
    k: int = Field(10, ge=1, le=50)


class Forget(BaseModel):
    """What to forget: single chunks by id, or everything on a page or section by URL."""
    ids: list[int] = Field(default_factory=list, max_length=10_000)
    url: str | None = Field(None, min_length=1)  # "library/x.html" or "library/x.html#section"


def source_json(n: int, h: Hit, base: str, text: bool = False) -> dict:
    out = {"n": n, "id": h.chunk.id, "url": base + h.chunk.url, "path": h.chunk.url, "title": h.chunk.title,
           "area": h.chunk.area, "score": round(h.score, 4), "vector_rank": h.vector_rank,
           "bm25_rank": h.bm25_rank,
           "similarity": round(h.similarity, 3) if h.similarity is not None else None}
    if text:  # the exact text the model was given, for the "what the model saw" view
        out["text"] = h.chunk.text
    return out


def sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.post("/api/ask")
async def ask(req: Ask):
    s: Settings = app.state.settings
    t0 = time.perf_counter()
    try:
        hits, retrieval_ms = await app.state.retriever.search(req.question, req.area or None)
    except httpx.HTTPError as e:
        raise HTTPException(502, f"vector database unreachable: {e}") from e

    best = max((h.similarity for h in hits if h.similarity is not None), default=None)
    weak = s.min_similarity > 0 and (best is None or best < s.min_similarity)

    async def events():
        if weak:  # nothing in the docs is close: say so instead of letting the model improvise
            yield sse("sources", [])
            yield sse("token", REFUSAL)
            yield sse("done", {"retrieval_ms": round(retrieval_ms, 1), "first_token_ms": None,
                               "total_ms": round((time.perf_counter() - t0) * 1000, 1), "tokens": 0,
                               "tokens_per_s": None, "finish_reason": "no_close_match",
                               "best_similarity": round(best, 3) if best is not None else None,
                               "model": s.llm_name})
            return
        yield sse("sources", [source_json(i, h, s.docs_base, text=True) for i, h in enumerate(hits, start=1)])
        first, n, finish = None, 0, None
        try:
            async for text, finish_reason, usage in app.state.llm.stream_chat(
                    build_messages(req.question, hits), req.max_tokens or s.max_tokens):
                if first is None:
                    first = time.perf_counter()
                if usage:
                    n = usage["completion_tokens"]
                finish = finish_reason or finish
                if text:
                    yield sse("token", text)
        except (httpx.HTTPError, RuntimeError) as e:
            yield sse("error", f"language model: {e}")
            return
        end = time.perf_counter()
        gen_s = end - first if first else 0.0
        yield sse("done", {
            "retrieval_ms": round(retrieval_ms, 1),
            "first_token_ms": round((first - t0) * 1000, 1) if first else None,
            "total_ms": round((end - t0) * 1000, 1),
            "tokens": n,
            "tokens_per_s": round((n - 1) / gen_s, 1) if n > 1 and gen_s > 0 else None,
            "finish_reason": finish,
            "best_similarity": round(best, 3) if best is not None else None,
            "model": s.llm_name,
        })

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/search")
async def search(req: Search):
    """Retrieval only (used by the eval and the 'why this source' view)."""
    if req.mode not in MODES:
        raise HTTPException(422, f"mode must be one of {MODES}")
    hits, ms = await app.state.retriever.search(req.question, req.area or None, req.mode,
                                                exact=req.exact, prefix=req.prefix, k=req.k)
    base = app.state.settings.docs_base
    return {"ms": round(ms, 2), "results": [source_json(i, h, base) for i, h in enumerate(hits, start=1)]}


@app.post("/api/forget")
async def forget(req: Forget, authorization: Annotated[str, Header()] = ""):
    """Delete chunks for good: text, vector, keyword index and old copies."""
    s: Settings = app.state.settings
    if not s.forget_token:
        raise HTTPException(403, "forgetting is off: set RAG_FORGET_TOKEN to turn it on")
    if not hmac.compare_digest(authorization.encode(), f"Bearer {s.forget_token}".encode()):
        raise HTTPException(401, "wrong or missing token")
    r: Retriever = app.state.retriever
    ids = set(req.ids)
    if req.url:
        ids |= {c.id for c in r.chunks if c.url == req.url or c.url.split("#")[0] == req.url}
    if not ids:
        raise HTTPException(404, "nothing matches")
    # Written first: if we crash in between, a re-ingest still leaves them out.
    store.add_forgotten(s.data_dir, sorted(ids))
    try:
        n = await r.forget(ids)
    except httpx.HTTPError as e:
        raise HTTPException(502, f"vector database: {e}. Nothing was confirmed deleted, try again") from e
    return {"forgotten": n}


@app.get("/api/info")
async def info():
    r: Retriever = app.state.retriever
    areas = sorted({c.area for c in r.chunks})
    return {"chunks": len(r.chunks), "areas": areas, "docs_version": app.state.meta.get("docs_version"),
            "model": app.state.settings.llm_name, "embedder": app.state.settings.embed_model}


@app.get("/")
async def index():
    return FileResponse(WEB / "index.html")


app.mount("/static", StaticFiles(directory=WEB), name="static")
