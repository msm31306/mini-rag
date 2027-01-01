"""Hybrid retrieval: vector search + BM25, merged with reciprocal rank fusion.

RRF gives each chunk  sum over retrievers of 1 / (rrf_k + rank)  (rank from 1).
It only looks at ranks, so it doesn't matter that cosine distances and BM25
scores are on completely different scales.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

import numpy as np

from rag.bm25 import BM25
from rag.chunker import Chunk
from rag.clients import VectorDB
from rag.embed import Embedder

MODES = ("hybrid", "vector", "bm25")


@dataclass
class Hit:
    chunk: Chunk
    score: float  # fused RRF score (or the single retriever's 1/(k+rank))
    vector_rank: int | None  # 1-based, None if this retriever didn't return it
    bm25_rank: int | None
    similarity: float | None = None  # cosine similarity to the question (vector retriever only)


def fuse(ranked: dict[str, list[int]], rrf_k: int) -> list[tuple[int, float, dict[str, int]]]:
    """ranked: retriever name -> chunk ids, best first. Returns (id, score, ranks), best first;
    ties are broken by id so the order never depends on dict or set ordering."""
    score: dict[int, float] = {}
    ranks: dict[int, dict[str, int]] = {}
    for name, ids in ranked.items():
        for r, cid in enumerate(ids, start=1):
            score[cid] = score.get(cid, 0.0) + 1.0 / (rrf_k + r)
            ranks.setdefault(cid, {})[name] = r
    return [(cid, score[cid], ranks[cid]) for cid in sorted(score, key=lambda c: (-score[c], c))]


class Retriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder, vdb: VectorDB, *, candidates: int = 30,
                 top_k: int = 5, rrf_k: int = 60, ef: int = 128, query_prefix: bool = True):
        self._set_chunks(chunks, BM25([c.text for c in chunks]))
        self.embedder, self.vdb = embedder, vdb
        self.candidates, self.top_k, self.rrf_k, self.ef = candidates, top_k, rrf_k, ef
        self.query_prefix = query_prefix
        self._forgetting = asyncio.Lock()

    def _set_chunks(self, chunks: list[Chunk], bm25: BM25) -> None:
        self.chunks = chunks
        self.by_id = {c.id: c for c in chunks}
        self.bm25 = bm25
        self.area_mask = {a: np.array([c.area == a for c in chunks]) for a in {c.area for c in chunks}}

    async def forget(self, ids: set[int]) -> int:
        """Delete chunks for good: first in mini-vectordb (vector, text, metadata and
        every old copy of them), then here. Returns how many were deleted."""
        async with self._forgetting:
            n = await self.vdb.delete(sorted(ids))
            for cid in ids:
                self.by_id.pop(cid, None)  # searches stop returning them at once
            kept = [c for c in self.chunks if c.id not in ids]
            # The keyword index holds their words too. Rebuild it without them.
            bm25 = await asyncio.to_thread(BM25, [c.text for c in kept])
            self._set_chunks(kept, bm25)
            return n

    async def vector_hits(self, question: str, area: str | None, exact: bool = False,
                          prefix: bool | None = None) -> list[tuple[int, float]]:
        """(chunk id, cosine similarity), best first. mini-vectordb's cosine distance is 1 - cos."""
        prefix = self.query_prefix if prefix is None else prefix
        vec = await asyncio.to_thread(self.embedder.encode_query, question, prefix)
        hits = await self.vdb.search(vec, self.candidates, self.ef, area, exact)
        return [(cid, 1.0 - dist) for cid, dist in hits if cid in self.by_id]

    def bm25_ids(self, question: str, area: str | None) -> list[int]:
        mask = self.area_mask.get(area) if area else None
        if area and mask is None:
            return []
        ids = [self.chunks[i].id for i, _ in self.bm25.search(question, self.candidates, mask)]
        return [cid for cid in ids if cid in self.by_id]

    async def search(self, question: str, area: str | None = None, mode: str = "hybrid", *,
                     exact: bool = False, prefix: bool | None = None, k: int | None = None
                     ) -> tuple[list[Hit], float]:
        """Top sources and the time it took in ms."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        t0 = time.perf_counter()
        ranked: dict[str, list[int]] = {}
        sim: dict[int, float] = {}
        if mode in ("hybrid", "vector"):
            vh = await self.vector_hits(question, area, exact, prefix)
            ranked["vector"] = [cid for cid, _ in vh]
            sim = dict(vh)
        if mode in ("hybrid", "bm25"):
            ranked["bm25"] = self.bm25_ids(question, area)
        hits, seen = [], set()
        for cid, score, ranks in fuse(ranked, self.rrf_k):
            c = self.by_id.get(cid)
            if c is None or c.url in seen:  # forgotten meanwhile, or a worse part of a split entry
                continue
            seen.add(c.url)
            hits.append(Hit(c, score, ranks.get("vector"), ranks.get("bm25"), sim.get(cid)))
            if len(hits) == (k or self.top_k):
                break
        return hits, (time.perf_counter() - t0) * 1000
