"""HTTP clients for the two services this project is built on."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx
import numpy as np


class VectorDB:
    """mini-vectordb's REST API (one collection)."""

    def __init__(self, base_url: str, collection: str, http: httpx.AsyncClient | None = None):
        self.base = base_url.rstrip("/")
        self.name = collection
        self.http = http or httpx.AsyncClient(timeout=30)

    async def recreate(self, dim: int) -> None:
        r = await self.http.delete(f"{self.base}/collections/{self.name}")
        if r.status_code not in (200, 204, 404):
            r.raise_for_status()
        r = await self.http.post(f"{self.base}/collections",
                                 json={"name": self.name, "dim": dim, "metric": "cosine", "erasable": True})
        r.raise_for_status()

    async def upsert(self, ids: list[int], vectors: np.ndarray, metas: list[dict], documents: list[str],
                     batch: int = 1000) -> None:
        for i in range(0, len(ids), batch):
            items = [{"id": ids[j], "vector": vectors[j].tolist(), "metadata": metas[j], "document": documents[j]}
                     for j in range(i, min(i + batch, len(ids)))]
            r = await self.http.post(f"{self.base}/collections/{self.name}/upsert", json={"items": items})
            r.raise_for_status()

    async def snapshot(self) -> None:
        (await self.http.post(f"{self.base}/collections/{self.name}/snapshot")).raise_for_status()

    async def items(self) -> AsyncIterator[dict]:
        """Every record (id, metadata, document), in id order."""
        params: dict = {"limit": 1000}
        while True:
            r = await self.http.get(f"{self.base}/collections/{self.name}/items", params=params)
            r.raise_for_status()
            page = r.json()["items"]
            for it in page:
                yield it
            if len(page) < params["limit"]:
                return
            params["after"] = page[-1]["id"]

    async def delete(self, ids: list[int]) -> int:
        """When this returns, mini-vectordb has destroyed the keys of these records."""
        n = 0
        for i in range(0, len(ids), 10_000):
            r = await self.http.post(f"{self.base}/collections/{self.name}/delete", json={"ids": ids[i : i + 10_000]})
            r.raise_for_status()
            n += r.json()["deleted"]
        return n

    async def count(self) -> int:
        r = await self.http.get(f"{self.base}/collections/{self.name}")
        r.raise_for_status()
        return int(r.json()["count"])

    async def search(self, vector: np.ndarray, k: int, ef: int = 128, area: str | None = None,
                     exact: bool = False) -> list[tuple[int, float]]:
        body = {"vector": vector.tolist(), "k": k, "ef": max(ef, k), "exact": exact}
        if area:
            body["filter"] = {"area": area}
        r = await self.http.post(f"{self.base}/collections/{self.name}/search", json=body)
        r.raise_for_status()
        return [(h["id"], h["distance"]) for h in r.json()["results"]]


class LLM:
    """mini-vllm's OpenAI-style chat endpoint, streamed."""

    def __init__(self, base_url: str, http: httpx.AsyncClient | None = None):
        self.base = base_url.rstrip("/")
        self.http = http or httpx.AsyncClient(timeout=httpx.Timeout(10, read=300))

    async def stream_chat(self, messages: list[dict], max_tokens: int, temperature: float = 0.0
                          ) -> AsyncIterator[tuple[str, str | None, dict | None]]:
        """Yields (text, finish_reason, usage). Closing the iterator closes the
        connection, and mini-vllm then frees the request's KV cache."""
        body = {"messages": messages, "max_tokens": max_tokens, "temperature": temperature, "stream": True}
        async with self.http.stream("POST", f"{self.base}/v1/chat/completions", json=body) as r:
            if r.status_code != 200:
                raise RuntimeError(f"LLM server answered {r.status_code}: {(await r.aread()).decode()[:200]}")
            async for line in r.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    return
                obj = json.loads(data)
                if "error" in obj:
                    raise RuntimeError(obj["error"]["message"])
                ch = obj["choices"][0]
                yield ch["delta"].get("content", ""), ch.get("finish_reason"), obj.get("usage")
