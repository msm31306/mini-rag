"""Build the index: docs archive -> chunks -> embeddings -> mini-vectordb (vectors and text).

    python ingest.py --docs data/python-3.13.X-docs-html.zip

Re-running rebuilds everything from scratch (the collection is dropped and
recreated), so a change to the chunker can never leave stale vectors behind.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import time
from pathlib import Path

import httpx
import numpy as np

from rag import store
from rag.chunker import chunk_docs
from rag.clients import VectorDB
from rag.config import Settings
from rag.embed import Embedder

QWEN_LIMIT = 350  # tokens of the LLM's tokenizer: 5 sources ~ 1,750 tokens of prompt
BGE_LIMIT = 512  # the embedding model's hard limit


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def docs_version(docs: Path) -> str:
    """The exact release, e.g. 3.13.11. The archive name may not carry it, the pages do."""
    m = re.search(r"python-(\d+\.\d+\.\d+)", docs.name)
    if m:
        return m.group(1)
    from rag.chunker import iter_pages
    for _, html in iter_pages(docs):
        m = re.search(r"Python (\d+\.\d+\.\d+\S*) documentation", html)
        if m:
            return m.group(1)
    return "unknown"


async def main():
    s = Settings.from_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", required=True, help="python-3.13.X-docs-html.zip or an unpacked folder")
    ap.add_argument("--llm-tokenizer", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", default="bench/results/ingest.json")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    docs = Path(args.docs)
    version = docs_version(docs)
    embedder = Embedder(s.embed_model, s.embed_device)
    qwen = AutoTokenizer.from_pretrained(args.llm_tokenizer)
    count_qwen = lambda t: len(qwen(t, add_special_tokens=False).input_ids)  # noqa: E731

    t0 = time.perf_counter()
    chunks = chunk_docs(docs, [(count_qwen, QWEN_LIMIT), (embedder.count_tokens, BGE_LIMIT)])
    gone = store.forgotten(s.data_dir)
    chunks = [c for c in chunks if c.id not in gone]  # forgotten once, forgotten for good
    t_chunk = time.perf_counter() - t0
    print(f"{len(chunks)} chunks in {t_chunk:.0f} s")

    t0 = time.perf_counter()
    vectors = embedder.encode([c.text for c in chunks])
    t_embed = time.perf_counter() - t0
    print(f"embedded on {embedder.device} in {t_embed:.0f} s")

    async with httpx.AsyncClient(timeout=120) as http:
        vdb = VectorDB(s.vectordb_url, s.collection, http)
        t0 = time.perf_counter()
        await vdb.recreate(embedder.dim)
        await vdb.upsert([c.id for c in chunks], vectors, [{"area": c.area} for c in chunks],
                         [store.to_document(c) for c in chunks])
        await vdb.snapshot()
        t_index = time.perf_counter() - t0
        n_db = await vdb.count()
    if n_db != len(chunks):
        raise SystemExit(f"vector DB holds {n_db} vectors, expected {len(chunks)}")

    meta = {"docs_version": version, "docs_sha256": sha256(docs) if docs.is_file() else "",
            "embed_model": s.embed_model, "llm_tokenizer": args.llm_tokenizer}
    store.write_meta(s.data_dir, meta)

    qwen_sizes = np.array([count_qwen(c.text) for c in chunks])
    bge_sizes = np.array([embedder.count_tokens(c.text) for c in chunks])
    areas = {}
    for c in chunks:
        areas[c.area] = areas.get(c.area, 0) + 1
    report = {**meta, "chunks": len(chunks), "split_entries": sum(c.part > 0 for c in chunks),
              "by_area": dict(sorted(areas.items())),
              "llm_tokens_p50": int(np.percentile(qwen_sizes, 50)), "llm_tokens_p95": int(np.percentile(qwen_sizes, 95)),
              "llm_tokens_max": int(qwen_sizes.max()), "bge_tokens_max": int(bge_sizes.max()),
              "seconds_chunk": round(t_chunk, 1), "seconds_embed": round(t_embed, 1),
              "seconds_index": round(t_index, 1), "embed_device": embedder.device}
    assert report["bge_tokens_max"] <= BGE_LIMIT and report["llm_tokens_max"] <= QWEN_LIMIT, report
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
