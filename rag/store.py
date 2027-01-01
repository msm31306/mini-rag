"""Chunk text, stored with its vector in mini-vectordb.

Each chunk is the `document` of its record, so the text, the vector and the
metadata share one encryption key. Deleting the record destroys that key, and
all three become unreadable together, in old backups too. (The text used to live
in a SQLite file here, where a deleted row stays readable in the file.)

Two small files stay in data/: meta.json (docs version and model names) and
forgotten.json (ids of chunks that were forgotten, so a re-ingest of the same
source does not bring them back). Neither holds any text.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from rag.chunker import Chunk
from rag.clients import VectorDB
from rag.config import Settings

LEGACY = "chunks.sqlite"


def to_document(c: Chunk) -> str:
    return json.dumps({"url": c.url, "title": c.title, "text": c.text, "part": c.part, "aliases": c.aliases},
                      ensure_ascii=False)


async def load(vdb: VectorDB) -> list[Chunk]:
    """Every chunk, in id order."""
    out = []
    async for it in vdb.items():
        if not it.get("document"):
            raise RuntimeError(f"collection {vdb.name!r} has no chunk text: run ingest.py again")
        out.append(Chunk(id=it["id"], area=it["metadata"]["area"], **json.loads(it["document"])))
    return out


def load_sync() -> list[Chunk]:
    """For the eval scripts. Needs mini-vectordb running."""
    s = Settings.from_env()
    return asyncio.run(load(VectorDB(s.vectordb_url, s.collection)))


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(value, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def write_meta(data_dir: str | Path, meta: dict[str, str]) -> None:
    _write(Path(data_dir) / "meta.json", meta)
    (Path(data_dir) / LEGACY).unlink(missing_ok=True)


def read_meta(data_dir: str | Path) -> dict[str, str]:
    p = Path(data_dir) / "meta.json"
    return json.loads(p.read_text()) if p.exists() else {}


def forgotten(data_dir: str | Path) -> set[int]:
    p = Path(data_dir) / "forgotten.json"
    return set(json.loads(p.read_text())) if p.exists() else set()


def add_forgotten(data_dir: str | Path, ids: list[int]) -> None:
    _write(Path(data_dir) / "forgotten.json", sorted(forgotten(data_dir) | set(ids)))


def anchor_map(chunks: list[Chunk]) -> dict[str, str]:
    """Every linkable "page.html#id" -> the URL of the chunk that contains it."""
    out = {}
    for c in chunks:
        page = c.url.split("#")[0]
        for a in c.aliases.split():
            out.setdefault(f"{page}#{a}", c.url)
    for c in chunks:  # a chunk's own anchor wins over an alias elsewhere
        out[c.url] = c.url
    return out
