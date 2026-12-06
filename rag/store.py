"""The chunk text lives here (SQLite), not in the vector DB.

mini-vectordb indexes every metadata field in an inverted index, so it only
gets the small `area` field used for filtering. Text, URL and title are looked
up here by id.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from rag.chunker import Chunk

SCHEMA = """CREATE TABLE chunks (id INTEGER PRIMARY KEY, url TEXT NOT NULL, area TEXT NOT NULL,
title TEXT NOT NULL, text TEXT NOT NULL, part INTEGER NOT NULL, aliases TEXT NOT NULL);
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);"""


def write(path: str | Path, chunks: list[Chunk], meta: dict[str, str]) -> None:
    """Replace the whole store (written to a temp file, then renamed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    db.executescript(SCHEMA)
    db.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)",
                   [(c.id, c.url, c.area, c.title, c.text, c.part, c.aliases) for c in chunks])
    db.executemany("INSERT INTO meta VALUES (?, ?)", list(meta.items()))
    db.commit()
    db.close()
    tmp.replace(path)


def load(path: str | Path) -> tuple[list[Chunk], dict[str, str]]:
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    rows = db.execute("SELECT id, url, area, title, text, part, aliases FROM chunks ORDER BY id").fetchall()
    meta = dict(db.execute("SELECT key, value FROM meta").fetchall())
    db.close()
    return [Chunk(*r) for r in rows], meta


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
