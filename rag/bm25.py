"""BM25 keyword search, written out in full (no library).

score(q, d) = sum over query terms t of
    idf(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + k1 * (1 - b + b * len(d) / avg_len))

The tokenizer is the part that matters for code docs: `functools.lru_cache`
is kept whole AND split into `functools` and `lru_cache` AND into `lru`,
`cache`, so a question that names the exact function matches strongly while
"lru cache" in plain words still matches.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*|\d+")
STOP = frozenset("""a an and are as at be but by can do does for from how i if in into is it its
of on or so that the their then there these this to was what when where which who why will with
you your""".split())


def tokenize(text: str) -> list[str]:
    out = []
    for m in IDENT.finditer(text.lower()):
        tok = m.group().strip("_") or m.group()
        if tok in STOP:
            continue
        out.append(tok)
        if "." in tok:
            out.extend(p for p in tok.split(".") if p and p not in STOP)
        for name in tok.split("."):
            if "_" in name.strip("_"):
                out.extend(p for p in name.split("_") if p and p not in STOP)
    return out


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(docs)
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = np.zeros(self.n, dtype=np.float32)
        for i, doc in enumerate(docs):
            toks = tokenize(doc)
            lengths[i] = len(toks)
            for term, tf in Counter(toks).items():
                postings[term].append((i, tf))
        self.avg_len = float(lengths.mean()) if self.n else 0.0
        self.norm = (k1 * (1 - b + b * lengths / max(self.avg_len, 1e-9))).astype(np.float32)
        self.index = {}
        for term, plist in postings.items():
            ids = np.fromiter((d for d, _ in plist), dtype=np.int32, count=len(plist))
            tfs = np.fromiter((t for _, t in plist), dtype=np.float32, count=len(plist))
            df = len(plist)
            idf = math.log(1 + (self.n - df + 0.5) / (df + 0.5))
            self.index[term] = (ids, tfs, idf)

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(self.n, dtype=np.float32)
        for term in set(tokenize(query)):
            hit = self.index.get(term)
            if hit is None:
                continue
            ids, tfs, idf = hit
            s[ids] += idf * tfs * (self.k1 + 1) / (tfs + self.norm[ids])
        return s

    def search(self, query: str, k: int, allowed: np.ndarray | None = None) -> list[tuple[int, float]]:
        """Top k (doc index, score), best first. `allowed` is a boolean mask (area filter)."""
        s = self.scores(query)
        if allowed is not None:
            s = np.where(allowed, s, 0.0)
        hits = np.flatnonzero(s > 0)
        if len(hits) == 0:
            return []
        if len(hits) > k:
            hits = hits[np.argpartition(-s[hits], k - 1)[:k]]
        # Sort by score, then by index so ties come out the same every time.
        order = sorted(hits.tolist(), key=lambda i: (-s[i], i))
        return [(i, float(s[i])) for i in order]
