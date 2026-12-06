"""Retrieval quality: recall@5 and MRR@10 of each method, per question type.

Talks to a running mini-rag (POST /api/search), so it measures exactly what
the app does.

    python -m eval.retrieval --split tune      # while choosing settings
    python -m eval.retrieval --split test      # the numbers in the README
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import httpx

from eval.common import load_questions

CONFIGS = [  # name, request fields
    ("bm25", {"mode": "bm25"}),
    ("vector", {"mode": "vector"}),
    ("vector_exact", {"mode": "vector", "exact": True}),
    ("vector_no_prefix", {"mode": "vector", "prefix": False}),
    ("hybrid", {"mode": "hybrid"}),
    ("hybrid_no_prefix", {"mode": "hybrid", "prefix": False}),
]


def first_gold_rank(results: list[dict], gold: set[str]) -> int | None:
    for r in results:
        if r["path"] in gold:
            return r["n"]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8200")
    ap.add_argument("--split", default="tune", choices=["tune", "test", "all"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out or f"bench/results/retrieval_{args.split}.csv")

    qs = [q for q in load_questions(args.split) if q["type"] != "oos"]
    rows = []
    with httpx.Client(timeout=60) as http:
        for name, fields in CONFIGS:
            for q in qs:
                r = http.post(f"{args.url}/api/search", json={"question": q["question"], "k": 10, **fields})
                r.raise_for_status()
                body = r.json()
                rank = first_gold_rank(body["results"], set(q["gold"]))
                rows.append({"config": name, "id": q["id"], "type": q["type"], "rank": rank or "",
                             "ms": body["ms"]})

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    groups = defaultdict(list)
    for r in rows:
        groups[(r["config"], "all")].append(r)
        groups[(r["config"], r["type"])].append(r)
    print(f"{'config':18} {'type':8} {'n':>3} {'recall@5':>9} {'MRR@10':>7} {'p50 ms':>7} {'p95 ms':>7}")
    for (cfg, typ), rs in groups.items():
        ranks = [r["rank"] for r in rs]
        rec = sum(1 for x in ranks if x and x <= 5) / len(rs)
        mrr = sum(1 / x for x in ranks if x) / len(rs)
        ms = sorted(r["ms"] for r in rs)
        p95 = ms[min(len(ms) - 1, int(0.95 * len(ms)))]
        print(f"{cfg:18} {typ:8} {len(rs):>3} {rec:>9.2f} {mrr:>7.3f} {statistics.median(ms):>7.1f} {p95:>7.1f}")
    print(f"raw: {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
