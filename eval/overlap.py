"""How much of each question's wording appears in its gold section.

The questions were written by hand (with AI help) while reading the docs, so
some may copy the docs' own words, which would flatter keyword search. This
prints the share of a question's content words that also occur in the gold
section, so that leakage is visible instead of assumed away.

    python -m eval.overlap            # writes bench/results/overlap.csv
"""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

from eval.common import load_questions
from rag import store
from rag.bm25 import tokenize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="data/chunks.sqlite")
    ap.add_argument("--out", default="bench/results/overlap.csv")
    args = ap.parse_args()

    chunks, _ = store.load(args.store)
    text_by_url = defaultdict(list)
    for c in chunks:
        text_by_url[c.url].append(c.text)

    rows = []
    for q in load_questions():
        if q["type"] == "oos":
            continue
        words = {w for w in tokenize(q["question"]) if "." not in w}  # skip dotted duplicates
        gold = set()
        for g in q["gold"]:
            for t in text_by_url.get(g, []):
                gold.update(tokenize(t))
        shared = words & gold
        rows.append({"id": q["id"], "type": q["type"], "split": q["split"], "words": len(words),
                     "shared": len(shared), "overlap": round(len(shared) / len(words), 2) if words else 0.0})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r["overlap"])
        by_type["all"].append(r["overlap"])
    print(f"{'type':8} {'n':>3} {'median':>7} {'p90':>5} {'share >= 0.8':>13}")
    for t, v in sorted(by_type.items()):
        v.sort()
        p90 = v[min(len(v) - 1, int(0.9 * len(v)))]
        hi = sum(1 for x in v if x >= 0.8) / len(v)
        print(f"{t:8} {len(v):>3} {statistics.median(v):>7.2f} {p90:>5.2f} {hi:>13.2f}")
    print(f"raw: {out}")


if __name__ == "__main__":
    main()
