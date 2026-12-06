"""Check the eval set itself before trusting any number computed from it.

For every question:
- each gold URL exists in the chunk store (the anchors are real);
- at least one gold chunk's text matches `must_contain` (the answer is there);
- `must_contain` does NOT match the question (it can't be passed by echoing it).

It also reports how many of the question's words appear in its gold chunk,
so leakage from the docs' wording into the questions is visible.

    python -m eval.lint --store data/chunks.sqlite
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict

import json

from eval.common import EVAL, load_questions, matches
from rag import store
from rag.bm25 import tokenize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="data/chunks.sqlite")
    ap.add_argument("--fix", action="store_true",
                    help="rewrite gold anchors that are aliases (a label or a second <dt>) to the chunk URL")
    args = ap.parse_args()
    chunks, _ = store.load(args.store)
    canonical = store.anchor_map(chunks)
    if args.fix:
        fixed = 0
        qs = load_questions()
        for q in qs:
            new = list(dict.fromkeys(canonical.get(g, g) for g in q["gold"]))
            fixed += new != q["gold"]
            q["gold"] = new
        (EVAL / "questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in qs))
        print(f"rewrote gold anchors of {fixed} questions")
    text_by_url = defaultdict(str)
    for c in chunks:
        text_by_url[c.url] += "\n" + c.text

    problems, overlaps = [], []
    for q in load_questions():
        if q["type"] == "oos":
            if q["gold"] or q["must_contain"]:
                problems.append(f"{q['id']}: out-of-scope question must have no gold and no must_contain")
            continue
        missing = [g for g in q["gold"] if g not in text_by_url]
        for g in missing:
            hint = f" (it is inside {canonical[g]}; run with --fix)" if g in canonical else ""
            problems.append(f"{q['id']}: gold not in chunk store: {g}{hint}")
        present = [g for g in q["gold"] if g in text_by_url]
        if present and not any(matches(q["must_contain"], text_by_url[g]) for g in present):
            problems.append(f"{q['id']}: no gold chunk matches must_contain {q['must_contain']!r}")
        if matches(q["must_contain"], q["question"]):
            problems.append(f"{q['id']}: must_contain matches the question text itself")
        if present:
            qt = set(tokenize(q["question"]))
            gt = set(tokenize(" ".join(text_by_url[g] for g in present)))
            overlaps.append(len(qt & gt) / max(len(qt), 1))

    print("\n".join(problems) or "eval set OK")
    if overlaps:
        overlaps.sort()
        print(f"question words found in the gold chunk: median {overlaps[len(overlaps) // 2]:.0%}, "
              f"max {overlaps[-1]:.0%} over {len(overlaps)} questions")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
