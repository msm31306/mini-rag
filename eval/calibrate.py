"""Pick the "no close match" threshold (RAG_MIN_SIMILARITY) on the tuning questions.

For each question: the best cosine similarity among the retrieved sources.
In-scope questions should score high, out-of-scope ones low; the threshold
goes in the gap. Only the tune split is used, so the held-out numbers stay honest.

    python -m eval.calibrate
"""

from __future__ import annotations

import argparse

import httpx

from eval.common import load_questions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8200")
    args = ap.parse_args()
    rows = []
    with httpx.Client(timeout=60) as http:
        for q in load_questions("tune"):
            r = http.post(f"{args.url}/api/search", json={"question": q["question"], "k": 5}).json()
            best = max((h["similarity"] for h in r["results"] if h["similarity"] is not None), default=0.0)
            rows.append((best, q["type"] != "oos", q["id"], q["question"]))
    for best, ins, qid, text in sorted(rows):
        print(f"{best:.3f}  {'in ' if ins else 'OUT'}  {qid}  {text}")
    ins = [b for b, i, *_ in rows if i]
    out = [b for b, i, *_ in rows if not i]
    print(f"\nin-scope lowest {min(ins):.3f}, out-of-scope highest {max(out):.3f}")
    if max(out) < min(ins):
        print(f"separable on the tuning set: suggested threshold {(max(out) + min(ins)) / 2:.3f}")
    else:
        print("not separable on the tuning set: a threshold trades false refusals for missed refusals")


if __name__ == "__main__":
    main()
