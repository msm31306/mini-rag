"""End-to-end answer quality.

    # RAG, through the running app (whatever model mini-vllm has loaded):
    python -m eval.answers --config rag_1.5b --split test
    # The same model with no retrieval at all, straight to mini-vllm:
    python -m eval.answers --config norag_1.5b --no-rag --split test

Metrics (all automatic, then 20 answers are checked by hand, see README):
- correct: the answer matches the question's `must_contain` regex
- citation precision: share of [n] markers that point at a gold section
- cited_gold_when_retrieved: among questions whose sources include a gold
  section, how often the answer cites one
- refusals: exact refusal sentence on out-of-scope questions (good) and on
  in-scope ones (false refusal)
- cut_off: replies that hit max_tokens (a small model at greedy can loop)
Requests are sent one at a time, so batching can't change the outputs.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import httpx

from eval.common import load_questions, matches
from rag.clients import LLM
from rag.prompt import REFUSAL, build_messages_no_rag

CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def citations(text: str) -> list[int]:
    return [int(n) for m in CITE.finditer(text) for n in re.split(r"\s*,\s*", m.group(1))]


def is_refusal(text: str) -> bool:
    return text.strip().strip('"') == REFUSAL


def ask_rag(http: httpx.Client, url: str, question: str) -> dict:
    sources, parts, done, err = [], [], {}, None
    with http.stream("POST", f"{url}/api/ask", json={"question": question}) as r:
        r.raise_for_status()
        event = None
        for line in r.iter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
                if event == "sources":
                    sources = data
                elif event == "token":
                    parts.append(data)
                elif event == "done":
                    done = data
                elif event == "error":
                    err = data
    return {"answer": "".join(parts), "sources": [s["path"] for s in sources], "error": err,
            "finish_reason": done.get("finish_reason"), "first_token_ms": done.get("first_token_ms"),
            "retrieval_ms": done.get("retrieval_ms"), "tokens": done.get("tokens"),
            "best_similarity": done.get("best_similarity")}


async def ask_plain(llm: LLM, question: str, max_tokens: int) -> dict:
    t0 = time.perf_counter()
    parts, finish, first, n = [], None, None, 0
    async for text, fr, usage in llm.stream_chat(build_messages_no_rag(question), max_tokens):
        first = first or time.perf_counter()
        parts.append(text)
        finish = fr or finish
        n = usage["completion_tokens"] if usage else n
    return {"answer": "".join(parts), "sources": [], "error": None, "finish_reason": finish,
            "first_token_ms": round((first - t0) * 1000, 1) if first else None, "retrieval_ms": None, "tokens": n,
            "best_similarity": None}


def score(q: dict, r: dict) -> dict:
    cites = citations(r["answer"])
    gold = set(q["gold"])
    good = [n for n in cites if 1 <= n <= len(r["sources"]) and r["sources"][n - 1] in gold]
    return {
        "in_scope": q["type"] != "oos",
        "correct": q["type"] != "oos" and matches(q["must_contain"], r["answer"]) and not is_refusal(r["answer"]),
        "refused": is_refusal(r["answer"]),
        "n_cites": len(cites),
        "n_good_cites": len(good),
        "retrieved_gold": any(s in gold for s in r["sources"]),
        "cited_gold": bool(good),
        "cut_off": r["finish_reason"] == "length",
    }


def summarize(rows: list[dict]) -> dict:
    ins = [r for r in rows if r["in_scope"]]
    oos = [r for r in rows if not r["in_scope"]]
    cites = sum(r["n_cites"] for r in ins)
    retrieved = [r for r in ins if r["retrieved_gold"]]
    ttft = sorted(r["first_token_ms"] for r in rows if r["first_token_ms"] is not None)
    return {
        "questions": len(rows),
        "correct": f"{sum(r['correct'] for r in ins)}/{len(ins)}",
        "citation_precision": round(sum(r["n_good_cites"] for r in ins) / cites, 3) if cites else None,
        "cited_gold_when_retrieved": f"{sum(r['cited_gold'] for r in retrieved)}/{len(retrieved)}",
        "refused_out_of_scope": f"{sum(r['refused'] for r in oos)}/{len(oos)}",
        "false_refusals": f"{sum(r['refused'] for r in ins)}/{len(ins)}",
        "cut_off": sum(r["cut_off"] for r in rows),
        "errors": sum(1 for r in rows if r["error"]),
        "ttft_p50_ms": ttft[len(ttft) // 2] if ttft else None,
    }


def main():
    import asyncio

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="a name for this run, e.g. rag_1.5b")
    ap.add_argument("--split", default="test", choices=["tune", "test", "all"])
    ap.add_argument("--url", default="http://127.0.0.1:8200", help="mini-rag")
    ap.add_argument("--llm-url", default="http://127.0.0.1:8000", help="mini-vllm, for --no-rag")
    ap.add_argument("--no-rag", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args()

    out = Path(f"bench/results/answers_{args.config}_{args.split}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done_ids = set()
    if out.exists():  # resume after a dropped connection
        done_ids = {json.loads(line)["id"] for line in out.read_text().splitlines() if line.strip()}

    qs = load_questions(args.split)
    with httpx.Client(timeout=httpx.Timeout(10, read=600)) as http, open(out, "a") as f:
        llm = LLM(args.llm_url)
        for i, q in enumerate(qs, 1):
            if q["id"] in done_ids:
                continue
            r = (asyncio.run(ask_plain(llm, q["question"], args.max_tokens)) if args.no_rag
                 else ask_rag(http, args.url, q["question"]))
            row = {"id": q["id"], "type": q["type"], "question": q["question"], **r, **score(q, r)}
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"{i}/{len(qs)} {q['id']} correct={row['correct']} refused={row['refused']}", flush=True)

    rows = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
    summary = {"config": args.config, "split": args.split, **summarize(rows)}
    print(json.dumps(summary, indent=2))
    Path(f"bench/results/answers_{args.config}_{args.split}.summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
