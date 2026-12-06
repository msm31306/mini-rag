"""Load test: N users asking at the same time, each sending the next question
as soon as its previous answer is complete (closed loop).

    python -m eval.load --users 1 4 8 16 --label prefix_on

Measures what a user feels: time to the first answer token and to the full
answer, plus total generated tokens per second. Uses the held-out questions,
cycling through them.

Every level starts again at the first question, so run each level against a
freshly started mini-vllm (bench/load_matrix.sh does this). Otherwise the
prefix cache still holds whole prompts from the previous level and the
"prefix caching on" numbers look far better than they should.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import statistics
import time
from pathlib import Path

import httpx

from eval.common import load_questions


async def one(http: httpx.AsyncClient, url: str, question: str) -> dict:
    t0 = time.perf_counter()
    first, done = None, {}
    async with http.stream("POST", f"{url}/api/ask", json={"question": question}) as r:
        r.raise_for_status()
        event = None
        async for line in r.aiter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                if event == "token" and first is None:
                    first = time.perf_counter()
                elif event == "done":
                    done = json.loads(line[6:])
    end = time.perf_counter()
    return {"ttft_s": (first or end) - t0, "latency_s": end - t0, "tokens": done.get("tokens", 0),
            "model_called": done.get("finish_reason") != "no_close_match"}


async def run_level(url: str, users: int, per_user: int, questions: list[str]) -> list[dict]:
    results: list[dict] = []
    counter = iter(range(10**9))

    async def user():
        async with httpx.AsyncClient(timeout=httpx.Timeout(10, read=600)) as http:
            for _ in range(per_user):
                q = questions[next(counter) % len(questions)]
                results.append(await one(http, url, q))

    await asyncio.gather(*(user() for _ in range(users)))
    return results


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8200")
    ap.add_argument("--users", type=int, nargs="+", default=[1, 4, 8, 16])
    ap.add_argument("--per-user", type=int, default=4, help="questions each user asks")
    ap.add_argument("--label", required=True, help="e.g. prefix_on / prefix_off")
    ap.add_argument("--out", default="bench/results/load.csv", help="rows are appended")
    args = ap.parse_args()
    questions = [q["question"] for q in load_questions("test") if q["type"] != "oos"]

    out = Path(args.out)
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["label", "users", "requests", "ttft_p50_s", "ttft_p95_s", "latency_p50_s",
                        "latency_p95_s", "tokens_per_s", "wall_s"])
        for users in args.users:
            t0 = time.perf_counter()
            rs = [r for r in asyncio.run(run_level(args.url, users, args.per_user, questions)) if r["model_called"]]
            wall = time.perf_counter() - t0
            row = [args.label, users, len(rs), round(statistics.median(r["ttft_s"] for r in rs), 3),
                   round(pct([r["ttft_s"] for r in rs], 0.95), 3), round(statistics.median(r["latency_s"] for r in rs), 2),
                   round(pct([r["latency_s"] for r in rs], 0.95), 2), round(sum(r["tokens"] for r in rs) / wall, 1),
                   round(wall, 1)]
            w.writerow(row)
            f.flush()
            print(dict(zip(["label", "users", "requests", "ttft_p50_s", "ttft_p95_s", "latency_p50_s",
                            "latency_p95_s", "tokens_per_s", "wall_s"], row)), flush=True)


if __name__ == "__main__":
    main()
