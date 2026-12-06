"""Charts for the README, from the raw results in bench/results/.

    python bench/plot.py
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = Path(__file__).resolve().parent / "results"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
TEXT, MUTED = "#191919", "#666666"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
    "axes.titleweight": "normal", "axes.titlecolor": TEXT, "figure.dpi": 150,
})


def frac(s: str) -> tuple[int, int]:
    a, b = s.split("/")
    return int(a), int(b)


def answers():
    configs = [("norag_1.5b", "1.5B, no retrieval", GREY), ("rag_1.5b", "1.5B + RAG", BLUE),
               ("rag_0.5b", "0.5B + RAG", AQUA)]
    data = {c: json.loads((R / f"answers_{c}_test.summary.json").read_text()) for c, *_ in configs}
    metrics = [
        ("Answer correct\n(63 in-scope questions)", lambda d: frac(d["correct"])),
        ("Off-topic question refused\n(7 questions)", lambda d: frac(d["refused_out_of_scope"])),
        ("Citations pointing at\nthe right section", None),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, (title, fn) in zip(axes, metrics):
        for i, (c, label, color) in enumerate(configs):
            d = data[c]
            if fn is None:
                v = d["citation_precision"] or 0.0
                text = f"{v:.0%}" if d["citation_precision"] is not None else "no citations"
            else:
                a, b = fn(d)
                v, text = a / b, f"{a}/{b}"
            ax.bar(i, v, color=color, width=0.62)
            ax.text(i, v + 0.02, text, ha="center", va="bottom", color=TEXT, fontsize=9)
        ax.set_xticks(range(3), [label for _, label, _ in configs], fontsize=8.5)
        ax.set_title(title, loc="left")
        ax.set_ylim(0, 1.12)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.text(0.01, 0.01, "Held-out split: 70 questions never used for tuning. Python 3.13 docs, Qwen2.5 Instruct "
             "on mini-vllm, MacBook Air M3.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(R / "answers.png")


def retrieval():
    rows = list(csv.DictReader(open(R / "retrieval_test.csv")))
    hit = defaultdict(lambda: [0, 0])
    for r in rows:
        for key in (r["type"], "all"):
            h = hit[(r["config"], key)]
            h[0] += bool(r["rank"]) and int(r["rank"]) <= 5
            h[1] += 1
    types = [("api", "API lookups"), ("concept", "Concepts"), ("howto", "How-to"), ("all", "All")]
    series = [("bm25", "Keyword (BM25)", ORANGE), ("vector", "Vector (bge-small + HNSW)", BLUE),
              ("hybrid", "Hybrid (RRF of both)", AQUA)]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    w = 0.26
    for j, (cfg, label, color) in enumerate(series):
        for i, (t, _) in enumerate(types):
            a, b = hit[(cfg, t)]
            x = i + (j - 1) * (w + 0.02)
            ax.bar(x, a / b, width=w, color=color, label=label if i == 0 else None)
            ax.text(x, a / b + 0.015, f"{a / b:.0%}", ha="center", va="bottom", fontsize=8, color=TEXT)
    n = {t: hit[("bm25", t)][1] for t, _ in types}
    ax.set_xticks(range(len(types)), [f"{name}\n(n={n[t]})" for t, name in types])
    ax.set_ylim(0, 1.15)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Right section in the top 5 (recall@5), held-out questions", loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=3, bbox_to_anchor=(1, 1.02))
    fig.tight_layout()
    fig.savefig(R / "retrieval.png")


def load():
    rows = [r for r in csv.DictReader(open(R / "load.csv")) if r["label"] in ("prefix_on", "prefix_off")]
    series = [("prefix_on", "Prefix caching on", BLUE), ("prefix_off", "Prefix caching off", ORANGE)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2))
    for label, name, color in series:
        rs = [r for r in rows if r["label"] == label]
        users = [int(r["users"]) for r in rs]
        a1.plot(users, [float(r["tokens_per_s"]) for r in rs], "-o", color=color, lw=2, ms=5, label=name)
        a2.plot(users, [float(r["ttft_p50_s"]) for r in rs], "-o", color=color, lw=2, ms=5, label=name)
    for ax, title in ((a1, "Generated tokens/s"), (a2, "Median time to first token (s)")):
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 4, 8, 16], ["1", "4", "8", "16"])
        ax.set_xlabel("users asking at the same time")
        ax.set_title(title, loc="left")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#eeeeee")
    a1.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(R / "load.png")


if __name__ == "__main__":
    answers()
    retrieval()
    load()
