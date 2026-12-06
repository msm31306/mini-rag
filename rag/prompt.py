"""The prompt. Shared text first (system prompt), then excerpts, then the question,
so mini-vllm's prefix cache can reuse the part every request has in common.

v1 (rules only) made Qwen2.5-1.5B cite in 2 of 30 tuning answers and refuse 0 of 3
out-of-scope questions. Small models follow a worked example much better than
a list of rules, so v2 showed one answer with citations and one refusal, and
repeats the two key rules right after the question, where the model reads last.
v2 cited far more (precision 0.25 -> 0.62) but refused 2 of 27 answerable
questions, so v3 drops the refusal example. Off-topic questions are mostly
caught before the model by the similarity gate (see app.py).
"""

from __future__ import annotations

from rag.retrieve import Hit

REFUSAL = "The Python docs I searched don't cover this."

SYSTEM = f"""You answer questions about Python 3.13 using numbered excerpts from the \
official Python documentation. Use only what the excerpts say.

How to answer:
1. Write 1 to 4 short sentences. Add a short code example only if it helps.
2. End every sentence with the number of the excerpt it comes from, like [1] or [2].
3. If the excerpts do not answer the question, reply with exactly this sentence and nothing else: {REFUSAL}
4. Plain text only: no headings, no bold, no greeting.

Example
Excerpts:
[1] library/math.html#math.sqrt
math.sqrt(x): Return the square root of x.
[2] library/math.html#math.isqrt
math.isqrt(n): Return the integer square root of the nonnegative integer n. This is the floor of the exact square root of n.
Question: How do I get the integer square root of a number?
Answer: Use math.isqrt(n), which returns the integer square root of a nonnegative integer n [2]. It is the floor of the exact square root [2]. For a float result, use math.sqrt(x) [1]."""

REMINDER = ("Answer in 1 to 4 sentences, each ending with the number of its excerpt, like [1]. "
            f"If the excerpts don't answer the question, reply exactly: {REFUSAL}")


def build_messages(question: str, hits: list[Hit]) -> list[dict]:
    excerpts = "\n\n".join(f"[{i}] {h.chunk.url}\n{h.chunk.text}" for i, h in enumerate(hits, start=1))
    user = f"Excerpts:\n\n{excerpts}\n\nQuestion: {question.strip()}\n\n{REMINDER}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def build_messages_no_rag(question: str) -> list[dict]:
    """Baseline: the same model with no excerpts."""
    return [{"role": "system", "content": "You answer questions about Python 3.13. Be brief. "
             f"If you do not know, reply with exactly: {REFUSAL}"},
            {"role": "user", "content": question.strip()}]
