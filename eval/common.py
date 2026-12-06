"""Shared helpers for the eval scripts."""

from __future__ import annotations

import json
import re
from pathlib import Path

EVAL = Path(__file__).resolve().parent


def load_questions(split: str | None = None) -> list[dict]:
    qs = [json.loads(line) for line in (EVAL / "questions.jsonl").read_text().splitlines() if line.strip()]
    return [q for q in qs if split in (None, "all", q["split"])]


def matches(pattern: str | None, text: str) -> bool:
    return bool(pattern) and re.search(pattern, text, re.I) is not None
