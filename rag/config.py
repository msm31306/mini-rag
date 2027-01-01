"""Settings, read once from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env(name: str, default):
    raw = os.getenv(name)
    if raw is None:
        return default
    if isinstance(default, bool):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return type(default)(raw)


@dataclass(frozen=True)
class Settings:
    llm_url: str = "http://127.0.0.1:8000"  # mini-vllm
    llm_name: str = "Qwen2.5-1.5B-Instruct"  # only shown in the UI
    vectordb_url: str = "http://127.0.0.1:8100"  # mini-vectordb
    collection: str = "pydocs"
    data_dir: str = "data"  # meta.json and forgotten.json
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_device: str = "auto"
    query_prefix: bool = True  # bge's "Represent this sentence..." instruction on queries
    candidates: int = 30  # hits taken from each retriever before fusion
    top_k: int = 5  # sources given to the model
    rrf_k: int = 60
    ef: int = 128
    max_tokens: int = 512
    # Refuse without calling the model when the best vector match is weaker than this
    # (cosine similarity, 0 = never). run.sh sets 0.72, chosen on the tuning questions;
    # tests keep 0 so fake embeddings never trip it. See README.
    min_similarity: float = 0.0
    # POST /api/forget needs "Authorization: Bearer <this>". Empty = the endpoint is off.
    forget_token: str = ""
    docs_base: str = "https://docs.python.org/3.13/"

    @classmethod
    def from_env(cls) -> Settings:
        d = cls()
        return cls(**{f: _env("RAG_" + f.upper(), getattr(d, f)) for f in cls.__dataclass_fields__})
