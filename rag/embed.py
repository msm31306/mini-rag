"""Sentence embeddings with bge-small-en-v1.5 (33M parameters, 384 dimensions).

The model card's recipe: take the [CLS] token's last hidden state and
L2-normalize it. Queries may get an instruction prefix; documents never do.
"""

from __future__ import annotations

import threading

import numpy as np
import torch

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def pick_device(name: str = "auto") -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Embedder:
    def __init__(self, model: str, device: str = "auto", max_length: int = 512):
        from transformers import AutoModel, AutoTokenizer

        self.device = pick_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModel.from_pretrained(model).to(self.device).eval()
        self.max_length = max_length
        self.dim = self.model.config.hidden_size
        self._lock = threading.Lock()  # one GPU, one batch at a time

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=True).input_ids)

    @torch.inference_mode()
    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        out = []
        with self._lock:
            for i in range(0, len(texts), batch_size):
                batch = self.tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                                       max_length=self.max_length, return_tensors="pt").to(self.device)
                cls = self.model(**batch).last_hidden_state[:, 0]
                out.append(torch.nn.functional.normalize(cls.float(), dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.dim), dtype=np.float32)

    def encode_query(self, question: str, prefix: bool = True) -> np.ndarray:
        return self.encode([(QUERY_PREFIX if prefix else "") + question])[0]
