"""Sentence embeddings on CPU through ONNX Runtime (fastembed).

Why fastembed instead of sentence-transformers: no PyTorch dependency, so the
Docker image is ~5x smaller and cold starts on free hosting are seconds, not
minutes. Same BERT-family models, quantised ONNX graphs.
"""

from __future__ import annotations

import os
import threading
from functools import lru_cache

import numpy as np

from .config import settings

_lock = threading.Lock()


@lru_cache(maxsize=1)
def _model():
    from fastembed import TextEmbedding

    cache_dir = os.getenv("FASTEMBED_CACHE_PATH") or os.path.join(
        os.path.dirname(os.path.dirname(__file__)), ".cache", "fastembed"
    )
    extra = {"enable_cpu_mem_arena": False} if settings.lean_mode else {}
    return TextEmbedding(model_name=settings.embed_model, cache_dir=cache_dir, **extra)


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


def embed_passages(texts: list[str], batch_size: int | None = None) -> np.ndarray:
    """Embed documents / candidate phrases. Returns L2-normalised (n, d)."""
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    with _lock:
        vecs = list(_model().passage_embed(texts, batch_size=batch_size or settings.embed_batch_size))
    return _normalize(np.vstack(vecs))


def embed_query(text: str) -> np.ndarray:
    """Embed a search query (BGE uses an instruction prefix for queries)."""
    with _lock:
        vec = next(iter(_model().query_embed(text)))
    return _normalize(np.asarray(vec)[None, :])[0]


def warmup() -> None:
    embed_passages(["warm up"])
