"""Hybrid retrieval over one document: dense (BGE) + sparse (BM25), fused with RRF.

Dense vectors catch paraphrases ("revenue" ~ "sales"); BM25 catches exact rare
terms (names, codes, numbers) that embeddings blur. Reciprocal Rank Fusion
merges the two rankings without needing to calibrate their score scales.
"""

from __future__ import annotations

import math
import threading
import time
import uuid
from collections import Counter, OrderedDict
from dataclasses import dataclass, field

import numpy as np

from .config import settings
from .embeddings import embed_passages, embed_query
from .text import Chunk, chunk_text, content_words, split_sentences


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=float)
        self.avg = float(self.len.mean()) if len(docs) else 0.0
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.tf))
        for i, tf in enumerate(self.tf):
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / (self.avg or 1))
            for q in query:
                f = tf.get(q)
                if f:
                    out[i] += self.idf.get(q, 0) * f * (self.k1 + 1) / (f + norm)
        return out


@dataclass
class Document:
    id: str
    text: str
    chunks: list[Chunk]
    chunk_vecs: np.ndarray
    doc_vec: np.ndarray
    bm25: BM25
    keyphrases: list[dict] = field(default_factory=list)
    clusters: list[dict] = field(default_factory=list)
    created: float = field(default_factory=time.time)

    @classmethod
    def build(cls, text: str) -> "Document":
        chunks = chunk_text(text)
        vecs = embed_passages([c.text for c in chunks])
        centroid = vecs.mean(axis=0)
        centroid /= np.linalg.norm(centroid) or 1
        bm25 = BM25([content_words(c.text) for c in chunks])
        return cls(uuid.uuid4().hex[:12], text, chunks, vecs, centroid.astype(np.float32), bm25)

    def search(self, query: str, k: int = 4, rrf_k: int = 60) -> list[dict]:
        dense = self.chunk_vecs @ embed_query(query)
        sparse = self.bm25.scores(content_words(query))
        fused = np.zeros(len(self.chunks))
        for scores in (dense, sparse):
            for rank, idx in enumerate(np.argsort(-scores)):
                fused[idx] += 1.0 / (rrf_k + rank + 1)
        top = np.argsort(-fused)[:k]
        return [
            {
                "chunk_id": int(i),
                "text": self.chunks[i].text,
                "start": self.chunks[i].start,
                "dense": round(float(dense[i]), 4),
                "bm25": round(float(sparse[i]), 3),
                "rrf": round(float(fused[i]), 5),
            }
            for i in top
        ]

    def central_context(self, max_chars: int) -> str:
        """Context compression for the LLM: keep the chunks closest to the document
        centroid (in original order) until the character budget is spent."""
        if len(self.text) <= max_chars:
            return self.text
        order = np.argsort(-(self.chunk_vecs @ self.doc_vec))
        keep, used = [], 0
        for i in order:
            n = len(self.chunks[i].text)
            if used + n > max_chars:
                continue
            keep.append(int(i))
            used += n
        return "\n…\n".join(self.chunks[i].text for i in sorted(keep))

    def extractive_summary(self, n: int = 4) -> list[str]:
        """LLM-free fallback: centroid-closest sentences, de-duplicated with MMR."""
        sents = [s for s in split_sentences(self.text) if 8 <= len(s.split()) <= 60][:400]
        if not sents:
            return [self.text[:400]]
        vecs = embed_passages(sents)
        rel = vecs @ self.doc_vec
        chosen = [int(np.argmax(rel))]
        while len(chosen) < min(n, len(sents)):
            red = (vecs @ vecs[chosen].T).max(axis=1)
            score = 0.7 * rel - 0.3 * red
            score[chosen] = -np.inf
            chosen.append(int(np.argmax(score)))
        return [sents[i] for i in sorted(chosen)]


class DocStore:
    """Tiny in-memory LRU. Stateless enough for a free single-instance deployment."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self._docs: OrderedDict[str, Document] = OrderedDict()
        self._lock = threading.Lock()

    def put(self, doc: Document) -> None:
        with self._lock:
            self._docs[doc.id] = doc
            self._docs.move_to_end(doc.id)
            while len(self._docs) > self.capacity:
                self._docs.popitem(last=False)

    def get(self, doc_id: str) -> Document | None:
        with self._lock:
            doc = self._docs.get(doc_id)
            if doc:
                self._docs.move_to_end(doc_id)
            return doc


store = DocStore(settings.max_docs_in_memory)
