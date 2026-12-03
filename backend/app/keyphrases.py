"""Semantic keyphrase extraction — a from-scratch, KeyBERT-style pipeline.

    1. Candidate mining   PatternRank: POS-tag runs (ADJ|NOUN|PROPN)* ending in a noun,
                          expanded to 1..N-grams, lemmatised for de-duplication
    2. Statistical prior  frequency + earliness + phrase-length, keeps the top K
    3. Embedding          candidates and document chunks share one BGE vector space
    4. Relevance          cosine(candidate, document centroid) blended with log-frequency
    5. MMR                Maximal Marginal Relevance trades relevance against redundancy
    6. Theme clustering   Ward agglomerative clustering on unit vectors (≈ cosine geometry)
    7. Semantic map       PCA → 2-D coordinates + nearest-neighbour edges for the UI
"""

from __future__ import annotations

import math
import os
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .config import settings
from .embeddings import embed_passages
from .text import STOPWORDS, phrase_segments, split_sentences


@dataclass
class Candidate:
    key: str
    surface: dict[str, int] = field(default_factory=dict)
    freq: int = 0
    first: float = 1.0  # relative position of first occurrence (0 = start)
    n: int = 1

    @property
    def display(self) -> str:
        return max(self.surface.items(), key=lambda kv: (kv[1], kv[0].islower()))[0]


def _valid_token(tok: str) -> bool:
    low = tok.lower()
    return low not in STOPWORDS and len(low) > 1 and not low.isdigit()


@lru_cache(maxsize=1)
def _nlp():
    """spaCy tagger + lemmatizer only (no parser/NER): ~10k words/sec on one CPU core.
    Skipped in LEAN_MODE (saves ~230 MB RAM); candidates then come from stop-word runs."""
    if settings.lean_mode:
        return None
    try:
        import spacy

        nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
        nlp.max_length = 2_000_000
        return nlp
    except Exception:  # noqa: BLE001 — model missing: fall back to stop-word runs
        return None


_HEAD = {"NOUN", "PROPN"}
_MOD = {"ADJ", "NOUN", "PROPN"}


def _runs_pos(sent_doc) -> list[list]:
    """Maximal (ADJ|NOUN|PROPN)* runs; hyphenated compounds (gold-coated) are kept intact."""
    runs, cur = [], []
    toks = list(sent_doc)
    i = 0
    while i < len(toks):
        t = toks[i]
        # Glue "a-b" back together when spaCy split it on the hyphen.
        if t.text == "-" and cur and not toks[i - 1].whitespace_ and i + 1 < len(toks) and toks[i + 1].pos_ in _MOD | {"VERB", "NUM"}:
            nxt = toks[i + 1]
            prev = cur.pop()
            cur.append((prev[0] + "-" + nxt.text, prev[1] + "-" + nxt.lower_, nxt.pos_ if nxt.pos_ in _MOD else "ADJ"))
            i += 2
            continue
        if t.pos_ in _MOD and any(ch.isalpha() for ch in t.text) and t.lower_ not in STOPWORDS and len(t.text) > 1:
            cur.append((t.text, t.lemma_.lower(), t.pos_))
        elif cur:
            runs.append(cur)
            cur = []
        i += 1
    if cur:
        runs.append(cur)
    return runs


def _singular(word: str) -> str:
    """Cheap plural folding for the tagger-free path: galaxies→galaxy, models→model."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is", "ics")):
        return word[:-1]
    return word


_VERBISH = re.compile(r"(?:ed|ly|ize|ise|izes|ises|ify)$")


@lru_cache(maxsize=2)
def _lexicon(name: str) -> frozenset[str]:
    """Word lists distilled from the POS-tagged Brown corpus by scripts/build_verb_lexicon.py:
    verbish.txt (mostly verbs/adverbs) and ambiguous.txt (noun-or-verb). A tagger, as data."""
    path = os.path.join(os.path.dirname(__file__), "data", name)
    try:
        with open(path, encoding="utf-8") as f:
            return frozenset(line.strip() for line in f if line.strip() and not line.startswith("#"))
    except OSError:
        return frozenset()


def _is_verbish(tok: str) -> bool:
    low = tok.lower()
    if low in _lexicon("verbish.txt"):
        return not tok.isupper()  # all-caps tokens are acronyms, not verbs
    return tok.islower() and len(tok) > 4 and _VERBISH.search(tok) is not None


def _runs_regex(sentence: str) -> list[list]:
    """Tagger-free fallback. Words that are mostly verbs/adverbs (corpus lexicon, or
    -ed/-ly/-ize suffixes) break a run, removing "researchers argued"-type fragments."""
    runs = []
    for seg in phrase_segments(sentence):
        cur = []
        for tok in seg:
            # "temperatures matter", "teams measure": a noun-or-verb word after a plural is a verb.
            after_plural = bool(cur) and _singular(cur[-1][0].lower()) != cur[-1][0].lower()
            verb_after_plural = after_plural and tok.islower() and tok in _lexicon("ambiguous.txt")
            if _valid_token(tok) and not _is_verbish(tok) and not verb_after_plural:
                cur.append((tok, _singular(tok.lower()), "PROPN" if tok[0].isupper() and cur else "NOUN"))
            elif cur:
                runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)
    return runs


def mine_candidates(text: str, max_ngram: int = 3) -> list[Candidate]:
    """PatternRank-style candidates: sub-spans of noun-phrase runs that END in a noun.
    Head nouns are lemmatised so 'galaxy' / 'galaxies' merge into one candidate."""
    sents = split_sentences(text)
    total = max(len(sents), 1)
    cands: dict[str, Candidate] = {}
    nlp = _nlp()
    docs = nlp.pipe(sents, batch_size=256) if nlp else None

    for si, sent in enumerate(sents):
        runs = _runs_pos(next(docs)) if docs is not None else _runs_regex(sent)
        for run in runs:
            for n in range(1, min(max_ngram + 1, len(run)) + 1):
                for i in range(len(run) - n + 1):
                    gram = run[i : i + n]
                    if gram[-1][2] not in _HEAD:
                        continue
                    if n > max_ngram and not all(g[2] == "PROPN" for g in gram):
                        continue  # only named entities may exceed the n-gram limit
                    if all(len(g[0]) < 3 for g in gram):
                        continue
                    surface = " ".join(g[0] for g in gram)
                    # Lemmatise only the head noun: "nearest neighbours" -> "nearest neighbour".
                    key = " ".join([*(g[0].lower() for g in gram[:-1]), gram[-1][1]])
                    c = cands.get(key)
                    if c is None:
                        c = cands[key] = Candidate(key=key, n=n, first=si / total)
                    c.freq += 1
                    c.surface[surface] = c.surface.get(surface, 0) + 1
    return list(cands.values())


def _prior(c: Candidate) -> float:
    return math.log1p(c.freq) * (1.0 + 0.6 * (1.0 - c.first)) * (1.0 + 0.35 * (c.n - 1))


def mmr(doc_vec: np.ndarray, cand_vecs: np.ndarray, relevance: np.ndarray, top_n: int, diversity: float) -> list[int]:
    """Maximal Marginal Relevance (Carbonell & Goldstein, 1998)."""
    lam = 1.0 - diversity
    sim = cand_vecs @ cand_vecs.T
    chosen = [int(np.argmax(relevance))]
    pool = set(range(len(relevance))) - set(chosen)
    while pool and len(chosen) < top_n:
        idx = np.fromiter(pool, dtype=int)
        redundancy = sim[np.ix_(idx, chosen)].max(axis=1)
        score = lam * relevance[idx] - (1 - lam) * redundancy
        best = int(idx[np.argmax(score)])
        chosen.append(best)
        pool.discard(best)
    return chosen


def ward_clusters(vecs: np.ndarray, k: int) -> np.ndarray:
    """Agglomerative clustering with Ward linkage, in plain numpy (n <= ~30 keyphrases).
    Merges the pair of clusters whose union least increases within-cluster variance:
        Δ(A,B) = |A||B| / (|A|+|B|) · ||μA − μB||²"""
    clusters = [[i] for i in range(len(vecs))]
    cents = [vecs[i].astype(np.float64) for i in range(len(vecs))]
    while len(clusters) > k:
        best, pair = np.inf, (0, 1)
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                na, nb = len(clusters[i]), len(clusters[j])
                d = na * nb / (na + nb) * float(np.sum((cents[i] - cents[j]) ** 2))
                if d < best:
                    best, pair = d, (i, j)
        i, j = pair
        na, nb = len(clusters[i]), len(clusters[j])
        cents[i] = (cents[i] * na + cents[j] * nb) / (na + nb)
        clusters[i] += clusters.pop(j)
        cents.pop(j)
    labels = np.empty(len(vecs), dtype=int)
    # Number clusters by size so cluster 0 is always the dominant theme.
    for rank, members in enumerate(sorted(clusters, key=len, reverse=True)):
        labels[members] = rank
    return labels


def _cluster(vecs: np.ndarray) -> np.ndarray:
    n = len(vecs)
    if n < 4:
        return np.zeros(n, dtype=int)
    return ward_clusters(vecs, int(np.clip(round(math.sqrt(n / 1.6)), 2, 6)))


def _project(vecs: np.ndarray, n_main: int) -> np.ndarray:
    """PCA to 2-D via SVD. The first n_main rows (selected keyphrases) are min-max scaled to
    fill [-1, 1] on each axis so the map uses its whole canvas; runner-ups are clipped."""
    if len(vecs) < 3:
        return np.zeros((len(vecs), 2))
    centered = vecs - vecs[:n_main].mean(axis=0)
    _, _, vt = np.linalg.svd(centered[:n_main] if n_main >= 3 else centered, full_matrices=False)
    xy = centered @ vt[:2].T
    lo, hi = xy[:n_main].min(axis=0), xy[:n_main].max(axis=0)
    span = np.where(hi - lo == 0, 1, hi - lo)
    return np.clip((xy - lo) / span * 2 - 1, -1.12, 1.12)


@dataclass
class ExtractionResult:
    keyphrases: list[dict]
    clusters: list[dict]
    dust: list[dict]
    edges: list[dict]
    candidate_count: int
    timings: dict[str, float]


def extract(
    text: str,
    doc_vec: np.ndarray,
    top_n: int = 12,
    diversity: float = 0.5,
    max_ngram: int = 3,
    max_candidates: int = 320,
) -> ExtractionResult:
    t: dict[str, float] = {}

    t0 = time.perf_counter()
    cands = mine_candidates(text, max_ngram=max_ngram)
    cands.sort(key=_prior, reverse=True)
    pool = cands[:max_candidates]
    t["candidates"] = time.perf_counter() - t0

    if not pool:
        return ExtractionResult([], [], [], [], 0, t)

    t0 = time.perf_counter()
    vecs = embed_passages([c.display for c in pool])
    t["embed_candidates"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    semantic = vecs @ doc_vec
    freq = np.array([math.log1p(c.freq) for c in pool])
    freq_norm = freq / (freq.max() or 1)
    relevance = 0.88 * semantic + 0.12 * freq_norm * semantic.max()
    # Length prior: lone common words ("instruments") are rarely good keyphrases unless repeated.
    relevance *= np.array([0.93 if c.n == 1 and c.freq < 3 else 1.0 for c in pool])
    chosen = mmr(doc_vec, vecs, relevance, min(top_n, len(pool)), diversity)
    t["mmr"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    sel_vecs = vecs[chosen]
    labels = _cluster(sel_vecs)

    # Stardust: strong runners-up that didn't make the cut, plotted faintly on the map.
    chosen_set = set(chosen)
    rest = [int(i) for i in np.argsort(-relevance) if int(i) not in chosen_set][: max(24, top_n * 2)]
    xy = _project(np.vstack([sel_vecs, vecs[rest]]), len(chosen))
    t["cluster_project"] = time.perf_counter() - t0

    s_min, s_max = float(semantic[chosen].min()), float(semantic[chosen].max())
    span = (s_max - s_min) or 1.0

    keyphrases = []
    for rank, (ci, lab) in enumerate(zip(chosen, labels)):
        c = pool[ci]
        keyphrases.append(
            {
                "id": rank,
                "phrase": c.display,
                "score": round(float(semantic[ci]), 4),
                "strength": round(0.35 + 0.65 * (float(semantic[ci]) - s_min) / span, 4),
                "count": c.freq,
                "ngram": c.n,
                "cluster": int(lab),
                "x": round(float(xy[rank, 0]), 4),
                "y": round(float(xy[rank, 1]), 4),
            }
        )
    # Order by relevance for display, keep MMR rank as id for stable colours.
    keyphrases.sort(key=lambda k: -k["score"])

    groups: dict[int, list[dict]] = defaultdict(list)
    for k in keyphrases:
        groups[k["cluster"]].append(k)
    clusters = [
        {"id": cid, "label": members[0]["phrase"].title(), "blurb": "", "phrases": [m["phrase"] for m in members]}
        for cid, members in sorted(groups.items())
    ]

    dust = [
        {"phrase": pool[ri].display, "score": round(float(semantic[ri]), 4),
         "x": round(float(xy[len(chosen) + j, 0]), 4), "y": round(float(xy[len(chosen) + j, 1]), 4)}
        for j, ri in enumerate(rest)
    ]

    # Constellation edges: each keyphrase links to its 2 nearest neighbours above a threshold.
    sim = sel_vecs @ sel_vecs.T
    np.fill_diagonal(sim, -1)
    edge_set: set[tuple[int, int]] = set()
    for i in range(len(chosen)):
        for j in np.argsort(-sim[i])[:2]:
            if sim[i, j] > 0.55:
                edge_set.add((min(i, int(j)), max(i, int(j))))
    edges = [{"a": a, "b": b, "w": round(float(sim[a, b]), 3)} for a, b in sorted(edge_set)]

    return ExtractionResult(keyphrases, clusters, dust, edges, len(cands), t)
