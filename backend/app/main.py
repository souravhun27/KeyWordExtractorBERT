"""Lumen API — semantic document intelligence."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import llm
from .config import settings
from .embeddings import warmup
from .keyphrases import _nlp, extract
from .rag import Document, store
from .text import clean, extract_file, split_sentences

log = logging.getLogger("lumen")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(_: FastAPI):
    t0 = time.perf_counter()
    await asyncio.gather(asyncio.to_thread(warmup), asyncio.to_thread(_nlp))
    log.info("embedding model %s ready in %.1fs · llm=%s %s · lean=%s", settings.embed_model,
             time.perf_counter() - t0, settings.provider, settings.llm_model, settings.lean_mode)
    yield


app = FastAPI(title="Lumen API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",")],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------ schemas
class AnalyzeIn(BaseModel):
    text: str = Field(min_length=40)
    top_n: int = Field(12, ge=3, le=30)
    diversity: float = Field(0.5, ge=0.0, le=1.0)
    max_ngram: int = Field(3, ge=1, le=4)


class DocIn(BaseModel):
    doc_id: str


class ChatTurn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str


class ChatIn(BaseModel):
    doc_id: str
    question: str = Field(min_length=1, max_length=2000)
    history: list[ChatTurn] = []


def _doc(doc_id: str) -> Document:
    doc = store.get(doc_id)
    if not doc:
        raise HTTPException(404, "Document expired from memory — please analyze it again.")
    return doc


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def _sse_response(gen: AsyncIterator[str]) -> StreamingResponse:
    return StreamingResponse(gen, media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ------------------------------------------------------------------ routes
@app.get("/api/health")
def health():
    return {"ok": True, "embed_model": settings.embed_model, "lean_mode": settings.lean_mode, "llm": {
        "enabled": llm.enabled(), "provider": settings.provider, "model": settings.llm_model}}


@app.post("/api/extract-file")
async def extract_upload(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > 15 * 1024 * 1024:
        raise HTTPException(413, "File too large (15 MB max)")
    try:
        text, pages = await asyncio.to_thread(extract_file, file.filename or "upload.txt", data)
    except Exception as e:  # noqa: BLE001 — surface parser failures to the user
        raise HTTPException(422, f"Could not read file: {e}") from e
    text = clean(text)
    if len(text) < 40:
        raise HTTPException(422, "No readable text found (scanned PDFs are not supported).")
    return {"filename": file.filename, "pages": pages, "text": text[: settings.max_chars]}


@app.post("/api/analyze")
def analyze(body: AnalyzeIn):
    t_all = time.perf_counter()
    full = clean(body.text)
    text = full[: settings.max_chars]

    t0 = time.perf_counter()
    doc = Document.build(text)
    t_index = time.perf_counter() - t0

    res = extract(text, doc.doc_vec, top_n=body.top_n, diversity=body.diversity, max_ngram=body.max_ngram)
    doc.keyphrases, doc.clusters = res.keyphrases, res.clusters
    store.put(doc)

    n_words = len(text.split())
    timings = {"chunk_embed": t_index, **res.timings, "total": time.perf_counter() - t_all}
    return {
        "doc_id": doc.id,
        "text": text,
        "keyphrases": res.keyphrases,
        "clusters": res.clusters,
        "dust": res.dust,
        "edges": res.edges,
        "stats": {
            "words": n_words,
            "sentences": len(split_sentences(text)),
            "chunks": len(doc.chunks),
            "candidates": res.candidate_count,
            "reading_minutes": max(1, round(n_words / 230)),
            "candidate_method": "pos" if _nlp() is not None else "stopword-runs",
            "truncated": len(full) > settings.max_chars,
            "timings_ms": {k: round(v * 1000, 1) for k, v in timings.items()},
        },
        "llm": {"enabled": llm.enabled(), "provider": settings.provider, "model": settings.llm_model},
    }


THEMES_SYSTEM = (
    "You name themes discovered by a clustering algorithm over a document's keyphrases. "
    "For each cluster give a crisp 2-4 word Title Case label and a one-sentence blurb (max 18 words) "
    "explaining what that theme covers in THIS document."
)


@app.post("/api/themes")
async def themes(body: DocIn):
    doc = _doc(body.doc_id)
    if not llm.enabled() or not doc.clusters:
        return {"clusters": doc.clusters, "source": "heuristic"}
    listing = "\n".join(f'cluster {c["id"]}: {", ".join(c["phrases"])}' for c in doc.clusters)
    prompt = (f"Document excerpt:\n\"\"\"\n{doc.central_context(3500)}\n\"\"\"\n\nClusters:\n{listing}\n\n"
              'Return {"themes": [{"id": <int>, "label": "...", "blurb": "..."}]}')
    try:
        data = await llm.complete_json(THEMES_SYSTEM, prompt)
        by_id = {int(t["id"]): t for t in data.get("themes", []) if "id" in t}
        for c in doc.clusters:
            if c["id"] in by_id:
                c["label"] = str(by_id[c["id"]].get("label", c["label"]))[:40]
                c["blurb"] = str(by_id[c["id"]].get("blurb", ""))[:160]
        return {"clusters": doc.clusters, "source": "llm"}
    except Exception as e:  # noqa: BLE001 — themes are cosmetic; never fail the page
        log.warning("theme labelling failed: %s", e)
        return {"clusters": doc.clusters, "source": "heuristic"}


SUMMARY_SYSTEM = (
    "You are a sharp analyst writing a briefing about a document. Be faithful to the text; never invent facts.\n"
    "Format exactly in Markdown:\n"
    "**TL;DR —** one sentence, max 30 words.\n\n"
    "### Key insights\n- 3 to 5 bullets, each one concrete sentence; bold the key term at the start.\n\n"
    "### Why it matters\nTwo sentences on implications or the author's stance."
)


@app.post("/api/summary")
async def summary(body: DocIn):
    doc = _doc(body.doc_id)

    async def gen():
        t0 = time.perf_counter()
        if not llm.enabled():
            yield _sse({"type": "meta", "mode": "extractive"})
            sents = await asyncio.to_thread(doc.extractive_summary, 4)
            md = "**Extractive summary** — the most central sentences, chosen by embedding similarity to the document centroid with MMR de-duplication.\n\n" + "\n".join(f"- {s}" for s in sents)
            for piece in re.findall(r"\S+\s*", md):
                yield _sse({"type": "token", "text": piece})
                await asyncio.sleep(0.008)
        else:
            yield _sse({"type": "meta", "mode": "llm", "model": settings.llm_model})
            kp = ", ".join(k["phrase"] for k in doc.keyphrases[:12])
            prompt = f"Keyphrases detected: {kp}\n\nDocument:\n\"\"\"\n{doc.central_context(14000)}\n\"\"\""
            try:
                async for tok in llm.stream(SUMMARY_SYSTEM, [{"role": "user", "content": prompt}], 700):
                    yield _sse({"type": "token", "text": tok})
            except Exception as e:  # noqa: BLE001
                log.warning("summary failed: %s", e)
                yield _sse({"type": "error", "message": str(e)})
        yield _sse({"type": "done", "ms": round((time.perf_counter() - t0) * 1000)})

    return _sse_response(gen())


CHAT_SYSTEM = (
    "You answer questions about a single document using ONLY the numbered passages provided. "
    "Cite passages inline like [1] or [2][3] right after the claim they support. "
    "If the passages don't contain the answer, say so plainly and suggest what the document does cover. "
    "Be concise: 2-6 sentences or a short list. Use Markdown."
)


@app.post("/api/chat")
async def chat(body: ChatIn):
    doc = _doc(body.doc_id)

    async def gen():
        t0 = time.perf_counter()
        hits = await asyncio.to_thread(doc.search, body.question, 4)
        yield _sse({"type": "sources", "sources": hits, "retrieval_ms": round((time.perf_counter() - t0) * 1000, 1)})
        if not llm.enabled():
            text = ("_No LLM key configured — showing retrieval only._ The passages below are the "
                    "best matches from hybrid search (dense BGE + BM25, fused with RRF).")
            yield _sse({"type": "token", "text": text})
        else:
            context = "\n\n".join(f"[{i + 1}] {h['text']}" for i, h in enumerate(hits))
            history = [{"role": t.role, "content": t.content[:2000]} for t in body.history[-6:]]
            messages = [*history, {"role": "user", "content": f"Passages:\n{context}\n\nQuestion: {body.question}"}]
            try:
                async for tok in llm.stream(CHAT_SYSTEM, messages, 600):
                    yield _sse({"type": "token", "text": tok})
            except Exception as e:  # noqa: BLE001
                log.warning("chat failed: %s", e)
                yield _sse({"type": "error", "message": str(e)})
        yield _sse({"type": "done", "ms": round((time.perf_counter() - t0) * 1000)})

    return _sse_response(gen())


# ------------------------------------------------------- static frontend (single-container deploy)
STATIC_DIR = Path(os.getenv("STATIC_DIR", Path(__file__).resolve().parents[2] / "frontend" / "dist"))
if STATIC_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=STATIC_DIR / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        target = STATIC_DIR / path
        if path and target.is_file() and STATIC_DIR in target.resolve().parents:
            return FileResponse(target)
        return FileResponse(STATIC_DIR / "index.html")
