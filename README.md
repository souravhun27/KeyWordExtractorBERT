---
title: Lumen
emoji: ✨
colorFrom: purple
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Lumen: semantic document intelligence

**Paste or drop any document. Lumen finds what it's really about with transformer embeddings, maps its themes as an interactive constellation, writes a grounded brief, and answers questions with clickable citations.**

![Lumen results view](docs/results.jpg)

It's a full NLP + GenAI pipeline built from first principles (not a wrapper around one library call), with a UI designed to feel like a product. Everything runs on **free tiers**: local ONNX embeddings, a free LLM API, and free hosting.

---

## What it does

| Feature | How it works |
|---|---|
| **Keyphrase extraction** | PatternRank-style: spaCy POS patterns `(ADJ\|NOUN\|PROPN)* NOUN` mine candidates → BGE embeddings → cosine similarity to the document centroid, blended with a frequency prior → **Maximal Marginal Relevance** for diversity |
| **Semantic constellation** | Ward agglomerative clustering groups keyphrases into themes; PCA projects the 384-d embeddings to 2-D; nearest-neighbour edges; runner-up candidates shown as stardust |
| **Themes named by an LLM** | Cluster members + a compressed context go to the LLM, which returns JSON labels and one-line descriptions |
| **AI brief (streaming)** | Context compression picks the chunks closest to the centroid, then the LLM streams a TL;DR, key insights and implications over SSE |
| **Chat with citations** | **Hybrid RAG**: dense (BGE) + sparse (BM25) retrieval fused with **Reciprocal Rank Fusion**; the answer cites `[n]` passages, and clicking one highlights the passage in the source text |
| **Works without any API key** | No LLM key → extractive summary (centroid + MMR over sentences) and retrieval-only answers. The core NLP never needs a network call |

Everything is linked: hovering a keyphrase lights it up on the map, in the ranked list and in the document lens at the same time.

## Architecture

```
                 ┌──────────────────────── React + Vite + Tailwind + Motion ───────────────────────┐
                 │ Composer · NLP pipeline timeline · Constellation (SVG) · Keyphrases · Themes   │
                 │ AI Brief (SSE stream) · Document lens (highlights) · Chat (SSE + citations)     │
                 └──────────────────────────────────────┬─────────────────────────────────────────┘
                                                        │ /api  (JSON + Server-Sent Events)
┌───────────────────────────────────────────── FastAPI ─┴──────────────────────────────────────────┐
│ text.py        clean → sentence split → sentence-aware chunking (overlap) → PDF/TXT/MD parsing    │
│ embeddings.py  BAAI/bge-small-en-v1.5 via fastembed (ONNX Runtime, CPU, no PyTorch)              │
│ keyphrases.py  POS candidates → embed → relevance → MMR → Ward clustering → PCA map → edges       │
│ rag.py         chunk index · BM25 · dense search · RRF fusion · context compression · LRU store  │
│ llm.py         streaming provider layer: Groq (free, Llama 3.3 70B) | Anthropic Claude | none     │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
```

**Design decisions worth asking about**

- **ONNX over PyTorch.** `fastembed` runs the same BGE model with no torch install, so the image is roughly 5× smaller and a cold start on free hardware takes seconds. The model is baked into the Docker image.
- **Why MMR?** Pure top-k by similarity returns near-duplicates ("galaxy", "galaxies", "early galaxies"). MMR trades relevance against redundancy with one tunable λ, which is the *Diversity* slider in the UI.
- **Why hybrid retrieval?** Embeddings blur exact tokens (names, codes, numbers) and BM25 misses paraphrases. RRF merges the two rankings without calibrating their score scales.
- **Context compression.** Free LLM tiers have tight tokens-per-minute limits, so long documents are reduced to the chunks closest to the document centroid before summarisation.
- **Graceful degradation.** Every GenAI feature has a local fallback, so the demo never breaks during an interview.

## Run locally

Requirements: Python 3.11, Node 20.19+.

```powershell
# 1. Backend
python -m venv .venv
.venv\Scripts\pip install -r backend/requirements.txt
copy backend\.env.example backend\.env   # paste a free Groq key (optional)
cd backend; ..\.venv\Scripts\python -m uvicorn app.main:app --port 8000 --reload
```

```powershell
# 2. Frontend (second terminal) — proxies /api to :8000
cd frontend; npm install; npm run dev
```

Open http://localhost:5173. Run the tests with `cd backend; ..\.venv\Scripts\python -m pytest`.

## Deploy for free

### Option A: one Hugging Face Space (recommended)

Free CPU Spaces give 2 vCPU and 16 GB RAM, which is plenty. The `Dockerfile` builds the UI and serves it from FastAPI on port 7860.

1. Create a free key at [console.groq.com](https://console.groq.com/keys) (optional, but needed for GenAI features).
2. Create a new Space at [huggingface.co/new-space](https://huggingface.co/new-space) and choose **Docker → Blank**.
3. In the Space's **Settings → Variables and secrets**, add the secret `GROQ_API_KEY`.
4. Push this repository to the Space:
   ```powershell
   git remote add space https://huggingface.co/spaces/<your-user>/lumen
   git push space main
   ```
   The YAML block at the top of this README is the Space configuration.
   If the push is rejected because of the screenshots in `docs/`, track images with Git LFS first: `git lfs install; git lfs track "*.jpg"; git add .gitattributes`.

Free Spaces sleep after about 48 hours without traffic and wake on the next visit.

### Option B: Vercel (UI) + Hugging Face Space (API)

Deploy the API as in Option A, then import `frontend/` into [Vercel](https://vercel.com) with the environment variable `VITE_API_URL=https://<your-user>-lumen.hf.space`. Set `CORS_ORIGINS=https://<your-app>.vercel.app` on the Space.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | none | Enables the free Groq LLM provider |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Any chat model Groq serves |
| `ANTHROPIC_API_KEY` | none | Use Claude instead (paid; uses the official SDK) |
| `ANTHROPIC_MODEL` | `claude-opus-5-5` | Claude model id |
| `LLM_PROVIDER` | auto | Force `groq`, `anthropic` or `none` |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Any fastembed text model |
| `MAX_CHARS` | `200000` | Input cap per document |
| `CORS_ORIGINS` | `*` | Comma-separated origins when the UI is hosted elsewhere |

## API

| Method | Path | Returns |
|---|---|---|
| `GET` | `/api/health` | Model and provider status |
| `POST` | `/api/extract-file` | Text from a PDF/TXT/MD upload |
| `POST` | `/api/analyze` | Keyphrases, clusters, 2-D map, edges, stats and per-stage timings |
| `POST` | `/api/themes` | LLM-named clusters (falls back to a heuristic) |
| `POST` | `/api/summary` | SSE stream of the brief |
| `POST` | `/api/chat` | SSE: retrieved `sources` first, then answer tokens |

Interactive docs are at `/docs` (FastAPI / OpenAPI).

## Tech stack

**NLP:** BGE-small-en-v1.5 · ONNX Runtime (fastembed) · spaCy · MMR · Ward clustering · PCA · BM25 · RRF
**GenAI:** Llama 3.3 70B on Groq (free) or Claude · streaming SSE · grounded prompting with citations
**Backend:** FastAPI · Pydantic · NumPy · scikit-learn
**Frontend:** React 19 · TypeScript · Vite · Tailwind CSS v4 · Motion · Lucide
