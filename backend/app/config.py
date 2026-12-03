"""Runtime configuration, read once from environment variables.

Everything has a free-tier-friendly default so the app boots with zero setup:
  * Embeddings run locally on CPU via ONNX (no API, no GPU, no torch).
  * The LLM layer is optional. With no key, Lumen falls back to fully
    local extractive summaries and retrieval-only answers.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _load_dotenv() -> None:
    """Minimal .env loader (KEY=VALUE lines) so local dev needs no extra package."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    if not os.path.isfile(path):
        return
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, val = line.partition("=")
            os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


_load_dotenv()


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


@dataclass(frozen=True)
class Settings:
    # Local embedding model (ONNX via fastembed). 384-dim, ~67 MB, strong MTEB scores.
    embed_model: str = field(default_factory=lambda: _env("EMBED_MODEL", "BAAI/bge-small-en-v1.5"))

    # LLM provider: "gemini" or "groq" (free tiers, OpenAI-compatible), "anthropic", or "none".
    # Auto-detected from whichever key is present (in that order) when LLM_PROVIDER is unset.
    gemini_api_key: str = field(default_factory=lambda: _env("GEMINI_API_KEY"))
    gemini_model: str = field(default_factory=lambda: _env("GEMINI_MODEL", "gemini-2.5-flash"))
    gemini_base_url: str = field(
        default_factory=lambda: _env("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai")
    )
    # Optional: "none" | "low" | "medium" | "high" — how much the model thinks before answering.
    gemini_reasoning_effort: str = field(default_factory=lambda: _env("GEMINI_REASONING_EFFORT").lower())

    groq_api_key: str = field(default_factory=lambda: _env("GROQ_API_KEY"))
    groq_model: str = field(default_factory=lambda: _env("GROQ_MODEL", "llama-3.3-70b-versatile"))
    groq_base_url: str = field(default_factory=lambda: _env("GROQ_BASE_URL", "https://api.groq.com/openai/v1"))

    anthropic_api_key: str = field(default_factory=lambda: _env("ANTHROPIC_API_KEY"))
    anthropic_model: str = field(default_factory=lambda: _env("ANTHROPIC_MODEL", "claude-opus-5-5"))

    provider_override: str = field(default_factory=lambda: _env("LLM_PROVIDER").lower())

    # LEAN_MODE=1 targets 512 MB hosts (Render/Koyeb free tiers): no spaCy, small embedding
    # batches, no ONNX memory arena, smaller input cap and document cache.
    lean_mode: bool = os.getenv("LEAN_MODE", "0").strip().lower() in {"1", "true", "yes", "on"}

    max_chars: int = int(os.getenv("MAX_CHARS") or (60000 if lean_mode else 200000))
    max_docs_in_memory: int = int(os.getenv("MAX_DOCS") or (8 if lean_mode else 64))
    embed_batch_size: int = 8 if lean_mode else 64
    cors_origins: str = field(default_factory=lambda: _env("CORS_ORIGINS", "*"))

    @property
    def provider(self) -> str:
        if self.provider_override in {"gemini", "groq", "anthropic", "none"}:
            return self.provider_override
        if self.gemini_api_key:
            return "gemini"
        if self.groq_api_key:
            return "groq"
        if self.anthropic_api_key:
            return "anthropic"
        return "none"

    @property
    def llm_model(self) -> str:
        return {"gemini": self.gemini_model, "groq": self.groq_model, "anthropic": self.anthropic_model}.get(
            self.provider, ""
        )


settings = Settings()
