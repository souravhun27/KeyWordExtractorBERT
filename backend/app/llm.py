"""Provider-agnostic streaming LLM layer.

* groq       — free tier, Llama 3.3 70B on LPUs (~300 tok/s). OpenAI-compatible REST.
* anthropic  — Claude via the official Anthropic SDK (paid, optional).
* none       — the app still works; callers use local extractive fallbacks.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator

import httpx

from .config import settings


class LLMError(RuntimeError):
    pass


def enabled() -> bool:
    return settings.provider != "none"


async def stream(system: str, messages: list[dict], max_tokens: int = 1200, temperature: float = 0.3) -> AsyncIterator[str]:
    if settings.provider == "groq":
        async for tok in _groq_stream(system, messages, max_tokens, temperature):
            yield tok
    elif settings.provider == "anthropic":
        async for tok in _anthropic_stream(system, messages, max_tokens):
            yield tok
    else:
        raise LLMError("No LLM provider configured")


async def complete(system: str, messages: list[dict], max_tokens: int = 800) -> str:
    return "".join([t async for t in stream(system, messages, max_tokens, temperature=0.2)])


async def complete_json(system: str, prompt: str, max_tokens: int = 900) -> dict:
    raw = await complete(system + "\nRespond with a single valid JSON object and nothing else.",
                         [{"role": "user", "content": prompt}], max_tokens)
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        raise LLMError("Model did not return JSON")
    return json.loads(match.group(0))


# --------------------------------------------------------------------------- groq
async def _groq_stream(system, messages, max_tokens, temperature) -> AsyncIterator[str]:
    payload = {
        "model": settings.groq_model,
        "messages": [{"role": "system", "content": system}, *messages],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    headers = {"Authorization": f"Bearer {settings.groq_api_key}"}
    async with httpx.AsyncClient(timeout=httpx.Timeout(60, connect=10)) as client:
        async with client.stream("POST", f"{settings.groq_base_url}/chat/completions", json=payload, headers=headers) as r:
            if r.status_code != 200:
                body = (await r.aread()).decode(errors="ignore")[:300]
                raise LLMError(f"Groq {r.status_code}: {body}")
            async for line in r.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:].strip()
                if data == "[DONE]":
                    break
                try:
                    delta = json.loads(data)["choices"][0]["delta"].get("content")
                except (KeyError, IndexError, json.JSONDecodeError):
                    continue
                if delta:
                    yield delta


# ---------------------------------------------------------------------- anthropic
_anthropic_client = None


def _anthropic():
    global _anthropic_client
    if _anthropic_client is None:
        import anthropic

        _anthropic_client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
    return _anthropic_client


async def _anthropic_stream(system, messages, max_tokens) -> AsyncIterator[str]:
    import anthropic

    try:
        async with _anthropic().beta.messages.stream(
            model=settings.anthropic_model,
            max_tokens=max(max_tokens, 4000),
            system=system,
            messages=messages,
            output_config={"effort": "low"},  # short grounded answers: favour latency
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",  # re-run on a fallback model if a request is declined
        ) as s:
            async for text in s.text_stream:
                yield text
            final = await s.get_final_message()
            if final.stop_reason == "refusal":
                yield "\n\n_The model declined to answer this request._"
    except anthropic.RateLimitError as e:
        raise LLMError("Anthropic rate limit reached, try again shortly") from e
    except anthropic.APIStatusError as e:
        raise LLMError(f"Anthropic {e.status_code}: {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise LLMError("Could not reach Anthropic API") from e
