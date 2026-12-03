import asyncio
import json

import httpx
import pytest

from app import llm

SSE = (
    'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
    'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
    'data: {"choices":[{"delta":{"content":", world"}}]}\n\n'
    "data: [DONE]\n\n"
)


@pytest.fixture
def fake_api(monkeypatch):
    """Route the provider's HTTP calls to an in-memory handler and patch frozen settings."""
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, text=SSE, headers={"content-type": "text/event-stream"})

    real = httpx.AsyncClient
    monkeypatch.setattr(llm.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))

    originals = {}

    def configure(**values):
        for k, v in values.items():
            originals.setdefault(k, getattr(llm.settings, k))
            object.__setattr__(llm.settings, k, v)  # Settings is a frozen dataclass

    yield seen, configure
    for k, v in originals.items():
        object.__setattr__(llm.settings, k, v)


def _collect() -> str:
    async def run():
        return [t async for t in llm.stream("sys", [{"role": "user", "content": "hi"}], 50)]

    return "".join(asyncio.run(run()))


def test_gemini_stream(fake_api):
    seen, configure = fake_api
    configure(provider_override="", gemini_api_key="g-key", gemini_reasoning_effort="low")
    assert llm.settings.provider == "gemini"  # auto-detected from the key
    assert _collect() == "Hello, world"
    assert seen["url"].startswith("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions")
    assert seen["auth"] == "Bearer g-key"
    assert seen["body"]["model"] == llm.settings.gemini_model
    assert seen["body"]["reasoning_effort"] == "low"
    assert seen["body"]["messages"][0] == {"role": "system", "content": "sys"}


def test_groq_stream(fake_api):
    seen, configure = fake_api
    configure(provider_override="groq", groq_api_key="test-key")
    assert _collect() == "Hello, world"
    assert seen["url"].startswith("https://api.groq.com/openai/v1/chat/completions")
    assert seen["auth"] == "Bearer test-key"
    assert "reasoning_effort" not in seen["body"]
