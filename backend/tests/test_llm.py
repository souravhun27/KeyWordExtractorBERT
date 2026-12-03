import asyncio

import httpx

from app import llm


def test_groq_stream_parses_sse(monkeypatch):
    body = (
        'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":", world"}}]}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        assert request.headers["authorization"] == "Bearer test-key"
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    real = httpx.AsyncClient
    monkeypatch.setattr(llm.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    original = llm.settings.groq_api_key
    object.__setattr__(llm.settings, "groq_api_key", "test-key")  # Settings is a frozen dataclass

    async def run():
        return [t async for t in llm._groq_stream("sys", [{"role": "user", "content": "hi"}], 50, 0.2)]

    try:
        assert "".join(asyncio.run(run())) == "Hello, world"
    finally:
        object.__setattr__(llm.settings, "groq_api_key", original)
