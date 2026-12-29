"""Milestone 7 offline verification: Gemini 3.5 Flash-Lite conversational AI,
streaming, Telugu/Tenglish script-purity guidance, history context, cancellation,
error classification, and zero hidden provider switching.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager

import httpx
import pytest

from freefall.config import Config
from freefall.conversation import ConversationResponder
from freefall.providers import _http, get_provider
from freefall.providers.base import Message
from freefall.providers.gemini import (
    DEFAULT_BASE_URL,
    GeminiProvider,
    build_payload,
    default_thinking,
)

MODEL = "gemini-3.5-flash-lite"
FAKE_KEY = "AIza" + "M7GeminiOfflineTestKey0123456789"


@contextmanager
def _mock_http(monkeypatch: pytest.MonkeyPatch, handler):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(_http, "client", lambda _url="": client)
    try:
        yield
    finally:
        asyncio.run(client.aclose())


def test_gemini_35_flash_lite_uses_minimal_thinking_and_exact_budget() -> None:
    thinking = default_thinking(MODEL)
    assert thinking == {"thinkingLevel": "minimal"}
    payload = build_payload([Message("user", "hello")], (), 256, thinking)
    assert payload["generationConfig"]["maxOutputTokens"] == 256
    assert payload["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "minimal"}


def test_multilingual_script_purity_instruction_and_history(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        sse = (
            'data: {"candidates":[{"content":{"parts":[{"text":"Process ante separate program; "}]}}]}\n\n'
            'data: {"candidates":[{"content":{"parts":[{"text":"thread ante adhe process lo sub-task."}]}}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse)

    with _mock_http(monkeypatch, handler):
        provider = GeminiProvider(MODEL, api_key=FAKE_KEY, base_url=DEFAULT_BASE_URL)
        responder = ConversationResponder(provider=provider, timeout_s=5.0, max_tokens=256)
        res = asyncio.run(
            responder.respond(
                "Process mariyu thread madhya difference cheppu",
                prior_history=[("user", "Hi DROP"), ("assistant", "Hi! Ela help cheyali?")],
                language="mixed",
            )
        )
    assert res.mode == "ai"
    assert res.language == "mixed"
    assert "Process ante separate program;" in res.text
    assert "thread ante" in res.text
    assert len(seen) == 1
    sys_text = seen[0]["systemInstruction"]["parts"][0]["text"]
    assert "never mix unrelated scripts" in sys_text.lower()
    assert "malayalam" in sys_text.lower()
    assert [c["role"] for c in seen[0]["contents"]] == ["user", "model", "user"]


def test_gemini_error_does_not_switch_provider_and_classifies_http_503(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert "generativelanguage.googleapis.com" in str(req.url)
        return httpx.Response(503, json={"error": {"message": "high demand"}})

    with _mock_http(monkeypatch, handler):
        provider = GeminiProvider(MODEL, api_key=FAKE_KEY, base_url=DEFAULT_BASE_URL)
        responder = ConversationResponder(provider=provider, timeout_s=5.0, max_tokens=128)
        res = asyncio.run(responder.respond("Explain async and await."))
    assert calls == 1
    assert res.mode == "ai_fallback_deterministic"
    assert res.error_code == "http_503"
    assert "phase=after_headers_no_token" in res.diagnostic
    assert FAKE_KEY not in res.text and FAKE_KEY not in res.diagnostic


def test_gemini_stream_cancellation_propagates_cleanly() -> None:
    class _HangingGemini:
        name = f"gemini:{MODEL}"
        supports_images = True
        supports_audio_in = True

        async def stream(self, messages, *, images=(), tools=(), max_tokens=256):
            await asyncio.sleep(30.0)
            yield "never"

    async def go() -> None:
        responder = ConversationResponder(provider=_HangingGemini(), timeout_s=10.0)
        task = asyncio.create_task(responder.respond("Explain compilers."))
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())


def test_explicit_provider_selection_keeps_default_and_nvidia_intact(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Config()
    assert cfg.provider != f"gemini:{MODEL}"
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-mock-m7")
    gem = get_provider(f"gemini:{MODEL}", cfg)
    nv = get_provider("nvidia:qwen/qwen4-35b-a3b", cfg)
    assert isinstance(gem, GeminiProvider) and gem.model == MODEL
    assert nv.vendor == "nvidia"
