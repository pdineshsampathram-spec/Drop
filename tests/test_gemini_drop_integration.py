"""Stage 6 offline unit and integration tests for DROP's native GeminiProvider.

Strictly offline: uses httpx.MockTransport and locally generated in-memory
synthetic JPEG/PNG bytes only. Zero live Gemini/NVIDIA/Sarvam requests.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
from contextlib import contextmanager

import httpx
import pytest
from PIL import Image, ImageDraw

from freefall.config import Config
from freefall.conversation import ConversationResponder
from freefall.intent_router import IntentRouter
from freefall.providers import _http, get_provider
from freefall.providers.base import ProviderError
from freefall.providers.gemini import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    THINKING_HEADROOM,
    GeminiProvider,
    build_payload,
    resolve_model,
)
from freefall.server.session import Session
from freefall.types import Frame, Message

FAKE_KEY = "AIza" + "MockGeminiKeyForTestingOnly0123456"  # runtime synthetic value, not a real key


def _synthetic_jpeg() -> bytes:
    img = Image.new("RGB", (64, 64), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.ellipse((16, 16, 48, 48), fill=(220, 40, 40))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


class _PngFrame(Frame):
    @property
    def mime(self) -> str:
        return "image/png"


def _synthetic_png() -> bytes:
    img = Image.new("RGB", (32, 32), (20, 120, 220))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class _FakeWS:
    def __init__(self) -> None:
        self.events: list[dict] = []

    async def send(self, payload: str | bytes) -> None:
        if isinstance(payload, str):
            self.events.append(json.loads(payload))


@contextmanager
def _mock_http(monkeypatch: pytest.MonkeyPatch, handler):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(_http, "client", lambda _url="": client)
    try:
        yield
    finally:
        asyncio.run(client.aclose())


def test_init_resolve_model_and_missing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    assert DEFAULT_MODEL == "gemini-4-hydrogen"
    assert resolve_model("") == DEFAULT_MODEL
    assert resolve_model("models/gemini-3.8-flash") == "gemini-3.8-flash"

    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash")
    assert resolve_model("") == "gemini-3.8-flash"
    assert resolve_model("gemini-4-hydrogen") == "gemini-4-hydrogen"

    p = GeminiProvider("", api_key=None)
    assert p.model == "gemini-3.8-flash"
    assert p.vendor == "gemini"
    assert p.name == "gemini:gemini-3.8-flash"
    assert p.supports_images is True
    assert p.base_url == DEFAULT_BASE_URL

    with pytest.raises(ProviderError, match="GEMINI_API_KEY"):
        p.headers()

    async def call_empty_key() -> None:
        async for _ in p.stream([Message("user", "hi")]):
            pass

    with pytest.raises(ProviderError, match="GEMINI_API_KEY"):
        asyncio.run(call_empty_key())

    with pytest.raises(ProviderError, match="GEMINI_API_KEY"):
        asyncio.run(p.complete([Message("user", "hi")]))

    p_no_url = GeminiProvider(DEFAULT_MODEL, api_key=FAKE_KEY, base_url="")
    with pytest.raises(ProviderError, match="no base URL"):
        asyncio.run(p_no_url.complete([Message("user", "hi")]))


def test_auth_headers_redaction_and_native_payload_with_history() -> None:
    p = GeminiProvider(DEFAULT_MODEL, api_key=FAKE_KEY)
    h = p.headers()
    assert h["x-goog-api-key"] == FAKE_KEY
    assert "authorization" not in {k.lower() for k in h}

    msgs = [
        Message("system", "Be concise."),
        Message("user", "Hello"),
        Message("assistant", "Hi there!"),
        Message("user", "How are you?"),
    ]
    payload = build_payload(msgs, [], max_tokens=200, thinking=p.thinking)
    assert payload["systemInstruction"] == {"parts": [{"text": "Be concise."}]}
    assert [c["role"] for c in payload["contents"]] == ["user", "model", "user"]
    assert payload["contents"][-1]["parts"] == [{"text": "How are you?"}]
    assert payload["generationConfig"]["maxOutputTokens"] == 200 + THINKING_HEADROOM
    assert payload["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}


def test_complete_text_unicode_usage_and_thought_filtering(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "internal thought", "thought": True},
                                {"text": "నమస్కారం! I can help in తెలుగు and Tenglish."},
                            ]
                        },
                        "finishReason": "MAX_TOKENS",
                    }
                ],
                "usageMetadata": {"promptTokenCount": 42, "candidatesTokenCount": 18},
            },
        )

    with _mock_http(monkeypatch, handler):
        p = GeminiProvider(DEFAULT_MODEL, api_key=FAKE_KEY)
        reply = asyncio.run(p.complete([Message("system", "sys"), Message("user", "నమస్కారం, help cheyi")]))
    assert reply == "నమస్కారం! I can help in తెలుగు and Tenglish."
    assert "internal thought" not in reply
    assert len(seen) == 1
    assert seen[0].url.path == f"/v1beta/models/{DEFAULT_MODEL}:generateContent"
    assert seen[0].headers["x-goog-api-key"] == FAKE_KEY
    assert p.timing.input_tokens == 42
    assert p.timing.output_tokens == 18
    assert p.timing.truncated is True
    assert p.timing.headers_at is not None and p.timing.first_token_at is not None and p.timing.done_at is not None


def test_stream_sse_chunk_boundaries_thought_filter_and_unicode(monkeypatch: pytest.MonkeyPatch) -> None:
    chunks = [
        'data: {"candidates":[{"content":{"parts":[{"text":"hidden","thought":true}]}}]}\n\n',
        'data: {"candidates":[{"content":{"parts":[{"text":"తెలుగు "}]}}]}\n\n',
        'data: {"candidates":[{"content":{"parts":[{"text":"and Tenglish ok!"}]}}],',
        '"usageMetadata":{"promptTokenCount":30,"candidatesTokenCount":9}}\n\n',
        "data: [DONE]\n\n",
    ]

    class _ChunkedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for c in chunks:
                yield c.encode("utf-8")

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path == f"/v1beta/models/{DEFAULT_MODEL}:streamGenerateContent"
        assert req.url.query == b"alt=sse"
        assert req.headers["x-goog-api-key"] == FAKE_KEY
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_ChunkedStream())

    with _mock_http(monkeypatch, handler):
        p = GeminiProvider(DEFAULT_MODEL, api_key=FAKE_KEY)

        async def collect() -> str:
            return "".join([d async for d in p.stream([Message("user", "చెప్పు bro")])])

        text = asyncio.run(collect())
    assert text == "తెలుగు and Tenglish ok!"
    assert "hidden" not in text
    assert p.timing.input_tokens == 30
    assert p.timing.output_tokens == 9
    assert p.timing.done_at is not None


def test_synthetic_image_payload_and_mime_types(monkeypatch: pytest.MonkeyPatch) -> None:
    jpeg = _synthetic_jpeg()
    png = _synthetic_png()
    f_jpeg = Frame(jpeg=jpeg, width=64, height=64, t=1.0, seq=1)
    f_png = _PngFrame(jpeg=png, width=32, height=32, t=2.0, seq=2)
    seen_bodies: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(req.content))
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "Red circle detected."}]}}]},
        )

    with _mock_http(monkeypatch, handler):
        p = GeminiProvider(DEFAULT_MODEL, api_key=FAKE_KEY)
        reply = asyncio.run(p.complete([Message("user", "Describe")], images=(f_jpeg, f_png)))
    assert reply == "Red circle detected."
    parts = seen_bodies[0]["contents"][-1]["parts"]
    assert parts[0] == {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(jpeg).decode("ascii")}}
    assert parts[1] == {"inline_data": {"mime_type": "image/png", "data": base64.b64encode(png).decode("ascii")}}
    assert parts[2] == {"text": "Describe"}

    with pytest.raises(ProviderError, match="empty image frame"):
        build_payload([Message("user", "Describe")], (Frame(jpeg=b"", width=1, height=1, t=0.0, seq=1),), 64, None)


def test_error_classification_timeout_redaction_and_interrupted_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    def make_p() -> GeminiProvider:
        return GeminiProvider(DEFAULT_MODEL, api_key=FAKE_KEY)

    # HTTP 400 (model error, non-thinking 400 -> 1 call only)
    calls = {"400": 0}

    def h_400(req: httpx.Request) -> httpx.Response:
        calls["400"] += 1
        return httpx.Response(400, json={"error": {"message": f"bad request {FAKE_KEY}"}})

    with _mock_http(monkeypatch, h_400):
        with pytest.raises(ProviderError) as ei:
            asyncio.run(make_p().complete([Message("user", "hi")]))
        assert ei.value.status == 400 and FAKE_KEY not in str(ei.value) and calls["400"] == 1

    # 403, 404, 429, 500
    for code in (403, 404, 429, 500):
        count = 0

        def h_status(req: httpx.Request, _code=code) -> httpx.Response:
            nonlocal count
            count += 1
            return httpx.Response(_code, json={"error": {"message": f"err {_code} {FAKE_KEY}"}})

        with _mock_http(monkeypatch, h_status):
            with pytest.raises(ProviderError) as ei:
                asyncio.run(make_p().complete([Message("user", "hi")]))
            assert ei.value.status == code and FAKE_KEY not in str(ei.value) and count == 1

    # Timeout
    def h_timeout(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout(f"timeout {FAKE_KEY}", request=req)

    with _mock_http(monkeypatch, h_timeout):
        res = asyncio.run(ConversationResponder(provider=make_p(), timeout_s=2.0).respond("Explain recursion."))
        assert res.mode == "ai_fallback_deterministic"
        assert res.error_code == "timeout"
        assert FAKE_KEY not in res.text and FAKE_KEY not in res.diagnostic

    # Connection error
    def h_conn(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"down {FAKE_KEY}", request=req)

    with _mock_http(monkeypatch, h_conn):
        res = asyncio.run(ConversationResponder(provider=make_p(), timeout_s=2.0).respond("Explain recursion."))
        assert res.error_code == "connection_error"
        assert FAKE_KEY not in res.text

    # Interrupted stream
    class _BrokenStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"candidates":[{"content":{"parts":[{"text":"partial "}]}}]}\n\n'
            raise httpx.RemoteProtocolError(f"stream reset {FAKE_KEY}")

    def h_broken(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_BrokenStream())

    with _mock_http(monkeypatch, h_broken):

        async def collect():
            return "".join([d async for d in make_p().stream([Message("user", "hi")])])

        with pytest.raises(ProviderError, match="connection error") as ei:
            asyncio.run(collect())
        assert FAKE_KEY not in str(ei.value)

    # Malformed JSON & empty response
    with _mock_http(monkeypatch, lambda _r: httpx.Response(200, content=b"{not-json")):
        with pytest.raises(ProviderError, match="malformed non-JSON"):
            asyncio.run(make_p().complete([Message("user", "hi")]))

    with _mock_http(monkeypatch, lambda _r: httpx.Response(200, json={"candidates": "bad"})):
        with pytest.raises(ProviderError, match="malformed"):
            asyncio.run(make_p().complete([Message("user", "hi")]))

    with _mock_http(monkeypatch, lambda _r: httpx.Response(200, json={"candidates": []})):
        assert asyncio.run(make_p().complete([Message("user", "hi")])) == ""


def test_provider_selection_preserves_defaults_nvidia_and_session_tts(monkeypatch: pytest.MonkeyPatch) -> None:
    # Default provider is unchanged (not auto-switched to Gemini).
    default_cfg = Config()
    assert not default_cfg.provider.startswith("gemini:")

    # Explicit Gemini (`gemini:` and `google:` aliases) & NVIDIA selection both work side-by-side.
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-mock-only")
    gem = get_provider(f"gemini:{DEFAULT_MODEL}", default_cfg)
    goog = get_provider(f"google:{DEFAULT_MODEL}", default_cfg)
    nv = get_provider("nvidia:qwen/qwen4-35b-a3b", default_cfg)
    assert isinstance(gem, GeminiProvider) and gem.model == DEFAULT_MODEL
    assert isinstance(goog, GeminiProvider) and goog.model == DEFAULT_MODEL
    assert nv.vendor == "nvidia"

    # Session integration with Gemini + Sarvam TTS enabled: single router, zero tasks, single speak().
    def handler(req: httpx.Request) -> httpx.Response:
        body = 'data: {"candidates":[{"content":{"parts":[{"text":"I see a red circle."}]}}]}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=body)

    async def run_session() -> None:
        ws = _FakeWS()
        cfg = Config(
            provider=f"gemini:{DEFAULT_MODEL}",
            decider="local",
            stt="sarvam:saaras:v4",
            tts="sarvam:bulbul:v4-flash",
            tts_enabled=True,
            dry_run=True,
            voice_only=False,
            intent_router_ai=False,
            persist_transcripts=False,
        )
        s = Session(cfg, ws)
        s.ring.push(
            Frame(
                jpeg=_synthetic_jpeg(),
                width=64,
                height=64,
                t=1.0,
                seq=1,
                meta={"secure_field_verdict": "allow", "secure_field_masked_count": 0},
            )
        )
        s.intent_router = IntentRouter(gem, allow_classifier=False)
        s.responder = ConversationResponder(gem, timeout_s=5.0)
        spoken: list[str] = []

        async def fake_speak(text: str, *, priority=None) -> None:
            spoken.append(text)

        s.speak = fake_speak  # type: ignore[method-assign]
        try:
            assert s._brain_streams_voice() is True
            await s.handle_turn("What is currently visible on my screen?")
            assert s.tasks.list() == []
            assert spoken == ["I see a red circle."]
            say_events = [e for e in ws.events if e["type"] == "say"]
            assert len(say_events) == 1 and say_events[0]["data"]["text"] == "I see a red circle."
        finally:
            await s.close()

    with _mock_http(monkeypatch, handler):
        asyncio.run(run_session())
