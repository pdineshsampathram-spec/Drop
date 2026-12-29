"""Stage 5.1 offline regression tests: visual intent routing, NVIDIA multimodal
payload/error diagnostics, zero-retry behavior, session task isolation, and
unchanged Sarvam TTS routing. Strictly offline (HTTPX mock transport only).
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from freefall.config import Config
from freefall.conversation import ConversationResponder
from freefall.intent_router import IntentRouter, is_visual_screen_question
from freefall.providers import _http
from freefall.providers.base import StreamTiming
from freefall.providers.nvidia import DEFAULT_BASE_URL, DEFAULT_MODEL, NvidiaProvider
from freefall.server.session import Session
from freefall.types import Frame, Message


class _FakeWS:
    def __init__(self) -> None:
        self.events: list[dict] = []

    async def send(self, payload: str | bytes) -> None:
        if isinstance(payload, str):
            self.events.append(json.loads(payload))


def _fake_frame(seq: int = 42, jpeg: bytes = b"\xff\xd8\xff\xe0MOCKJPEG\xff\xd9") -> Frame:
    return Frame(
        jpeg=jpeg,
        width=1280,
        height=832,
        t=10.0,
        seq=seq,
        meta={"secure_field_verdict": "allow", "secure_field_masked_count": 0},
    )


POSITIVE_VISUAL_QUERIES = [
    ("en", "What is visible on my screen?"),
    ("en", "What is currently visible on my screen? Give me a brief, accurate description."),
    ("en", "What's visible right now?"),
    ("en", "What am I looking at?"),
    ("en", "Describe what you see."),
    ("en", "Tell me what you see on my screen."),
    ("en", "What do you see?"),
    ("en", "What is currently open?"),
    ("en", "What is open right now?"),
    ("en", "What apps are currently open?"),
    ("en", "Explain this screen."),
    ("en", "Explain what is on this screen."),
    ("en", "What is happening here?"),
    ("en", "What is happening on my screen?"),
    ("en", "What's going on on my screen?"),
    ("en", "What is open on my screen?"),
    ("en", "Read the title of this window."),
    ("en", "Where is the Save button?"),
    ("en", "Explain this error message."),
    ("en", "Can you see which application I'm using?"),
    ("te", "నా స్క్రీన్ మీద ఏం ఉంది?"),
    ("te", "నా స్క్రీన్ మీద ఏం కనిపిస్తోంది?"),
    ("te", "ఈ స్క్రీన్ వివరించు"),
    ("te", "ఈ విండో టైటిల్ చదువు"),
    ("te", "ఈ ఎర్రర్ మెసేజ్ వివరించు"),
    ("mixed", "screen meeda em undi?"),
    ("mixed", "screen lo em kanipistundi?"),
    ("mixed", "ee screen explain cheyi"),
    ("mixed", "ee error message explain cheyi"),
    ("mixed", "ippudu em open lo undi?"),
]

NEGATIVE_VISUAL_QUERIES = [
    "What does the result label say?",  # must stay excluded for scripts/bench_speed.py
    "What is the weather today?",
    "Explain AI agents.",
    "What is happening in the news?",
    "What is visible in the night sky?",
    "What is currently open in the coffee shop?",
    "Describe photosynthesis.",
    "What can you see in space?",
    "How are you?",
    "Introduce yourself.",
    "What is the progress?",
    "Open Chrome",
    "Search Python tutorials",
    "Explain what a closure is.",
]


@pytest.mark.parametrize(("expected_lang", "text"), POSITIVE_VISUAL_QUERIES)
def test_visual_screen_questions_positive_en_te_mixed(expected_lang: str, text: str) -> None:
    assert is_visual_screen_question(text) is True
    decision = asyncio.run(IntentRouter(allow_classifier=False).route(text))
    assert decision.category == "conversation", decision
    assert decision.visual_query is True, decision
    assert decision.language == expected_lang, decision


@pytest.mark.parametrize("text", NEGATIVE_VISUAL_QUERIES)
def test_non_visual_questions_are_not_classified_visual(text: str) -> None:
    assert is_visual_screen_question(text) is False
    decision = asyncio.run(IntentRouter(allow_classifier=False).route(text))
    assert decision.visual_query is False, decision


def test_nvidia_multimodal_payload_and_stream_success(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        body = (
            'data: {"choices":[{"delta":{"content":"I see a code editor "}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"and a terminal."}}]}\n\n'
            'data: {"usage":{"prompt_tokens":120,"completion_tokens":10}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=body)

    async def go() -> None:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        monkeypatch.setattr(_http, "client", lambda _url="": client)
        try:
            provider = NvidiaProvider(DEFAULT_MODEL, api_key="test-key-redacted", disable_thinking=True)
            responder = ConversationResponder(provider=provider, timeout_s=5.0, max_tokens=128)
            frame = _fake_frame(seq=77)
            res = await responder.respond_visual(
                "What is currently visible on my screen? Give me a brief, accurate description.",
                frame=frame,
                frontmost_app="Code",
            )
            assert res.mode == "ai"
            assert res.error_code == ""
            assert res.text == "I see a code editor and a terminal."
            assert len(seen) == 1
            payload = seen[0]
            assert payload["model"] == DEFAULT_MODEL
            assert payload["stream"] is True
            assert payload["stream_options"] == {"include_usage": True}
            assert payload["chat_template_kwargs"] == {"enable_thinking": False}
            assert "reasoning_effort" not in payload
            assert "think" not in payload
            last_msg = payload["messages"][-1]
            assert last_msg["role"] == "user"
            assert isinstance(last_msg["content"], list)
            assert last_msg["content"][0]["type"] == "image_url"
            assert last_msg["content"][0]["image_url"]["url"] == frame.data_url()
            assert last_msg["content"][1]["type"] == "text"
            assert provider.timing.headers_at is not None
            assert provider.timing.first_token_at is not None
            assert provider.timing.input_tokens == 120
            assert provider.timing.output_tokens == 10
        finally:
            await client.aclose()

    asyncio.run(go())


def test_nvidia_timeout_connection_and_http_errors_surface_accurately_with_zero_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"read_timeout": 0, "connect_error": 0, "http_503": 0, "async_timeout": 0}

    def run_case(kind: str, handler):
        async def go():
            client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            monkeypatch.setattr(_http, "client", lambda _url="": client)
            try:
                provider = NvidiaProvider(DEFAULT_MODEL, api_key="secret-xyz-123", base_url=DEFAULT_BASE_URL)
                responder = ConversationResponder(provider=provider, timeout_s=0.6, max_tokens=64)
                return await responder.respond_visual("What am I looking at?", frame=_fake_frame())
            finally:
                await client.aclose()

        return asyncio.run(go())

    def read_timeout_handler(req: httpx.Request) -> httpx.Response:
        calls["read_timeout"] += 1
        raise httpx.ReadTimeout("timed out reading stream", request=req)

    res_to = run_case("read_timeout", read_timeout_handler)
    assert calls["read_timeout"] == 1
    assert res_to.mode == "ai_fallback_deterministic"
    assert res_to.error_code == "timeout"
    assert "timed out" in res_to.text.lower()
    assert "phase=before_headers" in res_to.diagnostic
    assert "secret-xyz-123" not in res_to.text and "secret-xyz-123" not in res_to.diagnostic

    def connect_error_handler(req: httpx.Request) -> httpx.Response:
        calls["connect_error"] += 1
        raise httpx.ConnectError("connection refused", request=req)

    res_conn = run_case("connect_error", connect_error_handler)
    assert calls["connect_error"] == 1
    assert res_conn.mode == "ai_fallback_deterministic"
    assert res_conn.error_code == "connection_error"
    assert "phase=before_headers" in res_conn.diagnostic

    def http_503_handler(req: httpx.Request) -> httpx.Response:
        calls["http_503"] += 1
        return httpx.Response(503, json={"error": {"message": "service busy"}})

    res_503 = run_case("http_503", http_503_handler)
    assert calls["http_503"] == 1
    assert res_503.mode == "ai_fallback_deterministic"
    assert res_503.error_code == "http_503"
    assert "phase=after_headers_no_token" in res_503.diagnostic

    class _SlowAfterHeaders:
        name = f"nvidia:{DEFAULT_MODEL}"
        supports_images = True
        supports_audio_in = False

        def __init__(self) -> None:
            self.timing = StreamTiming()

        async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
            calls["async_timeout"] += 1
            self.timing = StreamTiming()
            self.timing.mark_headers()
            await asyncio.sleep(5.0)
            yield "never"

    slow = _SlowAfterHeaders()
    res_slow = asyncio.run(
        ConversationResponder(provider=slow, timeout_s=0.5).respond_visual("Explain this screen.", frame=_fake_frame())
    )
    assert calls["async_timeout"] == 1
    assert res_slow.error_code == "timeout"
    assert "phase=after_headers_no_token" in res_slow.diagnostic


def test_session_visual_question_attaches_frame_creates_no_task_and_keeps_tts_behavior() -> None:
    class _SpyVisualProvider:
        name = f"nvidia:{DEFAULT_MODEL}"
        supports_images = True
        supports_audio_in = False

        def __init__(self) -> None:
            self.calls: list[tuple[list[Message], tuple[Frame, ...]]] = []
            self.timing = StreamTiming()

        async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
            self.calls.append((list(messages), tuple(images)))
            self.timing = StreamTiming()
            self.timing.mark_headers()
            self.timing.mark_token()
            yield "A blank mock window is visible."
            self.timing.mark_done()

    async def go() -> None:
        # 1) TTS disabled: no speech invoked, zero desktop tasks created, real frame attached.
        ws_no_tts = _FakeWS()
        cfg_no_tts = Config(
            provider=f"nvidia:{DEFAULT_MODEL}",
            decider="local",
            stt="off",
            tts="off",
            tts_enabled=False,
            dry_run=True,
            voice_only=False,
            intent_router_ai=False,
            persist_transcripts=False,
        )
        spy = _SpyVisualProvider()
        s = Session(cfg_no_tts, ws_no_tts)
        frame = _fake_frame(seq=99)
        s.ring.push(frame)
        pushed = s.ring.newest()
        assert pushed is not None
        s.intent_router = IntentRouter(spy, allow_classifier=False)
        s.responder = ConversationResponder(spy, timeout_s=5.0)
        try:
            assert s.ensure_speech() is None
            await s.handle_turn("What is currently visible on my screen?")
            assert len(spy.calls) == 1
            assert len(spy.calls[0][1]) == 1 and spy.calls[0][1][0].seq == pushed.seq
            assert spy.calls[0][1][0].jpeg == frame.jpeg
            assert s.tasks.list() == []
            say_events = [e for e in ws_no_tts.events if e["type"] == "say"]
            assert len(say_events) == 1
            assert say_events[0]["data"]["text"] == "A blank mock window is visible."
            assert s._brain_streams_voice() is False
        finally:
            await s.close()

        # 2) Sarvam TTS enabled: `_brain_streams_voice()` remains True and emit("say") still routes once.
        ws_tts = _FakeWS()
        cfg_tts = Config(
            provider=f"nvidia:{DEFAULT_MODEL}",
            decider="local",
            stt="sarvam:saaras:v4",
            tts="sarvam:bulbul:v4-flash",
            tts_enabled=True,
            dry_run=True,
            voice_only=False,
            intent_router_ai=False,
            persist_transcripts=False,
        )
        s2 = Session(cfg_tts, ws_tts)
        s2.ring.push(_fake_frame(seq=100))
        pushed2 = s2.ring.newest()
        assert pushed2 is not None
        spy2 = _SpyVisualProvider()
        s2.intent_router = IntentRouter(spy2, allow_classifier=False)
        s2.responder = ConversationResponder(spy2, timeout_s=5.0)
        spoken2: list[str] = []

        async def fake_speak2(text: str, *, priority=None) -> None:
            spoken2.append(text)

        s2.speak = fake_speak2  # type: ignore[method-assign]
        try:
            assert s2._brain_streams_voice() is True
            await s2.handle_turn("Describe what you see.")
            assert s2.tasks.list() == []
            assert len(spy2.calls) == 1 and spy2.calls[0][1][0].seq == pushed2.seq
            assert spoken2 == ["A blank mock window is visible."]
        finally:
            await s2.close()

    asyncio.run(go())
