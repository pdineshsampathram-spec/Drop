"""Milestone 8 offline voice round-trip verification:
Mocked Sarvam ASR transcript -> Session.handle_turn() -> IntentRouter
-> ConversationResponder -> GeminiProvider (gemini-3.5-flash-lite SSE) -> emit("say")
-> SpeechCoordinator -> mocked Sarvam TTS -> binary voice_out frame.
Zero microphone access, zero live Sarvam/Gemini API calls.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from freefall.audio.speech_coordinator import SpeechCoordinator, SpeechPriority
from freefall.config import Config
from freefall.conversation import ConversationResponder
from freefall.intent_router import IntentRouter
from freefall.providers import _http
from freefall.providers.gemini import DEFAULT_BASE_URL, GeminiProvider
from freefall.server.session import Session

MODEL = "gemini-3.5-flash-lite"
FAKE_GEMINI_KEY = "AIza" + "M8GeminiVoiceMockKey0123456789"


class _FakeWS:
    def __init__(self) -> None:
        self.text_events: list[dict] = []
        self.media_frames: list[bytes] = []

    async def send(self, payload: str | bytes) -> None:
        if isinstance(payload, str):
            self.text_events.append(json.loads(payload))
        else:
            self.media_frames.append(payload)


def test_gemini_plus_sarvam_voice_roundtrip_single_speech_and_tts_error_resilience(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        sse = (
            'data: {"candidates":[{"content":{"parts":[{"text":"Python lo list mutable, "}]}}]}\n\n'
            'data: {"candidates":[{"content":{"parts":[{"text":"tuple immutable."}]}}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse)

    async def go(tts_fail: bool) -> tuple[list[dict], list[bytes], list[str], int]:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        monkeypatch.setattr(_http, "client", lambda _url="": client)
        ws = _FakeWS()
        cfg = Config(
            provider=f"gemini:{MODEL}",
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
        gem = GeminiProvider(MODEL, api_key=FAKE_GEMINI_KEY, base_url=DEFAULT_BASE_URL)
        s.intent_router = IntentRouter(gem, allow_classifier=False)
        s.responder = ConversationResponder(gem, timeout_s=5.0, max_tokens=256)
        tts_calls: list[str] = []

        async def mock_speak(text: str, language: str, cancel: asyncio.Event) -> bool:
            tts_calls.append(text)
            if tts_fail:
                raise RuntimeError("mock sarvam tts failure")
            await asyncio.sleep(0.01)
            await s.emit_media(3, b"\x00\x01" * 160)
            await asyncio.sleep(0.01)
            await s.emit_media(3, b"\x02\x03" * 160)
            return True

        coord = SpeechCoordinator(speak_fn=mock_speak)
        s.speech = coord
        try:
            assert s._brain_streams_voice() is True
            await s.handle_turn("Explain the difference between list and tuple in Python")
            await coord.wait_idle(timeout=2.0)
            return ws.text_events, ws.media_frames, tts_calls, len(s.tasks.list())
        finally:
            await coord.close()
            await s.close()
            await client.aclose()

    # 1) Healthy Sarvam TTS: single synthesis, streamed audio frames, zero duplicate speech, zero tasks.
    events, media, tts_calls, task_count = asyncio.run(go(tts_fail=False))
    say_events = [e for e in events if e["type"] == "say"]
    assert len(say_events) == 1
    assert say_events[0]["data"]["text"] == "Python lo list mutable, tuple immutable."
    assert tts_calls == ["Python lo list mutable, tuple immutable."]
    assert len(media) == 2
    assert task_count == 0

    # 2) Failing Sarvam TTS: text `say` event still delivered cleanly without crash.
    events_err, media_err, tts_calls_err, task_count_err = asyncio.run(go(tts_fail=True))
    say_events_err = [e for e in events_err if e["type"] == "say"]
    assert len(say_events_err) == 1
    assert len(tts_calls_err) == 1
    assert media_err == []
    assert task_count_err == 0


def test_speech_coordinator_interrupt_stops_playback_immediately() -> None:
    emitted: list[bytes] = []

    async def slow_speak(text: str, language: str, cancel: asyncio.Event) -> bool:
        for _ in range(20):
            if cancel.is_set():
                return False
            await asyncio.sleep(0.02)
            if cancel.is_set():
                return False
            emitted.append(b"\x01\x02" * 64)
        return True

    async def go() -> None:
        coord = SpeechCoordinator(speak_fn=slow_speak)
        try:
            coord.enqueue(
                "Long Telugu-English response that should stop immediately.",
                priority=SpeechPriority.USER_RESPONSE,
            )
            await asyncio.sleep(0.05)
            await coord.interrupt("user_interrupt")
            count_after = len(emitted)
            await asyncio.sleep(0.12)
            assert len(emitted) == count_after
        finally:
            await coord.close()

    asyncio.run(go())
