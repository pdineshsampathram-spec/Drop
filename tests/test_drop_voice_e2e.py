"""Mocked end-to-end integration test for DROP's multilingual voice pipeline on Freefall.

Exercises the complete simulated pipeline with zero microphone, API, TCC, or GUI access:
  Synthetic 24 kHz PCM16LE audio_in binary frames (`>BdI`, kind=2)
  -> Freefall `Session.receive()` + `input.audio.end`
  -> `SarvamTranscription` (`saaras:v4`, resampled 24 kHz -> 16 kHz, mocked HTTPX)
  -> verbatim Telugu-English transcript + provenance on `session.last_transcript`
  -> `Session.handle_turn()` -> `IntentRouter` (`conversation`) -> `ConversationResponder`
  -> `NvidiaProvider.stream()` (`qwen/qwen4-35b-a3b`, mocked HTTPX SSE)
  -> generated DROP reply emitted via `Session.emit("say")`
  -> `SpeechCoordinator` -> `SarvamTTS` (`bulbul:v4-flash`, mocked HTTPX)
  -> valid Freefall `voice_out` binary frames (`>BdI`, kind=3, 24 kHz mono PCM16LE)
  -> simulated client playback receipt & error/interruption checks.
"""

from __future__ import annotations

import asyncio
import json
import struct

import httpx

from freefall.audio.sarvam_tts import VOICE_OUT_RATE
from freefall.audio.sources import resample
from freefall.audio.speech_coordinator import SpeechPriority
from freefall.config import Config
from freefall.providers import _http, get_provider
from freefall.providers.base import Message, ProviderError
from freefall.providers.nvidia import DEFAULT_BASE_URL, DEFAULT_MODEL
from freefall.server.session import HEADER, Session

DUMMY_NV = "nvapi-" + "Zz98Yy76Xx54Ww32Vv10"
DUMMY_SV = "sk_sarvam_e2e_" + "abcdef0123456789"
SYNTH_PCM_IN = b"\x00\x12\x00\xee" * 1200  # 100 ms @ 24 kHz mono PCM16LE
MIXED_TRANSCRIPT = "Hey DROP, AI agents gurinchi brief ga explain cheyyi."
MODEL_REPLY = "AI agents goals reach cheyyadaniki tools వాడతాయి. They observe, plan, and act safely."
SYNTH_PCM_OUT = struct.pack("<240h", *((i * 64) % 16000 for i in range(240)))


def _wav_stream_bytes(pcm: bytes) -> bytes:
    fmt = struct.pack("<HHIIHH", 1, 1, VOICE_OUT_RATE, VOICE_OUT_RATE * 2, 2, 16)
    return (
        b"RIFF"
        + struct.pack("<I", 0xFFFFFFFF)
        + b"WAVE"
        + b"fmt "
        + struct.pack("<I", len(fmt))
        + fmt
        + b"data"
        + struct.pack("<I", 0xFFFFFFFF)
        + pcm
    )


class _FakeWebSocket:
    """Records all JSON events and binary media frames emitted by `Session`."""

    def __init__(self) -> None:
        self.text_events: list[dict] = []
        self.binary_frames: list[bytes] = []

    async def send(self, msg) -> None:
        if isinstance(msg, bytes):
            self.binary_frames.append(msg)
        else:
            self.text_events.append(json.loads(msg))


def test_mocked_e2e_voice_roundtrip_and_error_propagation(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", DUMMY_NV)
    monkeypatch.setenv("SARVAM_API_KEY", DUMMY_SV)
    recorded_urls: list[str] = []
    asr_body_seen: list[bytes] = []
    llm_body_seen: list[dict] = []
    tts_body_seen: list[dict] = []

    wav_out = _wav_stream_bytes(SYNTH_PCM_OUT)

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        recorded_urls.append(url)
        if url == "https://api.sarvam.ai/speech-to-text":
            assert request.headers["api-subscription-key"] == DUMMY_SV
            asr_body_seen.append(request.content)
            return httpx.Response(
                200,
                json={
                    "request_id": "asr_e2e_1",
                    "transcript": MIXED_TRANSCRIPT,
                    "language_code": "te-IN",
                    "language_probability": 0.91,
                },
            )
        if url == f"{DEFAULT_BASE_URL}/chat/completions":
            assert request.headers["authorization"] == f"Bearer {DUMMY_NV}"
            llm_body_seen.append(json.loads(request.content))
            sse_body = (
                f"data: {json.dumps({'choices': [{'delta': {'content': 'AI agents goals reach cheyyadaniki tools వాడతాయి. '}}]})}\n\n"
                f"data: {json.dumps({'choices': [{'delta': {'content': 'They observe, plan, and act safely.'}, 'finish_reason': 'stop'}]})}\n\n"
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, content=sse_body.encode("utf-8"), headers={"content-type": "text/event-stream"})
        if url == "https://api.sarvam.ai/text-to-speech/stream":
            assert request.headers["api-subscription-key"] == DUMMY_SV
            tts_body_seen.append(json.loads(request.content))
            return httpx.Response(200, content=wav_out, headers={"content-type": "audio/wav"})
        return httpx.Response(404, text="unexpected URL")

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as shared:
            monkeypatch.setattr(_http, "client", lambda base_url="": shared)

            ws = _FakeWebSocket()
            cfg = Config(
                provider=f"nvidia:{DEFAULT_MODEL}",
                decider="local",
                stt="sarvam:saaras:v4",
                sarvam_asr_mode="codemix",
                sarvam_language_code="te-IN",
                tts="sarvam:bulbul:v4-flash",
                tts_enabled=True,
                tts_speaker="kavitha_te_conversation",
                tts_language="te-IN",
            )
            session = Session(cfg, ws=ws)
            start_calls: list[str] = []

            async def unexpected_start(text: str, user: bool = False):
                start_calls.append(text)
                raise AssertionError(f"conversation turn must not call Session.start: {text!r}")

            session.start = unexpected_start

            # 1. Stream synthetic 24 kHz PCM16LE audio_in binary frames (kind=2)
            half = len(SYNTH_PCM_IN) // 2
            for seq, chunk in enumerate((SYNTH_PCM_IN[:half], SYNTH_PCM_IN[half:]), start=1):
                await session.receive(HEADER.pack(2, seq * 0.05, seq) + chunk)

            # 2. Signal end of push-to-talk
            await session.receive(json.dumps({"type": "input.audio.end", "data": {}}))
            assert session.transcription is not None
            await session.transcription
            assert session.speech is not None
            await session.speech.wait_idle(timeout=2.0)

            # 3. Verify ASR received genuine 16 kHz resampled PCM bytes and routed as conversation
            assert start_calls == []
            assert session.tasks.list(session_id=session.id) == []
            assert resample(SYNTH_PCM_IN, 24000, 16000) in asr_body_seen[0]
            assert session.last_transcript is not None
            assert session.last_transcript.raw_preserved is True
            assert session.last_transcript.language_code == "te-IN"
            assert session.last_transcript.sent_rate_hz == 16000

            # 4. Verify NVIDIA Qwen request payload & reply via ConversationResponder
            assert llm_body_seen[0]["model"] == DEFAULT_MODEL
            assert llm_body_seen[0]["chat_template_kwargs"] == {"enable_thinking": False}
            assert "reasoning_effort" not in llm_body_seen[0]
            assert llm_body_seen[0]["messages"][-1]["content"] == MIXED_TRANSCRIPT

            # 5. Verify Sarvam TTS streamed sentences in order == exact reply + valid `voice_out` binary frames
            assert len(tts_body_seen) == 2
            assert " ".join(b["text"] for b in tts_body_seen) == MODEL_REPLY
            assert all(b["model"] == "bulbul:v4-flash" for b in tts_body_seen)
            assert all(b["speech_sample_rate"] == VOICE_OUT_RATE for b in tts_body_seen)
            assert len(ws.binary_frames) >= 2

            decoded_pcm = bytearray()
            seqs: list[int] = []
            timestamps: list[float] = []
            for frame in ws.binary_frames:
                kind, ts, seq = HEADER.unpack_from(frame)
                payload = frame[HEADER.size :]
                assert kind == 3  # voice_out
                assert len(payload) > 0 and len(payload) % 2 == 0
                assert b"RIFF" not in payload
                seqs.append(seq)
                timestamps.append(ts)
                decoded_pcm.extend(payload)

            assert seqs == list(range(1, len(seqs) + 1))
            assert timestamps == sorted(timestamps)
            assert bytes(decoded_pcm) == SYNTH_PCM_OUT * len(tts_body_seen)

            # Simulated client playback ack & session stop/cleanup
            await session.stop(notify=False)
            await session.close()
            assert recorded_urls == [
                "https://api.sarvam.ai/speech-to-text",
                f"{DEFAULT_BASE_URL}/chat/completions",
                "https://api.sarvam.ai/text-to-speech/stream",
                "https://api.sarvam.ai/text-to-speech/stream",
            ]

            # Disabled TTS emits nothing and initializes no SpeechCoordinator
            off_session = Session(Config(tts_enabled=False, tts="off"), ws=ws)
            assert await off_session.speak("hello") == 0
            assert off_session.speech is None
            await off_session.close()

    asyncio.run(go())


def test_mocked_e2e_error_propagation(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", DUMMY_NV)
    monkeypatch.setenv("SARVAM_API_KEY", DUMMY_SV)
    transcript_queue = iter([MIXED_TRANSCRIPT, "Open Chrome"])

    def failing_handler(request: httpx.Request) -> httpx.Response:
        if "speech-to-text" in str(request.url):
            return httpx.Response(200, json={"transcript": next(transcript_queue), "language_code": "te-IN"})
        return httpx.Response(429, json={"error": {"message": f"rate limited {DUMMY_NV}"}})

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(failing_handler)) as shared:
            monkeypatch.setattr(_http, "client", lambda base_url="": shared)
            ws = _FakeWebSocket()
            cfg = Config(
                provider=f"nvidia:{DEFAULT_MODEL}",
                decider="local",
                stt="sarvam:saaras:v4",
                tts="sarvam:bulbul:v4-flash",
                tts_enabled=True,
            )
            session = Session(cfg, ws=ws)
            provider = get_provider(cfg.provider, cfg)

            async def failing_start(text: str, user: bool = False):
                async for _ in provider.stream([Message("user", text)]):
                    pass

            session.start = failing_start

            # 1. Conversation turn: NVIDIA 429 yields honest fallback reply without leaking keys or creating tasks
            await session.receive(HEADER.pack(2, 0.05, 1) + SYNTH_PCM_IN)
            await session.receive(json.dumps({"type": "input.audio.end", "data": {}}))
            await session.transcription
            if session.speech is not None:
                await session.speech.wait_idle(timeout=2.0)
            assert session.tasks.list(session_id=session.id) == []
            assert ws.binary_frames == []
            assert any(ev["type"] == "say" for ev in ws.text_events)
            assert DUMMY_NV not in json.dumps(ws.text_events)
            assert DUMMY_SV not in json.dumps(ws.text_events)

            # 2. Desktop action turn: failure in start() emits sanitized audio error without calling TTS
            ws.text_events.clear()
            await session.receive(HEADER.pack(2, 0.05, 2) + SYNTH_PCM_IN)
            await session.receive(json.dumps({"type": "input.audio.end", "data": {}}))
            await session.transcription
            assert ws.binary_frames == []
            assert any(ev["type"] == "error" and ev["data"]["code"] == "audio" for ev in ws.text_events)
            assert DUMMY_NV not in json.dumps(ws.text_events)
            assert DUMMY_SV not in json.dumps(ws.text_events)

            # Direct provider error also carries HTTP 429 cleanly
            try:
                async for _ in provider.stream([Message("user", "hi")]):
                    pass
                raise AssertionError("expected ProviderError")
            except ProviderError as exc:
                assert exc.status == 429
                assert DUMMY_NV not in str(exc)
            await session.close()

    asyncio.run(go())


def test_automatic_tts_routing_dedup_overlap_errors_and_text_only(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setenv("SARVAM_API_KEY", DUMMY_SV)
    wav_out = _wav_stream_bytes(SYNTH_PCM_OUT)
    tts_texts: list[str] = []
    fail_tts = False
    active = 0
    max_active = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal active, max_active
        assert str(request.url) == "https://api.sarvam.ai/text-to-speech/stream"
        body = json.loads(request.content)
        tts_texts.append(body["text"])
        if fail_tts:
            return httpx.Response(503, text=f"tts down api-subscription-key: {DUMMY_SV}")
        return httpx.Response(200, content=wav_out, headers={"content-type": "audio/wav"})

    async def go():
        nonlocal fail_tts, active, max_active
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as shared:
            monkeypatch.setattr(_http, "client", lambda base_url="": shared)

            # 1. Text-only mode: emitting say / completing task emits zero voice_out frames
            ws_off = _FakeWebSocket()
            s_off = Session(Config(tts_enabled=False, tts="off"), ws=ws_off)
            await s_off.emit("say", text="Silent reply.")
            assert s_off.speech is None
            assert ws_off.binary_frames == []
            assert tts_texts == []
            await s_off.close()

            # 2. Automatic routing from Session.emit("say") + non-overlapping playback
            ws = _FakeWebSocket()
            cfg = Config(
                provider=f"nvidia:{DEFAULT_MODEL}",
                decider="local",
                tts="sarvam:bulbul:v4-flash",
                tts_enabled=True,
                tts_language="te-IN",
            )
            s = Session(cfg, ws=ws)
            orig_stream = s._stream_tts_to_client

            async def tracked_stream(text: str, language: str, cancel_event: asyncio.Event) -> bool:
                nonlocal active, max_active
                active += 1
                max_active = max(max_active, active)
                try:
                    await asyncio.sleep(0.01)
                    return await orig_stream(text, language, cancel_event)
                finally:
                    active -= 1

            s._stream_tts_to_client = tracked_stream
            await s.emit("say", text="First response.")
            await s.emit("say", text="Second response.")
            assert s.speech is not None
            await s.speech.wait_idle(timeout=2.0)
            assert max_active == 1
            assert tts_texts == ["First response.", "Second response."]
            assert len(ws.binary_frames) == 2

            # 3. plan() suppresses duplicate summary when say already spoke it,
            #    and speaks summary once as COMPLETION when say did NOT speak it
            tts_texts.clear()
            ws.binary_frames.clear()
            s.speech.spoken_history.clear()

            class _FakeBrain:
                def __init__(self, summary: str, status: str, say_text: str | None = None):
                    self.cfg = SimpleNamespace(guide=False)
                    self.said: list[str] = []
                    self.confirmed: list[str] = []
                    self.recording = None
                    self._summary = summary
                    self._status = status
                    self._say_text = say_text

                async def run(self, title: str):
                    if self._say_text:
                        self.said.append(self._say_text)
                        await s.emit("say", text=self._say_text)
                    return SimpleNamespace(status=self._status, summary=self._summary, error=None, turns=1)

            t1 = s.tasks.add("open chrome", activate=True)
            await s.plan(_FakeBrain("Opened Chrome.", "done", say_text="Opened Chrome."), t1)
            await s.speech.wait_idle(timeout=2.0)
            assert tts_texts == ["Opened Chrome."]  # spoken once, NOT duplicated

            tts_texts.clear()
            t2 = s.tasks.add("summarize page", activate=True)
            await s.plan(_FakeBrain("Summary complete.", "done", say_text=None), t2)
            await s.speech.wait_idle(timeout=2.0)
            assert tts_texts == ["Summary complete."]
            assert s.speech.spoken_history[-1] == ("completion", "Summary complete.", int(SpeechPriority.COMPLETION))

            # Failed task never announces completion speech
            tts_texts.clear()
            t3 = s.tasks.add("failing task", activate=True)
            await s.plan(_FakeBrain("Should not speak.", "error", say_text=None), t3)
            await s.speech.wait_idle(timeout=2.0)
            assert tts_texts == []

            # 4. TTS error records failure and NEVER marks speech as successfully spoken
            fail_tts = True
            ws.binary_frames.clear()
            history_len = len(s.speech.spoken_history)
            await s.emit("say", text="Broken reply.")
            await s.speech.wait_idle(timeout=2.0)
            assert ws.binary_frames == []
            assert len(s.speech.spoken_history) == history_len
            assert ("user_response", "SarvamTTSError") in list(s.speech.errors)
            await s.close()

    asyncio.run(go())


def test_session_created_voice_out_flag_matches_tts_state():
    async def go():
        # TTS enabled -> session.created advertises voice_out=True before any say/audio frame
        ws_on = _FakeWebSocket()
        s_on = Session(Config(tts="sarvam:bulbul:v4-flash", tts_enabled=True), ws=ws_on)
        await s_on.create({"modes": ["dry-run"], "displays": []})
        created_on = next(ev for ev in ws_on.text_events if ev["type"] == "session.created")
        assert created_on["data"].get("voice_out") is True
        await s_on.close()

        # TTS off / disabled (including case-insensitive "OFF") -> voice_out omitted cleanly
        for cfg in (Config(tts="off", tts_enabled=False), Config(tts="OFF", tts_enabled=True)):
            ws_off = _FakeWebSocket()
            s_off = Session(cfg, ws=ws_off)
            await s_off.create({"modes": ["dry-run"], "displays": []})
            created_off = next(ev for ev in ws_off.text_events if ev["type"] == "session.created")
            assert "voice_out" not in created_off["data"]
            await s_off.close()

    asyncio.run(go())
