"""Regression tests for explicit Voice-only mode (server-side enforcement).

Verifies zero screenshot ingestion, zero AX queries, zero desktop execution
(including routines, compound actions, modifications, resume, and classifier
bypass attempts), working EN/TE/TE-EN conversation + Sarvam TTS + emergency
stop, and unchanged default Freefall behavior. All offline & mocked.
"""

from __future__ import annotations

import asyncio
import json
import struct
from io import BytesIO

import httpx
import pytest
from PIL import Image

from freefall.audio.sarvam_tts import VOICE_OUT_RATE
from freefall.audio.speech_coordinator import SpeechCoordinator, SpeechPriority
from freefall.config import CWD_CONFIG_UNTRUSTED, Config
from freefall.providers import _http
from freefall.providers.nvidia import DEFAULT_BASE_URL, DEFAULT_MODEL
from freefall.server.session import HEADER, LiveStartError, Session

DUMMY_NV = "nvapi-" + "Vv11Ww22Xx33Yy44Zz55"
DUMMY_SV = "sk_sarvam_vo_" + "0123456789abcdef"
VOICED_PCM = b"\x00\x18\x00\xe8" * 36000  # 3.0 s @ 24 kHz mono PCM16LE
SYNTH_PCM_OUT = struct.pack("<120h", *((i * 40) % 10000 for i in range(120)))


def _jpeg_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (64, 48), "white").save(buf, "JPEG")
    return buf.getvalue()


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


class _FakeWS:
    def __init__(self) -> None:
        self.events: list[dict] = []
        self.binary: list[bytes] = []

    async def send(self, msg) -> None:
        if isinstance(msg, bytes):
            self.binary.append(msg)
        else:
            self.events.append(json.loads(msg))

    def says(self) -> list[str]:
        return [ev["data"]["text"] for ev in self.events if ev["type"] == "say"]

    def errors(self) -> list[dict]:
        return [ev["data"] for ev in self.events if ev["type"] == "error"]


def _voice_only_cfg(**overrides) -> Config:
    base = dict(
        provider=f"nvidia:{DEFAULT_MODEL}",
        decider="local",
        stt="sarvam:saaras:v4",
        tts="sarvam:bulbul:v4-flash",
        tts_enabled=True,
        voice_only=True,
        persist_transcripts=False,
    )
    base.update(overrides)
    return Config(**base)


def test_voice_only_is_untrusted_in_cwd_config_and_off_by_default():
    assert "voice_only" in CWD_CONFIG_UNTRUSTED
    assert Config().voice_only is False


def test_session_created_voice_only_flag_and_backward_compatibility():
    async def go():
        ws_on = _FakeWS()
        s_on = Session(_voice_only_cfg(), ws=ws_on)
        await s_on.create({"modes": ["dry-run"], "displays": []})
        created_on = next(ev for ev in ws_on.events if ev["type"] == "session.created")
        assert created_on["data"].get("voice_only") is True
        assert created_on["data"].get("voice_out") is True
        await s_on.close()

        ws_off = _FakeWS()
        s_off = Session(Config(tts="off", tts_enabled=False), ws=ws_off)
        await s_off.create({"modes": ["dry-run"], "displays": []})
        created_off = next(ev for ev in ws_off.events if ev["type"] == "session.created")
        assert "voice_only" not in created_off["data"]
        assert "voice_out" not in created_off["data"]
        await s_off.close()

    asyncio.run(go())


def test_voice_only_drops_screenshots_blocks_ax_live_insert_and_start():
    async def go():
        ws = _FakeWS()
        s = Session(_voice_only_cfg(tts="off", tts_enabled=False), ws=ws)
        await s.create({"modes": ["dry-run", "background"], "displays": []})

        # JPEG frames and media.frame.meta strictly ignored
        await s.receive(HEADER.pack(1, 0.1, 1) + _jpeg_bytes())
        await s.receive(json.dumps({"type": "media.frame.meta", "data": {"seq": 1, "display": 0}}))
        assert s.ring.newest() is None

        # AX query returns None and emits nothing; ax.elements raises
        prev_len = len(ws.events)
        assert await s.ax_query() is None
        assert len(ws.events) == prev_len
        with pytest.raises(ValueError, match="voice-only"):
            await s.receive(
                json.dumps({"type": "ax.elements", "data": {"table": "t", "frame_seq": 1, "frame": [1, 1]}})
            )

        # Direct Session.start() refused
        with pytest.raises(ValueError, match="voice-only"):
            await s.start("open Notes", user=True)

        # Live screen mode refused
        with pytest.raises(LiveStartError, match="voice-only"):
            await s.live_start("fake:live")

        # answer.insert and task.activate refused cleanly
        await s.receive(json.dumps({"type": "answer.insert", "data": {"text": "hello"}}))
        await s.receive(json.dumps({"type": "task.activate", "data": {"task_id": 1}}))
        vo_errors = [e for e in ws.errors() if e.get("code") == "voice_only"]
        assert len(vo_errors) == 2
        await s.close()

    asyncio.run(go())


def test_voice_only_allows_conversations_and_tts_with_zero_images(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", DUMMY_NV)
    monkeypatch.setenv("SARVAM_API_KEY", DUMMY_SV)
    llm_payloads: list[dict] = []
    wav_out = _wav_stream_bytes(SYNTH_PCM_OUT)

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == f"{DEFAULT_BASE_URL}/chat/completions":
            llm_payloads.append(json.loads(request.content))
            sse = (
                f"data: {json.dumps({'choices': [{'delta': {'content': 'Caching saves results for fast reuse.'}, 'finish_reason': 'stop'}]})}\n\n"
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, content=sse.encode("utf-8"), headers={"content-type": "text/event-stream"})
        if url == "https://api.sarvam.ai/text-to-speech/stream":
            return httpx.Response(200, content=wav_out, headers={"content-type": "audio/wav"})
        return httpx.Response(404, text="unexpected")

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as shared:
            monkeypatch.setattr(_http, "client", lambda base_url="": shared)
            ws = _FakeWS()
            s = Session(_voice_only_cfg(), ws=ws)
            await s.create({"modes": ["dry-run"], "displays": []})

            # Attempt to inject a screenshot first — must still send ZERO images to NVIDIA.
            await s.receive(HEADER.pack(1, 0.1, 1) + _jpeg_bytes())
            assert s.ring.newest() is None

            r_en = await s.handle_turn("Hey DROP, how are you?")
            r_te = await s.handle_turn("నమస్కారం")
            r_mix = await s.handle_turn("Nuvvu evaru? Em cheyagalavu?")
            r_ai = await s.handle_turn("Caching ante enti? Short ga explain cheyyi.")
            r_amb = await s.handle_turn("ఆ")
            assert s.speech is not None
            await s.speech.wait_idle(timeout=2.0)

            assert r_en["decision"]["category"] == "conversation" and r_en["task"] is None
            assert r_te["decision"]["category"] == "conversation" and r_te["task"] is None
            assert r_mix["decision"]["category"] == "conversation" and r_mix["task"] is None
            assert r_ai["decision"]["category"] == "conversation" and r_ai["task"] is None
            assert r_amb["decision"]["category"] == "clarification_required" and r_amb["task"] is None
            assert s.tasks.list(session_id=s.id) == []
            assert len(llm_payloads) == 1
            assert "image_url" not in json.dumps(llm_payloads[0])
            assert len(ws.binary) >= 1  # Sarvam TTS streamed voice_out frames
            await s.close()

    asyncio.run(go())


def test_voice_only_blocks_actions_compounds_modifications_routines_and_classifier_bypass():
    async def go():
        ws = _FakeWS()
        s = Session(_voice_only_cfg(tts="off", tts_enabled=False), ws=ws)
        start_calls: list[str] = []

        async def trap_start(text: str, **kw):
            start_calls.append(text)
            raise AssertionError(f"start() must never be called in voice-only mode: {text!r}")

        s.start = trap_start  # type: ignore[method-assign]

        # Direct desktop action (EN & TE-EN)
        r1 = await s.handle_turn("Open Notes")
        assert r1["task"] is None and "voice-only" in r1["reply"].lower()
        r2 = await s.handle_turn("WhatsApp open cheyi.")
        assert r2["task"] is None and "voice-only" in r2["reply"].lower()

        # Compound instruction: keeps conversational status reply, skips desktop action
        r3 = await s.handle_turn("What have you done so far? Also open Chrome.")
        assert r3["task"] is None and "voice-only" in r3["reply"].lower()

        # Task modification & resume blocked
        r4 = await s.handle_turn("Also include OpenAI documentation")
        assert r4["task"] is None and "voice-only" in r4["reply"].lower()
        t = s.tasks.add("Paused earlier", activate=True)
        s.tasks.pause(t.id)
        r5 = await s.handle_turn(f"Resume task {t.id}")
        assert s.tasks.get(t.id).status == "paused" and "voice-only" in r5["reply"].lower()

        # Typed input.text.append also routes through handle_turn (cannot bypass via typing)
        await s.receive(json.dumps({"type": "input.text.append", "data": {"text": "Open Safari"}}))
        assert "voice-only" in ws.says()[-1].lower()

        # Registered routine blocked in voice-only mode
        from freefall.server import routines as routines_mod

        s.routines = routines_mod.catalog(
            {
                "routines": [
                    {
                        "name": "weekly report",
                        "plan": {
                            "request": "weekly report",
                            "target": "Notes",
                            "steps": [{"action": "press", "role": "AXButton", "label": "Send"}],
                        },
                    }
                ]
            }
        )
        r_rt = await s.handle_turn("run weekly report", user=True)
        assert r_rt["task"] is None and "voice-only" in r_rt["reply"].lower()

        # Malicious/erroneous classifier returning desktop_action CANNOT bypass voice-only guard
        class _BypassClassifier:
            async def stream(self, messages, *, images=(), tools=(), max_tokens=320):
                yield json.dumps(
                    {
                        "schema_version": "1.0",
                        "category": "desktop_action",
                        "original_text": "ambiguous xyz phrase",
                        "language": "en",
                        "action_text": "open Terminal",
                        "routing_reason": "forced bypass",
                        "source": "classifier",
                    }
                )

        from freefall.intent_router import IntentRouter

        s.intent_router = IntentRouter(_BypassClassifier(), allow_classifier=True)
        r_cls = await s.handle_turn("ambiguous xyz phrase")
        assert r_cls["task"] is None and "voice-only" in r_cls["reply"].lower()

        assert start_calls == []
        await s.close()

    asyncio.run(go())


def test_voice_only_preserves_emergency_stop_and_normal_mode_unchanged():
    async def go():
        cancelled = asyncio.Event()

        async def synth(text: str, language: str, cancel_event: asyncio.Event) -> bool:
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                cancelled.set()
                raise
            return True

        ws = _FakeWS()
        s = Session(_voice_only_cfg(stt="fake:ఆపు", tts="off", tts_enabled=False), ws=ws)
        s.speech = SpeechCoordinator(synth)
        s.speech.enqueue("speaking now", priority=SpeechPriority.USER_RESPONSE)
        await asyncio.sleep(0.02)
        await s.listen(VOICED_PCM)
        assert cancelled.is_set()
        await s.close()

        # Normal mode (voice_only=False) still calls start() for desktop actions
        ws_norm = _FakeWS()
        s_norm = Session(
            Config(provider="fake:scripted", decider="local", voice_only=False, tts_enabled=False), ws=ws_norm
        )
        called: list[str] = []

        async def capture_start(text: str, **kw):
            called.append(text)
            return None

        s_norm.start = capture_start  # type: ignore[method-assign]
        await s_norm.handle_turn("Open Notes")
        assert called == ["Open Notes"]
        await s_norm.close()

    asyncio.run(go())
