"""Offline M4.1.1 tests:
1. Terminal Thinking-state lifecycle across every `listen()` / `handle_turn()` exit path.
2. Bounded PCM chunk coalescing in `SarvamTTS.stream_pcm()`.
3. Privacy-safe structural TTS telemetry (`tts:` / `tts_error:`).
4. Friendly EN/TE/mixed `ConversationResponder` fallback without Gemini.
5. Read-only `Session.runtime_status()` operational observability fields.
"""

from __future__ import annotations

import asyncio
import struct
from pathlib import Path
from typing import Any

import brain_host
import httpx
import pytest
from test_p021_voice_clarification_and_confirm import _drain_speech, _make_session

from freefall.audio import sarvam_tts as sarvam_mod
from freefall.audio.sarvam_tts import SarvamTTS, SarvamTTSError
from freefall.audio.speech_coordinator import SpeechCoordinator, SpeechPriority
from freefall.audio.stt import MissingSTTKey
from freefall.config import Config, load_drop_config
from freefall.conversation import ConversationResponder
from freefall.providers import _http
from freefall.server.dispatch import MissingKey
from freefall.server.session import HEADER, Session

_DUMMY_KEY = "sk_sarvam_test_secret_do_not_log_98765"


@pytest.fixture(autouse=True)
def _pin_macos_host(monkeypatch: pytest.MonkeyPatch) -> None:
    brain_host.as_brain_host(monkeypatch, "macos")


def _make_wav(pcm: bytes, *, rate: int = 24000, sentinel: bool = False) -> bytes:
    fmt = struct.pack("<HHIIHH", 1, 1, rate, rate * 2, 2, 16)
    data_size = 0xFFFFFFFF if sentinel else len(pcm)
    riff_size = 0xFFFFFFFF if sentinel else (36 + len(pcm))
    return b"RIFF" + struct.pack("<I", riff_size) + b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", data_size) + pcm


class _ChunkedStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes], *, on_chunk: Any = None) -> None:
        self._chunks = chunks
        self._on_chunk = on_chunk

    async def __aiter__(self):
        for idx, ch in enumerate(self._chunks):
            yield ch
            if self._on_chunk is not None:
                self._on_chunk(idx)


def _patch_http(monkeypatch: pytest.MonkeyPatch, handler: Any) -> None:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(_http, "client", lambda _url: client)


def _labels(ws: Any) -> list[str]:
    return [str(e.get("label")) for e in ws.events_of("computer.label.updated")]


def _pcm_msg(samples: int = 160, seq: int = 1) -> bytes:
    return HEADER.pack(2, float(seq), seq) + (b"\x01\x00" * samples)


# ---------------------------------------------------------------------------
# 1. Thinking-state terminal lifecycle
# ---------------------------------------------------------------------------


def test_conversation_no_provider_emits_single_terminal_listening_and_speaks(tmp_path: Path) -> None:
    async def _run() -> None:
        s, ws, state = await _make_session(tmp_path, preferred_reply_language="mixed")
        ws.events.clear()
        assert s.status == "Listening"
        out = await s.handle_turn("What is quantum computing?")
        await _drain_speech(s)
        assert out["task"] is None
        assert out["decision"]["category"] == "conversation"
        assert _labels(ws) == ["Listening"]
        assert state["tts_calls"]
        assert "AI reasoning provider" in state["tts_calls"][-1]["text"]
        assert "answer ivvaledu" in state["tts_calls"][-1]["text"]
        await s.close()

    asyncio.run(_run())


def test_missing_key_fallback_emits_single_terminal_listening(tmp_path: Path) -> None:
    async def _run() -> None:
        s, ws, state = await _make_session(tmp_path, preferred_reply_language="en")
        ws.events.clear()

        async def _raise_missing(*_a: Any, **_k: Any) -> Any:
            raise MissingKey("gemini", "GEMINI_API_KEY")

        s.start = _raise_missing  # type: ignore[method-assign]
        out = await s.handle_turn("Open Notes privately")
        await _drain_speech(s)
        assert out["task"] is None
        assert _labels(ws) == ["Listening"]
        assert state["tts_calls"]
        await s.close()

    asyncio.run(_run())


def test_clarification_and_task_control_emit_terminal_listening(tmp_path: Path) -> None:
    async def _run() -> None:
        s, ws, _state = await _make_session(tmp_path, preferred_reply_language="mixed")
        ws.events.clear()
        out1 = await s.handle_turn("What is the status?")
        assert out1["decision"]["category"] == "task_control"
        assert out1["task"] is None
        assert _labels(ws) == ["Listening"]

        out2 = await s.handle_turn("YouTube lo ediya video search chey.")
        assert out2.get("pending_clarification") is True
        assert out2["task"] is None
        assert _labels(ws) == ["Listening", "Listening"]
        await s.close()

    asyncio.run(_run())


def test_empty_transcript_and_asr_errors_emit_error_without_duplicate_listening(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from freefall.server import session as session_mod

    monkeypatch.setattr(session_mod, "heard_speech", lambda _pcm, _rate: True)

    async def _run() -> None:
        s, ws, _state = await _make_session(tmp_path)
        ws.events.clear()
        await s.listen(b"", transcript="   ")
        assert ws.events_of("error")[-1] == {"code": "audio", "message": "No speech heard"}
        assert _labels(ws) == []

        async def _no_stt_key(_pcm: bytes) -> str:
            raise MissingSTTKey("sarvam", "SARVAM_API_KEY")

        s.transcribe = _no_stt_key  # type: ignore[method-assign]
        await s.listen(b"\x01\x00" * 4000)
        assert ws.events_of("error")[-1]["code"] == "audio"
        assert _labels(ws) == []
        await s.close()

    asyncio.run(_run())


def test_standalone_cancelled_and_unexpected_exception_clear_thinking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from freefall.server import session as session_mod

    monkeypatch.setattr(session_mod, "heard_speech", lambda _pcm, _rate: True)

    async def _run() -> None:
        s, ws, _state = await _make_session(tmp_path)
        ws.events.clear()

        async def _cancelled_stt(_pcm: bytes) -> str:
            raise asyncio.CancelledError("manual cancel")

        s.transcribe = _cancelled_stt  # type: ignore[method-assign]
        with pytest.raises(asyncio.CancelledError):
            await s.listen(b"\x01\x00" * 4000)
        assert _labels(ws) == ["Listening"]

        async def _boom(*_a: Any, **_k: Any) -> Any:
            raise RuntimeError("boom")

        s.start = _boom  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="boom"):
            await s.handle_turn("Open Notes")
        assert _labels(ws) == ["Listening", "Listening"]
        await s.close()

    asyncio.run(_run())


def test_guard_tripped_clears_thinking_and_stop_keeps_paused(tmp_path: Path) -> None:
    async def _run() -> None:
        s, ws, _state = await _make_session(tmp_path)
        ws.events.clear()
        s.guard_tripped = lambda: True  # type: ignore[method-assign]
        await s.listen(b"", transcript="hello")
        assert _labels(ws) == ["Listening"]

        s.guard_tripped = lambda: False  # type: ignore[method-assign]
        await s.listen(b"", transcript="stop")
        assert s.status == "Paused"
        assert _labels(ws)[-1] == "Paused"
        assert "Listening" not in _labels(ws)[1:]
        await s.close()

    asyncio.run(_run())


def test_running_task_is_never_marked_idle_by_status_turn(tmp_path: Path) -> None:
    async def _run() -> None:
        s, ws, _state = await _make_session(tmp_path)
        t = s.tasks.add("Active desktop task", activate=True, session_id=s.id)
        s.current = t.id
        await s.label("Working")
        ws.events.clear()

        out = await s.handle_turn("What is the status?")
        assert out["decision"]["category"] == "task_control"
        assert s.status == "Working"
        assert _labels(ws) == []
        s.current = None
        await s.close()

    asyncio.run(_run())


def test_older_turn_cannot_overwrite_newer_turn_or_new_ptt_recording(tmp_path: Path) -> None:
    async def _run() -> None:
        s, ws, _state = await _make_session(tmp_path)
        ws.events.clear()
        entered = asyncio.Event()
        release = asyncio.Event()

        async def _slow_start(*_a: Any, **_k: Any) -> Any:
            entered.set()
            await release.wait()
            return None

        s.start = _slow_start  # type: ignore[method-assign]
        t1 = asyncio.create_task(s.handle_turn("Open Notes"))
        await entered.wait()

        # Start a newer PTT recording before turn 1 completes.
        s.media(_pcm_msg(seq=1))
        assert s._ptt_recording_active is True
        release.set()
        await t1
        assert _labels(ws) == []

        # Also test a newer handle_turn() overtaking an older handle_turn().
        s._ptt_recording_active = False
        s.audio.clear()
        entered2 = asyncio.Event()
        release2 = asyncio.Event()

        async def _gated_start(text: str, **_k: Any) -> Any:
            if "first" in text:
                entered2.set()
                await release2.wait()
            return None

        s.start = _gated_start  # type: ignore[method-assign]
        old_t = asyncio.create_task(s.handle_turn("Open Notes first"))
        await entered2.wait()
        new_t = asyncio.create_task(s.handle_turn("Open Notes second"))
        await new_t
        assert _labels(ws) == ["Listening"]
        release2.set()
        await old_t
        assert _labels(ws) == ["Listening"]
        await s.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 2. Sarvam TTS bounded PCM coalescing
# ---------------------------------------------------------------------------


def test_sarvam_tts_coalesces_small_odd_and_large_fragments_with_exact_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    pcm = bytes((i % 251 for i in range(10_000)))  # 10,000 B (5,000 PCM16 samples)
    wav = _make_wav(pcm, sentinel=True)
    # Odd splits across header AND PCM samples, then one huge fragment > frame_chunk_bytes.
    raw_chunks = [wav[:15], wav[15:47], wav[47:546], wav[546:1547], wav[1547:9747], wav[9747:]]
    _patch_http(monkeypatch, lambda _r: httpx.Response(200, stream=_ChunkedStream(raw_chunks)))

    tts = SarvamTTS(api_key=_DUMMY_KEY, frame_chunk_bytes=4096)

    async def _collect() -> list[bytes]:
        return [c async for c in tts.stream_pcm("hello")]

    out_chunks = asyncio.run(_collect())
    assert [len(c) for c in out_chunks] == [4096, 4096, 1808]
    assert b"".join(out_chunks) == pcm
    assert all(len(c) > 0 and len(c) % 2 == 0 for c in out_chunks)
    assert tts.last_timing.http_status == 200
    assert tts.last_timing.pcm_bytes == len(pcm)
    assert tts.last_timing.chunks_emitted == 3
    assert tts.last_timing.ok is True
    assert tts.last_timing.cancelled is False
    assert tts.last_timing.ttfa_ms is not None
    assert tts.last_timing.total_ms is not None


def test_sarvam_tts_single_partial_frame_and_bounded_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1) Stream smaller than frame_chunk_bytes still flushes final partial frame.
    small_pcm = b"\x02\x00" * 300  # 600 B
    small_wav = _make_wav(small_pcm)
    _patch_http(monkeypatch, lambda _r: httpx.Response(200, stream=_ChunkedStream([small_wav[:30], small_wav[30:]])))
    tts = SarvamTTS(api_key=_DUMMY_KEY, frame_chunk_bytes=4096)

    chunks = asyncio.run(_collect_all(tts, "tiny"))
    assert [len(c) for c in chunks] == [600]
    assert b"".join(chunks) == small_pcm

    # 2) Bounded incremental streaming: first frame arrives BEFORE later HTTP chunks are consumed.
    big_pcm = b"\x03\x00" * 6000  # 12,000 B
    big_wav = _make_wav(big_pcm, sentinel=True)
    consumed: list[int] = []
    parts = [big_wav[i : i + 2048] for i in range(0, len(big_wav), 2048)]
    _patch_http(
        monkeypatch,
        lambda _r: httpx.Response(200, stream=_ChunkedStream(parts, on_chunk=lambda idx: consumed.append(idx))),
    )

    async def _check_early_emit() -> None:
        first_seen_at = -1
        got: list[bytes] = []
        async for ch in tts.stream_pcm("streaming"):
            if first_seen_at < 0:
                first_seen_at = len(consumed)
            got.append(ch)
        assert 0 < first_seen_at < len(parts)
        assert b"".join(got) == big_pcm
        assert all(len(c) <= 4096 and len(c) % 2 == 0 for c in got)

    asyncio.run(_check_early_emit())


def test_sarvam_tts_empty_truncated_cancel_and_two_utterances(monkeypatch: pytest.MonkeyPatch) -> None:
    tts = SarvamTTS(api_key=_DUMMY_KEY, frame_chunk_bytes=4096)

    # Empty stream
    _patch_http(monkeypatch, lambda _r: httpx.Response(200, stream=_ChunkedStream([_make_wav(b"")])))
    with pytest.raises(SarvamTTSError) as empty_exc:
        asyncio.run(_collect_all(tts, "empty"))
    assert empty_exc.value.code == "tts_invalid_audio"
    assert tts.last_timing.chunks_emitted == 0
    assert tts.last_timing.ok is False

    # Truncated finite stream must NOT flush partial trailing bytes.
    trunc_pcm = b"\x04\x00" * 500
    trunc_wav = _make_wav(trunc_pcm)[:-10]
    _patch_http(monkeypatch, lambda _r: httpx.Response(200, stream=_ChunkedStream([trunc_wav])))
    emitted: list[bytes] = []

    async def _run_trunc() -> None:
        async for ch in tts.stream_pcm("trunc"):
            emitted.append(ch)

    with pytest.raises(SarvamTTSError):
        asyncio.run(_run_trunc())
    assert emitted == []

    # Cancel midway through streaming.
    ev = asyncio.Event()
    big_pcm = b"\x05\x00" * 5000  # 10,000 B
    big_wav = _make_wav(big_pcm, sentinel=True)

    def _on_chunk(idx: int) -> None:
        if idx == 1:
            ev.set()

    _patch_http(
        monkeypatch,
        lambda _r: httpx.Response(
            200,
            stream=_ChunkedStream([big_wav[:4200], big_wav[4200:8400], big_wav[8400:]], on_chunk=_on_chunk),
        ),
    )
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_collect_all(tts, "cancel", cancel_event=ev))
    assert tts.last_timing.cancelled is True
    assert tts.last_timing.ok is False
    assert tts.last_timing.error_code == "cancelled"

    # Two consecutive independent utterances must never mix bytes.
    pcm_a = b"\x11\x00" * 1500
    pcm_b = b"\x22\x00" * 2100
    seq = iter([_make_wav(pcm_a), _make_wav(pcm_b)])
    _patch_http(monkeypatch, lambda _r: httpx.Response(200, stream=_ChunkedStream([next(seq)])))
    out_a = b"".join(asyncio.run(_collect_all(tts, "first")))
    out_b = b"".join(asyncio.run(_collect_all(tts, "second")))
    assert out_a == pcm_a
    assert out_b == pcm_b


async def _collect_all(tts: SarvamTTS, text: str, *, cancel_event: asyncio.Event | None = None) -> list[bytes]:
    return [c async for c in tts.stream_pcm(text, cancel_event=cancel_event)]


# ---------------------------------------------------------------------------
# 3. Privacy-safe structural TTS telemetry & runtime_status()
# ---------------------------------------------------------------------------


def test_tts_telemetry_and_runtime_status_are_structural_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pcm = b"\x07\x00" * 2500  # 5,000 B
    secret_phrase = "SUPER_PRIVATE_SPOKEN_TEXT_XYZ"
    _patch_http(monkeypatch, lambda _r: httpx.Response(200, stream=_ChunkedStream([_make_wav(pcm)])))

    async def _run() -> None:
        empty = tmp_path / "drop.toml"
        empty.write_text("", encoding="utf-8")
        cfg: Config = load_drop_config(
            path=empty,
            overrides={"persist_transcripts": False, "tts_enabled": True, "tts": "sarvam:bulbul:v4-flash"},
        )
        s = Session(cfg)
        # Safe defaults before speech is initialized
        st0 = s.runtime_status()
        assert st0["turn_busy"] is False
        assert st0["ptt_recording_active"] is False
        assert st0["speech_speaking"] is False
        assert st0["speech_pending"] == 0
        assert st0["tts_error_count"] == 0
        assert st0["last_tts_status"] is None
        assert st0["last_tts_latency_ms"] is None

        s._tts = sarvam_mod.SarvamTTS(api_key=_DUMMY_KEY, frame_chunk_bytes=4096)
        coord = s.ensure_speech()
        assert isinstance(coord, SpeechCoordinator)
        sent_media: list[bytes] = []

        async def _capture_media(_kind: int, payload: bytes) -> None:
            sent_media.append(payload)

        s.emit_media = _capture_media  # type: ignore[method-assign]
        assert coord.enqueue(secret_phrase, priority=SpeechPriority.USER_RESPONSE, language="en-IN") is True
        await coord.wait_idle(timeout=2.0)
        assert [len(m) for m in sent_media] == [4096, 904]
        assert b"".join(sent_media) == pcm

        st1 = s.runtime_status()
        assert st1["last_tts_status"] == 200
        assert isinstance(st1["last_tts_latency_ms"], float)
        assert st1["tts_error_count"] == 0
        assert st1["speech_speaking"] is False
        assert st1["speech_pending"] == 0
        assert secret_phrase not in repr(st1)
        assert _DUMMY_KEY not in repr(st1)

        # HTTP 429 error telemetry must redact body and increment tts_error_count once.
        _patch_http(monkeypatch, lambda _r: httpx.Response(429, text=f"raw body {_DUMMY_KEY} {secret_phrase}"))
        assert coord.enqueue(secret_phrase, priority=SpeechPriority.USER_RESPONSE, language="en-IN") is True
        await coord.wait_idle(timeout=2.0)
        st2 = s.runtime_status()
        assert st2["tts_error_count"] == 1
        assert st2["last_tts_status"] == 429
        await s.close()

    asyncio.run(_run())
    err_out = capsys.readouterr().err
    assert "tts: status=200 ok=true cancelled=false" in err_out
    assert "pcm_bytes=5000 chunks=2" in err_out
    assert "tts: status=429 ok=false cancelled=false" in err_out
    assert "err=SarvamTTSError" in err_out
    assert "tts_error: kind=user_response cls=SarvamTTSError status=429" in err_out
    for forbidden in (secret_phrase, _DUMMY_KEY, "api-subscription-key", "raw body"):
        assert forbidden not in err_out


# ---------------------------------------------------------------------------
# 4. Friendly conversation fallback without Gemini
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lang", ["en", "te", "mixed"])
def test_conversation_fallback_without_provider_is_friendly_and_localized(lang: str) -> None:
    resp = asyncio.run(ConversationResponder(None).respond("What is quantum computing?", language=lang))  # type: ignore[arg-type]
    assert resp.error_code == "ai_unavailable"
    assert resp.mode == "deterministic"
    low = resp.text.lower()
    for forbidden in ("missingkey", "gemini_api_key", "traceback", "exception", "that did not work"):
        assert forbidden not in low
    assert "youtube" in low or "యూట్యూబ్" in resp.text
    assert "local" in low or "లోకల్" in resp.text or "supported" in low or "పనిచేస్తాయి" in resp.text or "అందుబాటులో" in resp.text
    if lang == "en":
        assert "did not provide an answer" in low
    elif lang == "mixed":
        assert "answer ivvaledu" in low
    else:
        assert "సమాధానం ఇవ్వలేదు" in resp.text
