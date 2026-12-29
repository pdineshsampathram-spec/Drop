"""Offline M4.3.2 tests for TTS streaming telemetry, buffering math, and concise fallback replies.

Uses deterministic synthetic PCM16LE WAV streams and a controlled monotonic clock.
Never calls Sarvam, Gemini, or any external API, never touches `~/.freefall/tasks.sqlite`.
"""

from __future__ import annotations

import asyncio
import struct
from pathlib import Path
from typing import Any

import brain_host
import httpx
import pytest

from freefall.audio import sarvam_tts as sarvam_mod
from freefall.audio.sarvam_tts import (
    DEFAULT_FRAME_CHUNK_BYTES,
    VOICE_OUT_RATE,
    SarvamTTS,
    SarvamTTSError,
    TTSTiming,
)
from freefall.audio.speech_coordinator import SpeechCoordinator, SpeechPriority
from freefall.automation.feedback import (
    format_missing_provider_reply,
    format_unsupported_destination_reply,
)
from freefall.automation.voice_map import match_unsupported_search_destination
from freefall.config import Config, load_drop_config
from freefall.providers import _http
from freefall.server.session import Session

_DUMMY_KEY = "sk_sarvam_m432_dummy_secret_value_12345"
_BYTES_PER_MS = (VOICE_OUT_RATE * 2) / 1000.0  # 48.0 bytes/ms for 24 kHz mono PCM16LE


@pytest.fixture(autouse=True)
def _pin_macos_host(monkeypatch: pytest.MonkeyPatch) -> None:
    brain_host.as_brain_host(monkeypatch, "macos")


def _make_wav(pcm: bytes, *, sentinel: bool = True) -> bytes:
    fmt = struct.pack("<HHIIHH", 1, 1, VOICE_OUT_RATE, VOICE_OUT_RATE * 2, 2, 16)
    data_size = 0xFFFFFFFF if sentinel else len(pcm)
    riff_size = 0xFFFFFFFF if sentinel else (36 + len(pcm))
    return (
        b"RIFF"
        + struct.pack("<I", riff_size)
        + b"WAVE"
        + b"fmt "
        + struct.pack("<I", 16)
        + fmt
        + b"data"
        + struct.pack("<I", data_size)
        + pcm
    )


class _Clock:
    """Deterministic fake monotonic clock (seconds) for exact gap/RTF assertions."""

    def __init__(self, initial: float = 10.0) -> None:
        self.t = initial

    def now(self) -> float:
        return self.t

    def advance_ms(self, ms: float) -> None:
        self.t += ms / 1000.0


class _TimedStream(httpx.AsyncByteStream):
    def __init__(self, steps: list[tuple[float, bytes]], clock: _Clock, *, on_after: Any = None) -> None:
        self._steps = steps
        self._clock = clock
        self._on_after = on_after

    async def __aiter__(self):
        for idx, (delay_ms, chunk) in enumerate(self._steps):
            self._clock.advance_ms(delay_ms)
            yield chunk
            if self._on_after is not None:
                self._on_after(idx)


def _patch_http(monkeypatch: pytest.MonkeyPatch, handler: Any) -> None:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(_http, "client", lambda _url: client)


async def _drain(tts: SarvamTTS, text: str, *, cancel_event: asyncio.Event | None = None) -> list[bytes]:
    return [c async for c in tts.stream_pcm(text, cancel_event=cancel_event)]


# ---------------------------------------------------------------------------
# A. TTS timing calculations (fast, realtime, slow, zero, single, burst, cancel, error)
# ---------------------------------------------------------------------------


def test_a_timing_fast_realtime_and_slow_rtf_calculations() -> None:
    # Fast (Turn 1 reference: 7440 ms audio synthesized in 1064.5 ms -> rtf = 0.1431)
    fast = TTSTiming(pcm_bytes=int(7440 * _BYTES_PER_MS), total_ms=1064.5)
    assert fast.audio_duration_ms == 7440.0
    assert fast.rtf == pytest.approx(1064.5 / 7440.0, abs=1e-4)
    assert fast.rtf is not None and fast.rtf < 1.0

    # Real-time (rtf == 1.0)
    rt = TTSTiming(pcm_bytes=int(5000 * _BYTES_PER_MS), total_ms=5000.0)
    assert rt.audio_duration_ms == 5000.0
    assert rt.rtf == pytest.approx(1.0, abs=1e-4)

    # Slow (Turn 3 reference: 15200 ms audio synthesized in 53410.6 ms -> rtf = 3.5139)
    slow = TTSTiming(pcm_bytes=int(15200 * _BYTES_PER_MS), total_ms=53410.6)
    assert slow.audio_duration_ms == 15200.0
    assert slow.rtf == pytest.approx(53410.6 / 15200.0, abs=1e-4)
    assert slow.rtf is not None and slow.rtf > 1.0


def test_a_timing_zero_and_missing_duration_are_safe() -> None:
    zero = TTSTiming(pcm_bytes=0, total_ms=120.0)
    assert zero.audio_duration_ms == 0.0
    assert zero.rtf is None
    assert zero.avg_gap_ms is None
    assert zero.max_gap_ms is None

    no_total = TTSTiming(pcm_bytes=9600, total_ms=None)
    assert no_total.audio_duration_ms == 200.0
    assert no_total.rtf is None

    bad_rate = TTSTiming(pcm_bytes=9600, total_ms=100.0, sample_rate_hz=0)
    assert bad_rate.audio_duration_ms == 0.0
    assert bad_rate.rtf is None


def test_a_single_frame_stream_has_no_interframe_gap(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _Clock()
    monkeypatch.setattr(sarvam_mod.time, "perf_counter", clock.now)
    pcm = b"\x01\x00" * 1000  # 2000 B < 4096 B
    wav = _make_wav(pcm)
    _patch_http(monkeypatch, lambda _r: httpx.Response(200, stream=_TimedStream([(150.0, wav)], clock)))

    tts = SarvamTTS(api_key=_DUMMY_KEY, frame_chunk_bytes=4096)
    chunks = asyncio.run(_drain(tts, "short"))
    assert [len(c) for c in chunks] == [2000]
    t = tts.last_timing
    assert t.chunks_emitted == 1
    assert t.ttfa_ms == pytest.approx(150.0, abs=0.01)
    assert t.total_ms == pytest.approx(150.0, abs=0.01)
    assert t.avg_gap_ms is None
    assert t.max_gap_ms is None
    assert t.audio_duration_ms == pytest.approx(2000 / _BYTES_PER_MS, abs=0.05)
    assert t.rtf is not None and t.rtf > 1.0
    assert t.buffered is False


def test_a_multiple_and_bursty_arrivals_compute_exact_avg_and_max_gaps(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _Clock()
    monkeypatch.setattr(sarvam_mod.time, "perf_counter", clock.now)
    frame_bytes = 4096
    pcm = b"\x02\x00" * (frame_bytes * 2)  # 4 full frames = 16,384 B
    wav = _make_wav(pcm)
    hdr = wav[:44]
    # Frame 1 at t=100, Frame 2 at t=150 (gap 50), Frame 3 at t=750 (gap 600), Frame 4 at t=760 (gap 10)
    steps = [
        (100.0, hdr + pcm[:frame_bytes]),
        (50.0, pcm[frame_bytes : frame_bytes * 2]),
        (600.0, pcm[frame_bytes * 2 : frame_bytes * 3]),
        (10.0, pcm[frame_bytes * 3 :]),
    ]
    _patch_http(monkeypatch, lambda _r: httpx.Response(200, stream=_TimedStream(steps, clock)))

    tts = SarvamTTS(api_key=_DUMMY_KEY, frame_chunk_bytes=frame_bytes)
    chunks = asyncio.run(_drain(tts, "bursty"))
    assert len(chunks) == 4
    assert b"".join(chunks) == pcm
    t = tts.last_timing
    assert t.ttfa_ms == pytest.approx(100.0, abs=0.01)
    assert t.total_ms == pytest.approx(760.0, abs=0.01)
    # Gaps: [50, 600, 10] -> avg = 220.0, max = 600.0
    assert t.avg_gap_ms == pytest.approx(220.0, abs=0.01)
    assert t.max_gap_ms == pytest.approx(600.0, abs=0.01)
    assert t.ok is True


def test_a_cancellation_and_exception_reset_metrics_cleanly_across_turns(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _Clock()
    monkeypatch.setattr(sarvam_mod.time, "perf_counter", clock.now)
    frame_bytes = 4096
    pcm = b"\x03\x00" * (frame_bytes * 2)
    wav = _make_wav(pcm)
    ev = asyncio.Event()

    def _cancel_after_first(idx: int) -> None:
        if idx == 1:
            ev.set()

    steps = [
        (120.0, wav[: 44 + frame_bytes]),
        (400.0, wav[44 + frame_bytes : 44 + frame_bytes * 2]),
        (900.0, wav[44 + frame_bytes * 2 :]),
    ]
    _patch_http(
        monkeypatch,
        lambda _r: httpx.Response(200, stream=_TimedStream(steps, clock, on_after=_cancel_after_first)),
    )
    tts = SarvamTTS(api_key=_DUMMY_KEY, frame_chunk_bytes=frame_bytes)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_drain(tts, "cancel me", cancel_event=ev))
    assert tts.last_timing.cancelled is True
    assert tts.last_timing.ok is False
    assert tts.last_timing.error_code == "cancelled"
    assert tts.last_timing.chunks_emitted == 2
    assert tts.last_timing.max_gap_ms == pytest.approx(400.0, abs=0.01)

    # Error partway through next turn (HTTP 500) must NOT carry stale gap/pcm metrics.
    _patch_http(monkeypatch, lambda _r: httpx.Response(500, text=f"secret {_DUMMY_KEY}"))
    with pytest.raises(SarvamTTSError) as exc:
        asyncio.run(_drain(tts, "error turn"))
    assert exc.value.code == "tts_http_error"
    assert tts.last_timing.http_status == 500
    assert tts.last_timing.pcm_bytes == 0
    assert tts.last_timing.chunks_emitted == 0
    assert tts.last_timing.avg_gap_ms is None
    assert tts.last_timing.max_gap_ms is None
    assert tts.last_timing.rtf is None
    assert tts.last_timing.cancelled is False

    # Pre-cancelled next turn must also clear stale fields.
    ev2 = asyncio.Event()
    ev2.set()
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_drain(tts, "pre-cancel", cancel_event=ev2))
    assert tts.last_timing.http_status is None
    assert tts.last_timing.pcm_bytes == 0
    assert tts.last_timing.cancelled is True


# ---------------------------------------------------------------------------
# B. PCM frame timing vs HTTP transport boundaries
# ---------------------------------------------------------------------------


def test_b_misaligned_and_coalesced_http_chunks_measure_playable_frames_only(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _Clock()
    monkeypatch.setattr(sarvam_mod.time, "perf_counter", clock.now)
    frame_bytes = 4096
    pcm = bytes(i % 253 for i in range(frame_bytes * 2 + 1200))
    wav = _make_wav(pcm)
    # 1) Odd header + tiny HTTP fragments coalesced into frame 1:
    #    frame 1 emits ONLY when bytes reach 44 + 4096 = 4140 (at t = 10 + 20 + 30 + 40 = 100 ms).
    # 2) Long gap (500 ms) then 1 huge chunk carrying frame 2 + partial tail (1200 B).
    #    Emitted playable frames: frame 1 @ 100ms, frame 2 @ 600ms (gap 500ms), tail @ 600ms (gap 0ms).
    steps = [
        (10.0, wav[:17]),
        (20.0, wav[17:1001]),
        (30.0, wav[1001:2500]),
        (40.0, wav[2500:4140]),
        (500.0, wav[4140:]),
    ]
    _patch_http(monkeypatch, lambda _r: httpx.Response(200, stream=_TimedStream(steps, clock)))

    tts = SarvamTTS(api_key=_DUMMY_KEY, frame_chunk_bytes=frame_bytes)
    chunks = asyncio.run(_drain(tts, "frames"))
    assert [len(c) for c in chunks] == [frame_bytes, frame_bytes, 1200]
    assert b"".join(chunks) == pcm
    assert all(len(c) % 2 == 0 for c in chunks)
    t = tts.last_timing
    # Playable-frame TTFA is 100 ms (NOT 10 ms first HTTP fragment).
    assert t.ttfa_ms == pytest.approx(100.0, abs=0.01)
    # Inter-frame gaps: [500.0, 0.0] -> avg = 250.0, max = 500.0 (NOT HTTP fragment gaps [20, 30, 40, 500]).
    assert t.avg_gap_ms == pytest.approx(250.0, abs=0.01)
    assert t.max_gap_ms == pytest.approx(500.0, abs=0.01)


def test_b_single_huge_http_chunk_split_across_many_frames_is_o1_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _Clock()
    monkeypatch.setattr(sarvam_mod.time, "perf_counter", clock.now)
    frame_bytes = 2048
    n_frames = 50
    pcm = b"\x04\x00" * ((frame_bytes * n_frames) // 2)
    wav = _make_wav(pcm)
    _patch_http(monkeypatch, lambda _r: httpx.Response(200, stream=_TimedStream([(80.0, wav)], clock)))

    tts = SarvamTTS(api_key=_DUMMY_KEY, frame_chunk_bytes=frame_bytes)
    chunks = asyncio.run(_drain(tts, "many"))
    assert len(chunks) == n_frames
    assert b"".join(chunks) == pcm
    t = tts.last_timing
    assert t.ttfa_ms == pytest.approx(80.0, abs=0.01)
    assert t.avg_gap_ms == pytest.approx(0.0, abs=0.01)
    assert t.max_gap_ms == pytest.approx(0.0, abs=0.01)
    # Verify strictly O(1) timing state — no growing list/deque anywhere on TTSTiming.
    for val in vars(t).values():
        assert not isinstance(val, (list, tuple, set, dict))


# ---------------------------------------------------------------------------
# C. Telemetry privacy & no cross-turn leak
# ---------------------------------------------------------------------------


def test_c_session_tts_log_emits_bounded_numeric_fields_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    clock = _Clock()
    monkeypatch.setattr(sarvam_mod.time, "perf_counter", clock.now)
    frame_bytes = 4096
    pcm = b"\x07\x00" * 4096  # 8192 B = 2 frames (~170.67 ms)
    wav = _make_wav(pcm)
    secret_text = "PRIVATE_SPOKEN_CONTENT_ABC987"
    steps = [(50.0, wav[: 44 + frame_bytes]), (120.0, wav[44 + frame_bytes :])]
    _patch_http(monkeypatch, lambda _r: httpx.Response(200, stream=_TimedStream(steps, clock)))

    async def _run() -> None:
        empty = tmp_path / "drop.toml"
        empty.write_text("", encoding="utf-8")
        cfg: Config = load_drop_config(
            path=empty,
            overrides={"persist_transcripts": False, "tts_enabled": True, "tts": "sarvam:bulbul:v4-flash"},
        )
        s = Session(cfg)
        s._tts = SarvamTTS(api_key=_DUMMY_KEY, frame_chunk_bytes=frame_bytes)
        coord = s.ensure_speech()
        assert isinstance(coord, SpeechCoordinator)
        sent: list[bytes] = []

        async def _emit(_kind: int, payload: bytes) -> None:
            sent.append(payload)

        s.emit_media = _emit  # type: ignore[method-assign]
        coord.enqueue(secret_text, priority=SpeechPriority.USER_RESPONSE, language="en-IN")
        await coord.wait_idle(timeout=2.0)
        assert b"".join(sent) == pcm

        # Emit a second cancelled turn; ensure zero stale audio_ms/rtf leak.
        ev_cancel = asyncio.Event()
        ev_cancel.set()
        with pytest.raises(asyncio.CancelledError):
            await s._stream_tts_to_client(secret_text, "en-IN", ev_cancel)

        await s.close()

    asyncio.run(_run())
    err = capsys.readouterr().err
    assert "tts: status=200 ok=true cancelled=false" in err
    assert "ttfa_ms=50.0 total_ms=170.0 audio_ms=170.7 rtf=0.996" in err
    assert "avg_gap_ms=120.0 max_gap_ms=120.0 pcm_bytes=8192 chunks=2 buffered=false" in err
    assert "tts: status=none ok=false cancelled=true" in err
    assert "audio_ms=0.0 rtf=none avg_gap_ms=none max_gap_ms=none pcm_bytes=0 chunks=0 buffered=false" in err
    for forbidden in (secret_text, _DUMMY_KEY, "api-subscription-key", "PRIVATE_SPOKEN", "PCM"):
        assert forbidden not in err


# ---------------------------------------------------------------------------
# D. Concise localized missing-provider and unsupported-destination replies
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lang", ["en", "te", "mixed"])
def test_d_missing_provider_reply_is_concise_truthful_and_safe(lang: str) -> None:
    msg = format_missing_provider_reply(lang=lang)  # type: ignore[arg-type]
    # Substantially shorter than previous ~195-210 chars (~15.2 s) -> target ~65-85 chars.
    assert 50 <= len(msg) <= 90, (lang, len(msg), msg)
    low = msg.lower()
    for forbidden in ("missingkey", "gemini_api_key", "traceback", "exception", "that did not work", "sk_"):
        assert forbidden not in low
    assert "youtube" in low or "యూట్యూబ్" in msg
    if lang == "en":
        assert "didn't run" in low and "reasoning" in low
    elif lang == "mixed":
        assert "run cheyyaledu" in low and "reasoning" in low
    else:
        assert "రన్ కాలేదు" in msg and "రీజనింగ్" in msg


def test_d_unsupported_destination_formatter_sanitizes_and_localizes() -> None:
    assert match_unsupported_search_destination("Search GitHub for FastAPI.") == "GitHub"
    assert match_unsupported_search_destination("Search for Python documentation on docs.python.org.") == "docs.python.org"
    assert match_unsupported_search_destination("Find AI tutorials on Google.") == "Google"
    assert match_unsupported_search_destination("Search YouTube for GitHub tutorials.") is None
    assert match_unsupported_search_destination("Find my Downloads folder.") is None
    assert match_unsupported_search_destination("What is GitHub?") is None
    assert "github.com" in format_unsupported_destination_reply("github.com", lang="en").lower()
    # Path/query injection or huge label falls back cleanly.
    bad = format_unsupported_destination_reply("evil.com/path?token=SECRET", lang="en")
    assert "SECRET" not in bad and "that site" in bad.lower()
    assert "యూట్యూబ్" in format_unsupported_destination_reply("GitHub", lang="te")
    assert "youtube" in format_unsupported_destination_reply("GitHub", lang="mixed").lower()


# ---------------------------------------------------------------------------
# E. Offline buffering-policy evaluation (evidence supporting deferral)
# ---------------------------------------------------------------------------


def test_e_buffering_math_confirms_fixed_prebuffer_cannot_fix_slow_turn3() -> None:
    # Existing coalescing frame duration at 24 kHz mono PCM16 (48 B/ms)
    frame_ms = DEFAULT_FRAME_CHUNK_BYTES / _BYTES_PER_MS
    assert DEFAULT_FRAME_CHUNK_BYTES == 16384
    assert frame_ms == pytest.approx(341.33, abs=0.05)

    # Observed reference streams:
    # Turn 1 (fast): 7.44 s audio in 1.0645 s -> rtf = 0.143 (zero prebuffer needed)
    # Turn 3 (slow): 15.20 s audio in 53.4106 s -> rtf = 3.514 (deficit = 38.21 s)
    t1 = TTSTiming(pcm_bytes=int(7440 * _BYTES_PER_MS), total_ms=1064.5)
    t3 = TTSTiming(pcm_bytes=int(15200 * _BYTES_PER_MS), total_ms=53410.6)
    deficit_ms = (t3.total_ms or 0.0) - t3.audio_duration_ms
    assert t1.rtf is not None and t1.rtf < 0.2
    assert t3.rtf is not None and t3.rtf > 3.0
    assert deficit_ms == pytest.approx(38210.6, abs=0.1)
    # A 250 ms fixed prebuffer covers < 0.7% of Turn 3's deficit while more than doubling Turn 1's 221 ms TTFA.
    assert (250.0 / deficit_ms) < 0.007
    assert t1.buffered is False and t3.buffered is False
