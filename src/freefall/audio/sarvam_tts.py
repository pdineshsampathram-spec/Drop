"""Sarvam AI (`bulbul:v4-flash`) streaming TTS outputting 24 kHz mono PCM16LE.

Matches the verified Sarvam streaming endpoint (`POST {base_url}/text-to-speech/stream`):
- Header: `api-subscription-key: <SARVAM_API_KEY>`
- JSON body: `text`, `language_code`, `model`, `speaker`, `output_audio_codec="wav"`,
  `speech_sample_rate=24000`.

Why RIFF/WAVE decoding is validated explicitly:
- A matching 24 kHz sample rate does NOT imply raw PCM16LE encoding.
- `IncrementalWavParser` validates the RIFF/WAVE header, enforces PCM format tag 1,
  mono channel count, 16-bit depth, and 24 kHz sample rate, handles Sarvam's streaming
  `0xFFFFFFFF` data sentinel, strips container bytes across arbitrary network chunk
  boundaries, and emits strictly frame-aligned raw PCM16LE samples for Freefall's
  `voice_out` binary frames (kind 3). Pure stdlib `struct`, zero FFmpeg dependency.
"""

from __future__ import annotations

import asyncio
import struct
import time
from dataclasses import dataclass, field
from typing import AsyncIterator, Protocol

import httpx

from ..config import Config, split_spec
from ..providers import _http
from ..redact import redact_provider_text

DEFAULT_SARVAM_BASE_URL = "https://api.sarvam.ai"
DEFAULT_SARVAM_TTS_MODEL = "bulbul:v4-flash"
DEFAULT_SARVAM_SPEAKER = "kavitha_te_conversation"
DEFAULT_SARVAM_TTS_LANGUAGE = "te-IN"
VOICE_OUT_RATE = 24000
VOICE_OUT_CHANNELS = 1
VOICE_OUT_BITS = 16
DEFAULT_FRAME_CHUNK_BYTES = 16384  # even-byte aligned (~341 ms at 24 kHz mono PCM16)
DEFAULT_MAX_PCM_BYTES = 4 * 1024 * 1024
_SENTINEL_SIZE = 0xFFFFFFFF


class SarvamTTSError(RuntimeError):
    """Sanitized Sarvam TTS / WAV decoding error."""

    def __init__(self, message: str, *, code: str = "tts_error", status: int | None = None) -> None:
        super().__init__(redact_provider_text(message))
        self.code = code
        self.status = status


class MissingTTSKey(RuntimeError):
    """Raised when the configured TTS vendor has no API key."""

    def __init__(self, name: str) -> None:
        super().__init__(f"no API key for TTS {name}")


@dataclass(frozen=True)
class WavHeader:
    """Validated RIFF/WAVE PCM header."""

    audio_format: int
    channels: int
    sample_rate_hz: int
    bit_depth: int
    data_size_bytes: int | None  # None when streaming sentinel 0xFFFFFFFF is used

    @property
    def frame_bytes(self) -> int:
        return self.channels * (self.bit_depth // 8)


@dataclass
class TTSTiming:
    """Bounded O(1) timing and decoded-audio metrics for one synthesis call.

    Inter-frame gaps (`avg_gap_ms`, `max_gap_ms`) are measured at the server-side
    playable PCM-frame emit point right after WAV parsing and `frame_chunk_bytes`
    coalescing — NOT at raw HTTP chunk boundaries and NOT at client CoreAudio playback.
    """

    http_status: int | None = None
    ttfa_ms: float | None = None
    http_complete_ms: float | None = None
    total_ms: float | None = None
    pcm_bytes: int = 0
    chunks_emitted: int = 0
    avg_gap_ms: float | None = None
    max_gap_ms: float | None = None
    buffered: bool = False
    ok: bool = False
    cancelled: bool = False
    error_code: str = ""
    sample_rate_hz: int = VOICE_OUT_RATE
    channels: int = VOICE_OUT_CHANNELS
    bit_depth: int = VOICE_OUT_BITS
    _gap_count: int = field(default=0, repr=False, compare=False)
    _gap_sum_ms: float = field(default=0.0, repr=False, compare=False)

    @property
    def duration_ms(self) -> float:
        bytes_per_s = self.sample_rate_hz * self.channels * (self.bit_depth // 8)
        return round((self.pcm_bytes / float(bytes_per_s)) * 1000.0, 2) if bytes_per_s > 0 else 0.0

    @property
    def audio_duration_ms(self) -> float:
        """Decoded playable PCM16 duration in milliseconds (0.0 when empty or invalid)."""
        return self.duration_ms

    @property
    def rtf(self) -> float | None:
        """Real-time factor: `total_ms / audio_duration_ms` (`None` if duration <= 0 or missing).

        - `rtf < 1.0`: generated faster than playback duration
        - `rtf == 1.0`: generated at real-time speed
        - `rtf > 1.0`: generated slower than playback duration
        """
        dur = self.duration_ms
        if dur <= 0.0 or self.total_ms is None or self.total_ms < 0.0:
            return None
        return round(self.total_ms / dur, 4)

    def record_emitted_frame(self, nbytes: int, *, gap_ms: float | None = None) -> None:
        """Accumulate O(1) playable-frame counters and optional inter-frame arrival gap."""
        self.pcm_bytes += max(0, int(nbytes))
        self.chunks_emitted += 1
        if gap_ms is not None:
            safe_gap = max(0.0, float(gap_ms))
            self._gap_count += 1
            self._gap_sum_ms += safe_gap
            self.avg_gap_ms = round(self._gap_sum_ms / self._gap_count, 2)
            prev_max = self.max_gap_ms if self.max_gap_ms is not None else 0.0
            self.max_gap_ms = round(max(prev_max, safe_gap), 2)


class IncrementalWavParser:
    """Streaming RIFF/WAVE -> headerless frame-aligned PCM16LE parser."""

    def __init__(
        self,
        *,
        expected_sample_rate_hz: int | None = VOICE_OUT_RATE,
        expected_channels: int | None = VOICE_OUT_CHANNELS,
        expected_bit_depth: int = VOICE_OUT_BITS,
        max_header_bytes: int = 65536,
        max_pcm_bytes: int = DEFAULT_MAX_PCM_BYTES,
    ) -> None:
        self._expected_sample_rate_hz = expected_sample_rate_hz
        self._expected_channels = expected_channels
        self._expected_bit_depth = expected_bit_depth
        self._max_header_bytes = max_header_bytes
        self._max_pcm_bytes = max_pcm_bytes

        self._state = "need_riff"
        self._buf = bytearray()
        self._pending_chunk_id: bytes | None = None
        self._pending_chunk_size = 0
        self._skip_remaining = 0
        self._header_bytes_seen = 0

        self._fmt_parsed = False
        self._audio_format = 0
        self._channels = 0
        self._sample_rate_hz = 0
        self._bit_depth = 0

        self.header: WavHeader | None = None
        self._data_bytes_remaining: int | None = None
        self._pending_pcm = bytearray()
        self.pcm_bytes_emitted = 0

    def _check_header_cap(self, extra: int) -> None:
        self._header_bytes_seen += extra
        if self._header_bytes_seen > self._max_header_bytes:
            raise SarvamTTSError(
                f"WAV header exceeded maximum allowed size ({self._max_header_bytes} bytes).",
                code="tts_invalid_audio",
            )

    def feed(self, chunk: bytes) -> bytes:
        """Feed arbitrary network bytes and return 0+ frame-aligned raw PCM16LE bytes."""
        if not chunk or self._state == "done":
            return b""

        emitted = bytearray()
        view = memoryview(chunk)
        pos = 0

        while pos < len(view):
            if self._state == "done":
                break

            if self._state == "need_riff":
                take = min(12 - len(self._buf), len(view) - pos)
                self._check_header_cap(take)
                self._buf.extend(view[pos : pos + take])
                pos += take
                if len(self._buf) < 12:
                    break
                if bytes(self._buf[:4]) != b"RIFF" or bytes(self._buf[8:12]) != b"WAVE":
                    raise SarvamTTSError(
                        "Invalid audio stream: expected RIFF/WAVE header.",
                        code="tts_invalid_audio",
                    )
                self._buf.clear()
                self._state = "reading_chunks"
                continue

            if self._state == "reading_chunks":
                if self._skip_remaining > 0:
                    take = min(self._skip_remaining, len(view) - pos)
                    self._check_header_cap(take)
                    pos += take
                    self._skip_remaining -= take
                    continue

                if self._pending_chunk_id is None:
                    take = min(8 - len(self._buf), len(view) - pos)
                    self._check_header_cap(take)
                    self._buf.extend(view[pos : pos + take])
                    pos += take
                    if len(self._buf) < 8:
                        break
                    cid = bytes(self._buf[:4])
                    csize = struct.unpack_from("<I", self._buf, 4)[0]
                    self._buf.clear()

                    if cid == b"data":
                        if not self._fmt_parsed:
                            raise SarvamTTSError(
                                "Invalid WAV stream: 'data' chunk arrived before 'fmt ' chunk.",
                                code="tts_invalid_audio",
                            )
                        data_limit = None if csize == _SENTINEL_SIZE else csize
                        self.header = WavHeader(
                            audio_format=self._audio_format,
                            channels=self._channels,
                            sample_rate_hz=self._sample_rate_hz,
                            bit_depth=self._bit_depth,
                            data_size_bytes=data_limit,
                        )
                        self._data_bytes_remaining = data_limit
                        self._state = "in_data"
                        continue

                    if csize == _SENTINEL_SIZE:
                        raise SarvamTTSError(
                            "Invalid WAV stream: sentinel size on non-data chunk.",
                            code="tts_invalid_audio",
                        )

                    self._pending_chunk_id = cid
                    self._pending_chunk_size = csize
                    continue

                padded_size = self._pending_chunk_size + (self._pending_chunk_size & 1)
                if self._pending_chunk_id == b"fmt ":
                    if self._pending_chunk_size < 16 or self._pending_chunk_size > 1024:
                        raise SarvamTTSError(
                            f"Malformed WAV 'fmt ' chunk size ({self._pending_chunk_size}).",
                            code="tts_invalid_audio",
                        )
                    take = min(self._pending_chunk_size - len(self._buf), len(view) - pos)
                    self._check_header_cap(take)
                    self._buf.extend(view[pos : pos + take])
                    pos += take
                    if len(self._buf) < self._pending_chunk_size:
                        break
                    audio_fmt, channels, sample_rate, _byte_rate, _block_align, bit_depth = struct.unpack_from(
                        "<HHIIHH", self._buf, 0
                    )
                    if audio_fmt != 1:
                        raise SarvamTTSError(
                            f"Unsupported WAV encoding tag {audio_fmt}; expected linear PCM (1).",
                            code="tts_invalid_audio",
                        )
                    if self._expected_channels is not None and channels != self._expected_channels:
                        raise SarvamTTSError(
                            f"Unexpected WAV channel count {channels} (expected {self._expected_channels}).",
                            code="tts_invalid_audio",
                        )
                    if bit_depth != self._expected_bit_depth:
                        raise SarvamTTSError(
                            f"Unsupported WAV bit depth {bit_depth} (expected {self._expected_bit_depth}-bit PCM).",
                            code="tts_invalid_audio",
                        )
                    if self._expected_sample_rate_hz is not None and sample_rate != self._expected_sample_rate_hz:
                        raise SarvamTTSError(
                            f"Unexpected WAV sample rate {sample_rate} Hz (expected {self._expected_sample_rate_hz} Hz).",
                            code="tts_invalid_audio",
                        )
                    self._audio_format = audio_fmt
                    self._channels = channels
                    self._sample_rate_hz = sample_rate
                    self._bit_depth = bit_depth
                    self._fmt_parsed = True
                    self._buf.clear()
                    self._skip_remaining = padded_size - self._pending_chunk_size
                    self._pending_chunk_id = None
                    self._pending_chunk_size = 0
                else:
                    self._pending_chunk_id = None
                    self._pending_chunk_size = 0
                    self._skip_remaining = padded_size
                continue

            if self._state == "in_data":
                assert self.header is not None
                avail = len(view) - pos
                take = avail if self._data_bytes_remaining is None else min(avail, self._data_bytes_remaining)
                if self._data_bytes_remaining is not None:
                    self._data_bytes_remaining -= take
                if take > 0:
                    self._pending_pcm.extend(view[pos : pos + take])
                    pos += take
                    frame_bytes = self.header.frame_bytes
                    usable = (len(self._pending_pcm) // frame_bytes) * frame_bytes
                    if usable > 0:
                        if self.pcm_bytes_emitted + usable > self._max_pcm_bytes:
                            raise SarvamTTSError(
                                f"Audio stream exceeded max buffer limit ({self._max_pcm_bytes} bytes).",
                                code="tts_buffer_limit",
                            )
                        emitted.extend(self._pending_pcm[:usable])
                        del self._pending_pcm[:usable]
                        self.pcm_bytes_emitted += usable
                if self._data_bytes_remaining == 0:
                    self._state = "done"
                    break

        return bytes(emitted)

    def finish(self) -> None:
        """Reject truncated headers, incomplete finite data, or empty audio streams."""
        if self.header is None:
            raise SarvamTTSError(
                "Truncated WAV stream: ended before valid 'fmt ' and 'data' headers.",
                code="tts_invalid_audio",
            )
        if self._data_bytes_remaining is not None and self._data_bytes_remaining > 0:
            raise SarvamTTSError(
                f"Truncated WAV stream: missing {self._data_bytes_remaining} declared audio byte(s).",
                code="tts_invalid_audio",
            )
        if self.pcm_bytes_emitted <= 0:
            raise SarvamTTSError("WAV stream contained zero audio sample bytes.", code="tts_invalid_audio")
        if self._pending_pcm:
            raise SarvamTTSError("Truncated WAV stream: incomplete final PCM sample frame.", code="tts_invalid_audio")


class TTS(Protocol):
    """Minimal streaming TTS interface yielding 24 kHz mono PCM16LE chunks."""

    name: str

    def stream_pcm(
        self,
        text: str,
        *,
        language_code: str | None = None,
        speaker: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[bytes]: ...


class SarvamTTS:
    """Sarvam AI `bulbul:v4-flash` streaming TTS adapter emitting 24 kHz mono PCM16LE."""

    vendor = "sarvam"

    def __init__(
        self,
        model: str = DEFAULT_SARVAM_TTS_MODEL,
        api_key: str | None = None,
        base_url: str = DEFAULT_SARVAM_BASE_URL,
        *,
        speaker: str = DEFAULT_SARVAM_SPEAKER,
        language_code: str = DEFAULT_SARVAM_TTS_LANGUAGE,
        sample_rate_hz: int = VOICE_OUT_RATE,
        timeout_s: float = 30.0,
        connect_timeout_s: float = 10.0,
        max_pcm_bytes: int = DEFAULT_MAX_PCM_BYTES,
        frame_chunk_bytes: int = DEFAULT_FRAME_CHUNK_BYTES,
    ) -> None:
        self.model = (model or DEFAULT_SARVAM_TTS_MODEL).strip()
        self.name = f"sarvam:{self.model}"
        self._key = (api_key or "").strip() or None
        self.base_url = (base_url or DEFAULT_SARVAM_BASE_URL).rstrip("/")
        self.speaker = (speaker or DEFAULT_SARVAM_SPEAKER).strip()
        self.language_code = (language_code or DEFAULT_SARVAM_TTS_LANGUAGE).strip()
        if sample_rate_hz != VOICE_OUT_RATE:
            raise ValueError(f"Freefall voice_out requires {VOICE_OUT_RATE} Hz mono PCM16, got {sample_rate_hz} Hz")
        self.sample_rate_hz = sample_rate_hz
        self.timeout_s = timeout_s
        self.connect_timeout_s = connect_timeout_s
        self.max_pcm_bytes = max_pcm_bytes
        self.frame_chunk_bytes = max(2, frame_chunk_bytes - (frame_chunk_bytes % 2))
        self.last_request: dict[str, object] = {}
        self.last_timing = TTSTiming()

    @property
    def key_missing(self) -> bool:
        return not self._key

    def _safe_error(self, text: str) -> str:
        extra = (self._key,) if self._key else ()
        return redact_provider_text(text, extra=extra)[:300]

    def _http_error(self, status_code: int, body_text: str) -> SarvamTTSError:
        safe = self._safe_error(body_text)
        if status_code in (401, 403):
            return SarvamTTSError(
                f"TTS HTTP {status_code}: Sarvam authentication failed (check SARVAM_API_KEY).",
                code="tts_auth_error",
                status=status_code,
            )
        if status_code == 429:
            return SarvamTTSError(
                "TTS HTTP 429: Sarvam rate limit reached.",
                code="tts_rate_limit",
                status=status_code,
            )
        if status_code == 400:
            return SarvamTTSError(
                f"TTS HTTP 400: Sarvam rejected request: {safe}",
                code="tts_bad_request",
                status=status_code,
            )
        return SarvamTTSError(
            f"TTS HTTP {status_code}: Sarvam API error: {safe}",
            code="tts_http_error",
            status=status_code,
        )

    async def stream_pcm(
        self,
        text: str,
        *,
        language_code: str | None = None,
        speaker: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[bytes]:
        if not text or not text.strip():
            self.last_timing = TTSTiming(sample_rate_hz=self.sample_rate_hz)
            return
        if cancel_event is not None and cancel_event.is_set():
            self.last_timing = TTSTiming(
                sample_rate_hz=self.sample_rate_hz,
                cancelled=True,
                error_code="cancelled",
            )
            raise asyncio.CancelledError("TTS cancelled before request")
        if self.key_missing:
            self.last_timing = TTSTiming(
                sample_rate_hz=self.sample_rate_hz,
                error_code="tts_missing_key",
            )
            raise MissingTTSKey(self.name)
        assert self._key is not None

        payload: dict[str, object] = {
            "text": text,
            "language_code": (language_code or self.language_code).strip(),
            "model": self.model,
            "speaker": (speaker or self.speaker).strip(),
            "output_audio_codec": "wav",
            "speech_sample_rate": self.sample_rate_hz,
        }
        self.last_request = dict(payload)
        self.last_timing = TTSTiming(sample_rate_hz=self.sample_rate_hz)

        parser = IncrementalWavParser(
            expected_sample_rate_hz=VOICE_OUT_RATE,
            expected_channels=VOICE_OUT_CHANNELS,
            expected_bit_depth=VOICE_OUT_BITS,
            max_pcm_bytes=self.max_pcm_bytes,
        )
        timeout = httpx.Timeout(timeout=self.timeout_s, connect=self.connect_timeout_s)
        headers = {
            "api-subscription-key": self._key,
            "content-type": "application/json",
        }
        url = f"{self.base_url}/text-to-speech/stream"
        start = time.perf_counter()
        last_emit: float | None = None
        pending = bytearray()

        try:
            async with _http.client(self.base_url).stream(
                "POST",
                url,
                headers=headers,
                json=payload,
                timeout=timeout,
            ) as resp:
                self.last_timing.http_status = int(resp.status_code)
                if resp.status_code != 200:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    raise self._http_error(resp.status_code, body)
                async for raw_chunk in resp.aiter_bytes():
                    if cancel_event is not None and cancel_event.is_set():
                        self.last_timing.cancelled = True
                        self.last_timing.error_code = "cancelled"
                        raise asyncio.CancelledError("TTS cancelled during streaming")
                    if not raw_chunk:
                        continue
                    pcm = parser.feed(raw_chunk)
                    if not pcm:
                        continue
                    pending.extend(pcm)
                    while len(pending) >= self.frame_chunk_bytes:
                        if cancel_event is not None and cancel_event.is_set():
                            self.last_timing.cancelled = True
                            self.last_timing.error_code = "cancelled"
                            raise asyncio.CancelledError("TTS cancelled during emit")
                        piece = bytes(pending[: self.frame_chunk_bytes])
                        del pending[: self.frame_chunk_bytes]
                        emit_now = time.perf_counter()
                        gap_ms: float | None = None
                        if last_emit is None:
                            self.last_timing.ttfa_ms = round((emit_now - start) * 1000.0, 2)
                        else:
                            gap_ms = max(0.0, (emit_now - last_emit) * 1000.0)
                        last_emit = emit_now
                        self.last_timing.record_emitted_frame(len(piece), gap_ms=gap_ms)
                        yield piece
            self.last_timing.http_complete_ms = round((time.perf_counter() - start) * 1000.0, 2)
            parser.finish()
            if pending:
                if cancel_event is not None and cancel_event.is_set():
                    self.last_timing.cancelled = True
                    self.last_timing.error_code = "cancelled"
                    raise asyncio.CancelledError("TTS cancelled during final flush")
                if len(pending) % 2 != 0:
                    raise SarvamTTSError(
                        "Truncated WAV stream: odd final PCM byte count.",
                        code="tts_invalid_audio",
                    )
                piece = bytes(pending)
                pending.clear()
                emit_now = time.perf_counter()
                gap_ms = None
                if last_emit is None:
                    self.last_timing.ttfa_ms = round((emit_now - start) * 1000.0, 2)
                else:
                    gap_ms = max(0.0, (emit_now - last_emit) * 1000.0)
                last_emit = emit_now
                self.last_timing.record_emitted_frame(len(piece), gap_ms=gap_ms)
                yield piece
            self.last_timing.ok = True
        except asyncio.CancelledError:
            self.last_timing.cancelled = True
            self.last_timing.ok = False
            if not self.last_timing.error_code:
                self.last_timing.error_code = "cancelled"
            raise
        except SarvamTTSError as exc:
            self.last_timing.ok = False
            self.last_timing.error_code = exc.code
            raise
        except httpx.TimeoutException:
            self.last_timing.ok = False
            self.last_timing.error_code = "tts_timeout"
            raise SarvamTTSError(
                f"Sarvam TTS request timed out after {self.timeout_s:.1f}s.",
                code="tts_timeout",
            ) from None
        except httpx.HTTPError as exc:
            self.last_timing.ok = False
            self.last_timing.error_code = "tts_network_error"
            raise SarvamTTSError(
                f"Sarvam TTS network error: {self._safe_error(str(exc))}",
                code="tts_network_error",
            ) from None
        finally:
            pending.clear()
            self.last_timing.total_ms = round((time.perf_counter() - start) * 1000.0, 2)


class OffTTS:
    """No-op TTS when voice output is disabled (`tts = "off"`)."""

    name = "off"

    async def stream_pcm(
        self,
        text: str,
        *,
        language_code: str | None = None,
        speaker: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[bytes]:
        if False:  # pragma: no cover - async generator shape
            yield b""


class FakeTTS:
    """Deterministic offline PCM16LE 24 kHz mono generator for tests."""

    def __init__(self, samples: int = 480) -> None:
        self.name = "fake"
        self.samples = max(1, samples)
        self.calls: list[tuple[str, str | None, str | None]] = []

    async def stream_pcm(
        self,
        text: str,
        *,
        language_code: str | None = None,
        speaker: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[bytes]:
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError("fake TTS cancelled")
        if not text.strip():
            return
        self.calls.append((text, language_code, speaker))
        yield b"\x01\x00\xff\xff" * (self.samples // 2 or 1)


def speaker_for_language(language_code: str | None, config: Config) -> str:
    """Select Telugu or English speaker override with fallback to `tts_speaker`.

    Never invents unverified remote speaker identifiers when overrides are blank.
    """
    default_speaker = (getattr(config, "tts_speaker", "") or DEFAULT_SARVAM_SPEAKER).strip()
    code = (language_code or "").strip().lower()
    if code.startswith("en"):
        en_override = (getattr(config, "tts_speaker_en", "") or "").strip()
        return en_override or default_speaker
    if code.startswith("te"):
        te_override = (getattr(config, "tts_speaker_te", "") or "").strip()
        return te_override or default_speaker
    return default_speaker


def make_tts(spec: str, config: Config) -> TTS:
    vendor, model = split_spec(spec or "off")
    if vendor in ("", "off"):
        return OffTTS()
    if vendor == "fake":
        return FakeTTS(int(model) if model.isdigit() else 480)
    if vendor == "sarvam":
        return SarvamTTS(
            model or DEFAULT_SARVAM_TTS_MODEL,
            config.api_key("sarvam"),
            config.base_url("sarvam"),
            speaker=getattr(config, "tts_speaker", DEFAULT_SARVAM_SPEAKER),
            language_code=getattr(config, "tts_language", DEFAULT_SARVAM_TTS_LANGUAGE),
            max_pcm_bytes=getattr(config, "tts_max_bytes", DEFAULT_MAX_PCM_BYTES),
        )
    raise ValueError(f"unknown TTS {spec!r}")
