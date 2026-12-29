"""Offline tests for Sarvam `bulbul:v4-flash` TTS and streaming RIFF/WAVE decoding."""

from __future__ import annotations

import asyncio
import json
import struct

import httpx
import pytest

from freefall.audio.sarvam_tts import (
    DEFAULT_SARVAM_SPEAKER,
    DEFAULT_SARVAM_TTS_MODEL,
    VOICE_OUT_RATE,
    FakeTTS,
    IncrementalWavParser,
    MissingTTSKey,
    OffTTS,
    SarvamTTS,
    SarvamTTSError,
    make_tts,
)
from freefall.config import Config
from freefall.providers import _http

DUMMY_KEY = "sk_sarvam_tts_dummy_" + "0123456789abcdef"


def _make_wav(
    pcm: bytes,
    *,
    sample_rate: int = VOICE_OUT_RATE,
    channels: int = 1,
    bit_depth: int = 16,
    audio_format: int = 1,
    sentinel: bool = False,
    extra_chunks: list[tuple[bytes, bytes]] = (),
    trailing: bytes = b"",
) -> bytes:
    block_align = channels * (bit_depth // 8)
    byte_rate = sample_rate * block_align
    fmt = struct.pack("<HHIIHH", audio_format, channels, sample_rate, byte_rate, block_align, bit_depth)
    chunks = bytearray()
    chunks += b"fmt " + struct.pack("<I", len(fmt)) + fmt
    for cid, payload in extra_chunks:
        chunks += cid + struct.pack("<I", len(payload)) + payload
        if len(payload) & 1:
            chunks += b"\x00"
    data_size = 0xFFFFFFFF if sentinel else len(pcm)
    chunks += b"data" + struct.pack("<I", data_size) + pcm
    riff_size = 0xFFFFFFFF if sentinel else (4 + len(chunks))
    return b"RIFF" + struct.pack("<I", riff_size) + b"WAVE" + bytes(chunks) + trailing


@pytest.fixture
def mock_http(monkeypatch):
    seen: list[httpx.Request] = []

    def install(handler):
        def wrapped(request: httpx.Request):
            seen.append(request)
            return handler(request)

        c = httpx.AsyncClient(transport=httpx.MockTransport(wrapped))
        monkeypatch.setattr(_http, "client", lambda base_url="": c)
        return seen

    return install


def test_wav_parser_handles_sentinel_split_chunks_metadata_and_trailing():
    pcm = struct.pack("<10h", *range(-5, 5))
    wav = _make_wav(
        pcm,
        sentinel=True,
        extra_chunks=[(b"LIST", b"abc")],  # odd-length metadata chunk with pad byte
    )
    parser = IncrementalWavParser()
    out = bytearray()
    # Feed 3 bytes at a time to stress every header/data boundary split.
    for i in range(0, len(wav), 3):
        out.extend(parser.feed(wav[i : i + 3]))
    parser.finish()
    assert bytes(out) == pcm
    assert parser.header is not None
    assert parser.header.sample_rate_hz == VOICE_OUT_RATE
    assert parser.header.channels == 1
    assert parser.header.bit_depth == 16
    assert parser.header.data_size_bytes is None
    assert b"RIFF" not in bytes(out)

    # Finite WAV ignores trailing container bytes cleanly
    wav_finite = _make_wav(pcm, trailing=b"TRAIL")
    p2 = IncrementalWavParser()
    decoded = p2.feed(wav_finite)
    p2.finish()
    assert decoded == pcm


def test_wav_parser_rejects_bad_headers_encodings_and_truncation():
    pcm = b"\x01\x00\x02\x00" * 4
    # Not RIFF/WAVE
    with pytest.raises(SarvamTTSError, match="RIFF/WAVE"):
        IncrementalWavParser().feed(b"ID3\x04\x00\x00\x00\x00\x00\x00\x00\x00")
    # MP3 / IEEE float tag rejected even at 24 kHz
    with pytest.raises(SarvamTTSError, match="encoding tag 3"):
        IncrementalWavParser().feed(_make_wav(pcm, audio_format=3))
    # Stereo rejected
    with pytest.raises(SarvamTTSError, match="channel count 2"):
        IncrementalWavParser().feed(_make_wav(pcm, channels=2))
    # Wrong bit depth rejected
    with pytest.raises(SarvamTTSError, match="bit depth 8"):
        IncrementalWavParser().feed(_make_wav(pcm, bit_depth=8))
    # Wrong sample rate rejected
    with pytest.raises(SarvamTTSError, match="16000 Hz"):
        IncrementalWavParser().feed(_make_wav(pcm, sample_rate=16000))
    # data before fmt
    bad_order = b"RIFF" + struct.pack("<I", 12) + b"WAVE" + b"data" + struct.pack("<I", 0)
    with pytest.raises(SarvamTTSError, match="before 'fmt '"):
        IncrementalWavParser().feed(bad_order)
    # Sentinel on non-data chunk
    bad_sentinel = b"RIFF" + struct.pack("<I", 12) + b"WAVE" + b"fmt " + struct.pack("<I", 0xFFFFFFFF)
    with pytest.raises(SarvamTTSError, match="sentinel"):
        IncrementalWavParser().feed(bad_sentinel)
    # Truncated header
    p_hdr = IncrementalWavParser()
    p_hdr.feed(b"RIFF\x24\x00")
    with pytest.raises(SarvamTTSError, match="Truncated"):
        p_hdr.finish()
    # Truncated finite data
    wav_trunc = _make_wav(pcm)[:-2]
    p_trunc = IncrementalWavParser()
    p_trunc.feed(wav_trunc)
    with pytest.raises(SarvamTTSError, match="missing 2"):
        p_trunc.finish()
    # Empty data chunk
    p_empty = IncrementalWavParser()
    p_empty.feed(_make_wav(b""))
    with pytest.raises(SarvamTTSError, match="zero audio"):
        p_empty.finish()
    # Incomplete final sample frame on sentinel stream
    p_odd = IncrementalWavParser()
    p_odd.feed(_make_wav(b"\x01\x00\x02", sentinel=True))
    with pytest.raises(SarvamTTSError, match="incomplete final PCM"):
        p_odd.finish()
    # Buffer cap enforced
    with pytest.raises(SarvamTTSError, match="buffer limit"):
        IncrementalWavParser(max_pcm_bytes=4).feed(_make_wav(pcm))


def test_sarvam_tts_streams_24k_pcm16_and_validates_payload(mock_http, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", DUMMY_KEY)
    pcm = struct.pack("<100h", *range(100))
    wav = _make_wav(pcm, sentinel=True)

    class ChunkedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for i in range(0, len(wav), 19):
                yield wav[i : i + 19]

    seen = mock_http(lambda r: httpx.Response(200, stream=ChunkedStream(), headers={"content-type": "audio/wav"}))
    cfg = Config(tts=f"sarvam:{DEFAULT_SARVAM_TTS_MODEL}", tts_speaker=DEFAULT_SARVAM_SPEAKER, tts_language="te-IN")
    tts = make_tts(cfg.tts, cfg)
    assert isinstance(tts, SarvamTTS)
    assert tts.name == f"sarvam:{DEFAULT_SARVAM_TTS_MODEL}"

    async def collect():
        return [c async for c in tts.stream_pcm("Hello, ఇది Sarvam TTS test.")]

    chunks = asyncio.run(collect())
    out = b"".join(chunks)
    assert out == pcm
    assert all(len(c) % 2 == 0 for c in chunks)
    assert tts.last_timing.pcm_bytes == len(pcm)
    assert tts.last_timing.ttfa_ms is not None
    assert tts.last_timing.http_complete_ms is not None
    assert tts.last_timing.duration_ms > 0

    req = seen[0]
    assert str(req.url) == "https://api.sarvam.ai/text-to-speech/stream"
    assert req.headers["api-subscription-key"] == DUMMY_KEY
    body = json.loads(req.content)
    assert body == {
        "text": "Hello, ఇది Sarvam TTS test.",
        "language_code": "te-IN",
        "model": DEFAULT_SARVAM_TTS_MODEL,
        "speaker": DEFAULT_SARVAM_SPEAKER,
        "output_audio_codec": "wav",
        "speech_sample_rate": VOICE_OUT_RATE,
    }


@pytest.mark.parametrize(
    ("status", "code"),
    [(401, "tts_auth_error"), (429, "tts_rate_limit"), (400, "tts_bad_request"), (500, "tts_http_error")],
)
def test_sarvam_tts_errors_cancellation_and_helpers(mock_http, monkeypatch, status, code):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    with pytest.raises(MissingTTSKey):
        asyncio.run(SarvamTTS(api_key=None).stream_pcm("hi").__anext__())

    with pytest.raises(ValueError, match="24000"):
        SarvamTTS(api_key=DUMMY_KEY, sample_rate_hz=16000)

    tts = SarvamTTS(api_key=DUMMY_KEY)
    # Empty text yields nothing
    assert asyncio.run(self_collect(tts.stream_pcm("   "))) == []

    # Pre-cancelled event
    ev = asyncio.Event()
    ev.set()
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(self_collect(tts.stream_pcm("hi", cancel_event=ev)))

    # HTTP errors redact secret
    mock_http(lambda r: httpx.Response(status, text=f"bad api-subscription-key: {DUMMY_KEY}"))
    with pytest.raises(SarvamTTSError) as exc:
        asyncio.run(self_collect(tts.stream_pcm("hi")))
    assert exc.value.code == code
    assert exc.value.status == status
    assert DUMMY_KEY not in str(exc.value)

    # Cancel mid-stream
    ev2 = asyncio.Event()
    wav = _make_wav(b"\x01\x00" * 50)

    class TwoChunk(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield wav[:60]
            ev2.set()
            yield wav[60:]

    mock_http(lambda r: httpx.Response(200, stream=TwoChunk()))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(self_collect(tts.stream_pcm("hi", cancel_event=ev2)))

    # Timeout & network errors
    def raise_to(r):
        raise httpx.ReadTimeout("timeout")

    mock_http(raise_to)
    with pytest.raises(SarvamTTSError) as to_exc:
        asyncio.run(self_collect(tts.stream_pcm("hi")))
    assert to_exc.value.code == "tts_timeout"

    def raise_net(r):
        raise httpx.ConnectError(f"api-subscription-key: {DUMMY_KEY}")

    mock_http(raise_net)
    with pytest.raises(SarvamTTSError) as net_exc:
        asyncio.run(self_collect(tts.stream_pcm("hi")))
    assert net_exc.value.code == "tts_network_error"
    assert DUMMY_KEY not in str(net_exc.value)

    # FakeTTS / OffTTS / unknown
    assert isinstance(make_tts("off", Config()), OffTTS)
    fake = make_tts("fake:200", Config())
    assert isinstance(fake, FakeTTS)
    assert len(b"".join(asyncio.run(self_collect(fake.stream_pcm("test"))))) == 400
    assert asyncio.run(self_collect(OffTTS().stream_pcm("test"))) == []
    with pytest.raises(ValueError, match="unknown TTS"):
        make_tts("unknown:x", Config())


async def self_collect(aiter):
    return [c async for c in aiter]
