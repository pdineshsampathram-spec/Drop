"""Offline tests for Sarvam `saaras:v4` ASR adapter (HTTPX mocks + synthetic PCM)."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from freefall.audio import sarvam_stt, stt
from freefall.audio.sources import resample
from freefall.audio.stt import MissingSTTKey, make_stt
from freefall.audio.voice import stt_failure_reason
from freefall.config import Config
from freefall.providers import _http
from freefall.redact import MARK, redact
from freefall.safety.egress import stt_is_local
from freefall.server.session import Session

DUMMY_KEY = "sk_sarvam_dummy_" + "9876543210abcdef"  # synthetic test key
# 100 ms synthetic tone at 24 kHz mono PCM16LE (4800 bytes -> 3200 bytes at 16 kHz)
PCM_24K = b"\x00\x10\x00\xf0" * 1200
PCM_16K = b"\x00\x10\x00\xf0" * 800
SILENCE_24K = b"\x00\x00" * 2400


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


def test_make_stt_and_egress_classification(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", DUMMY_KEY)
    cfg = Config(stt="sarvam:saaras:v4", sarvam_asr_mode="codemix", sarvam_language_code="te-IN")
    adapter = make_stt(cfg.stt, cfg)
    assert isinstance(adapter, sarvam_stt.SarvamTranscription)
    assert adapter.name == "sarvam:saaras:v4"
    assert not adapter.key_missing
    assert stt_is_local(cfg.stt, cfg) is False
    assert stt.VENDOR_LABELS["sarvam"] == "Sarvam"


@pytest.mark.parametrize(
    ("transcript", "expected_langs", "expected_hint", "lang_code"),
    [
        ("Open Chrome and search for AI agents", ("en",), "latin", "en-IN"),
        ("క్రోమ్ ఓపెన్ చేసి Python ట్యుటోరియల్స్ చూపించు", ("te", "en"), "mixed", "te-IN"),
        ("నమస్కారం ఎలా ఉన్నారు", ("te",), "telugu", "te-IN"),
    ],
)
def test_transcribe_resamples_24k_to_16k_and_preserves_transcript(
    mock_http, monkeypatch, transcript, expected_langs, expected_hint, lang_code
):
    monkeypatch.setenv("SARVAM_API_KEY", DUMMY_KEY)
    seen = mock_http(
        lambda r: httpx.Response(
            200,
            json={
                "request_id": "req_123",
                "transcript": transcript,
                "language_code": lang_code,
                "language_probability": 0.94,
            },
        )
    )
    adapter = make_stt("sarvam:saaras:v4", Config(sarvam_asr_mode="codemix", sarvam_language_code="te-IN"))
    out = asyncio.run(adapter.transcribe(PCM_24K, 24000, keyterms=("DROP", "NVIDIA", "drop")))
    assert out == transcript

    req = seen[0]
    assert str(req.url) == "https://api.sarvam.ai/speech-to-text"
    assert req.headers["api-subscription-key"] == DUMMY_KEY
    body = req.content
    assert b'name="model"\r\n\r\nsaaras:v4' in body
    assert b'name="mode"\r\n\r\ncodemix' in body
    assert b'name="language_code"\r\n\r\nte-IN' in body
    assert b'name="input_audio_codec"\r\n\r\npcm_s16le' in body
    assert b"audio/pcm_s16le" in body
    expected_pcm = resample(PCM_24K, 24000, 16000)
    assert len(expected_pcm) == 3200
    assert expected_pcm in body  # genuine resampled bytes, NOT 24 kHz bytes relabeled

    res = adapter.last_result
    assert res is not None
    assert res.text == transcript
    assert res.raw_preserved is True
    assert res.detected_languages == expected_langs
    assert res.script_hint == expected_hint
    assert res.language_code == lang_code
    assert res.language_probability == pytest.approx(0.94)
    assert res.input_rate_hz == 24000
    assert res.sent_rate_hz == 16000
    assert res.request_id == "req_123"
    assert json.loads(adapter.last_request["keyterms"]) == ["DROP", "NVIDIA"]


def test_16k_passthrough_and_silence(mock_http, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", DUMMY_KEY)
    seen = mock_http(lambda r: httpx.Response(200, json={"transcript": ""}))
    adapter = sarvam_stt.SarvamTranscription(api_key=DUMMY_KEY, language_code="unknown")
    out = asyncio.run(adapter.transcribe(SILENCE_24K, 24000))
    assert out == ""
    assert adapter.last_result is not None
    assert adapter.last_result.language_probability is None  # never invented
    assert adapter.last_result.detected_languages == ()
    assert adapter.last_result.script_hint is None
    assert len(seen) == 1

    # Session.listen skips cloud upload completely for silence
    seen.clear()
    s = Session(Config(stt="sarvam:saaras:v4"))

    async def noop_emit(*a, **kw):
        return None

    s.emit = noop_emit
    asyncio.run(s.listen(SILENCE_24K))
    assert seen == []
    asyncio.run(s.close())


def test_validation_errors_and_missing_key(monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    no_key = make_stt("sarvam:saaras:v4", Config())
    assert no_key.key_missing is True
    with pytest.raises(MissingSTTKey) as mk:
        asyncio.run(no_key.transcribe(PCM_16K, 16000))
    assert mk.value.vendor_label == "Sarvam"

    adapter = sarvam_stt.SarvamTranscription(api_key=DUMMY_KEY, max_audio_bytes=1024)
    for pcm, rate, code in (
        (b"", 16000, "empty_audio"),
        (b"\x01\x02\x03", 16000, "invalid_audio"),
        (PCM_16K, 0, "invalid_audio"),
        (b"\x00\x00" * 600, 16000, "audio_too_large"),
    ):
        with pytest.raises(sarvam_stt.SarvamASRError) as exc:
            asyncio.run(adapter.transcribe(pcm, rate))
        assert exc.value.code == code

    with pytest.raises(sarvam_stt.SarvamASRError, match="mode"):
        asyncio.run(adapter.transcribe(PCM_16K[:64], 16000, mode="invalid"))
    with pytest.raises(sarvam_stt.SarvamASRError, match="blank"):
        asyncio.run(adapter.transcribe(PCM_16K[:64], 16000, language_code="  "))
    with pytest.raises(ValueError, match="unsupported"):
        sarvam_stt.SarvamTranscription(api_key=DUMMY_KEY, mode="bad")
    with pytest.raises(ValueError, match="blank"):
        sarvam_stt.SarvamTranscription(api_key=DUMMY_KEY, language_code=" ")

    # Keyterm limits
    with pytest.raises(sarvam_stt.SarvamASRError, match="saaras:v4"):
        sarvam_stt.validate_keyterms(["abc"], model="saaras:v3")
    with pytest.raises(sarvam_stt.SarvamASRError, match="64"):
        sarvam_stt.validate_keyterms(["x" * 65])
    with pytest.raises(sarvam_stt.SarvamASRError, match="50"):
        sarvam_stt.validate_keyterms([f"t{i}" for i in range(51)])


@pytest.mark.parametrize(
    ("status", "code"),
    [(401, "asr_auth_error"), (429, "asr_rate_limit"), (400, "asr_bad_request"), (502, "asr_http_error")],
)
def test_http_errors_malformed_timeout_and_cancel(mock_http, status, code):
    adapter = sarvam_stt.SarvamTranscription(api_key=DUMMY_KEY)
    mock_http(lambda r: httpx.Response(status, text=f"upstream failed api-subscription-key: {DUMMY_KEY}"))
    with pytest.raises(sarvam_stt.SarvamASRError) as exc:
        asyncio.run(adapter.transcribe(PCM_16K, 16000))
    assert exc.value.code == code
    assert exc.value.status == status
    assert DUMMY_KEY not in str(exc.value)
    assert stt_failure_reason(exc.value) == f"HTTP {status}"

    # Malformed JSON & missing transcript
    mock_http(lambda r: httpx.Response(200, content=b"not-json"))
    with pytest.raises(sarvam_stt.SarvamASRError) as m1:
        asyncio.run(adapter.transcribe(PCM_16K, 16000))
    assert m1.value.code == "asr_invalid_response"

    mock_http(lambda r: httpx.Response(200, json={"request_id": "r1"}))
    with pytest.raises(sarvam_stt.SarvamASRError) as m2:
        asyncio.run(adapter.transcribe(PCM_16K, 16000))
    assert m2.value.code == "asr_invalid_response"

    # Timeout
    def raise_to(req):
        raise httpx.ReadTimeout("slow")

    mock_http(raise_to)
    with pytest.raises(sarvam_stt.SarvamASRError) as t_exc:
        asyncio.run(adapter.transcribe(PCM_16K, 16000))
    assert t_exc.value.code == "asr_timeout"

    # Network error redacts key
    def raise_net(req):
        raise httpx.ConnectError(f"api-subscription-key: {DUMMY_KEY}")

    mock_http(raise_net)
    with pytest.raises(sarvam_stt.SarvamASRError) as n_exc:
        asyncio.run(adapter.transcribe(PCM_16K, 16000))
    assert n_exc.value.code == "asr_network_error"
    assert DUMMY_KEY not in str(n_exc.value)

    # Cancel propagates immediately
    def raise_cancel(req):
        raise asyncio.CancelledError("cancelled")

    mock_http(raise_cancel)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(adapter.transcribe(PCM_16K, 16000))

    # Redact helper scrubs api-subscription-key shape even without env var
    assert DUMMY_KEY not in redact(f"api-subscription-key: {DUMMY_KEY}")
    assert MARK in redact(f"api-subscription-key: {DUMMY_KEY}")
