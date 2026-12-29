"""Sarvam AI (`saaras:v4`) REST Speech-to-Text adapter using httpx.

Matches the verified Sarvam REST contract (`POST {base_url}/speech-to-text`):
- Auth header: `api-subscription-key: <SARVAM_API_KEY>`
- Transport: `multipart/form-data`
- Fields: `file` (16 kHz mono signed 16-bit LE PCM), `input_audio_codec="pcm_s16le"`,
  `model="saaras:v4"`, `mode="codemix"` (or transcribe/verbatim/translit/translate),
  `language_code` (`"te-IN"`, `"en-IN"`, or `"unknown"`), optional `keyterms`.

Audio sent by Freefall's client arrives at 24 kHz mono PCM16LE. This adapter
resamples genuinely via `freefall.audio.sources.resample(pcm, rate, 16000)`
whenever `rate != 16000`, never modifying sample-rate metadata alone.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass

import httpx

from ..config import DEFAULT_SARVAM_KEYTERMS
from ..providers import _http
from ..redact import redact_provider_text
from .sources import resample
from .stt import MissingSTTKey

DEFAULT_SARVAM_BASE_URL = "https://api.sarvam.ai"
DEFAULT_SARVAM_MODEL = "saaras:v4"
DEFAULT_SARVAM_MODE = "codemix"
DEFAULT_SARVAM_LANGUAGE_CODE = "te-IN"
SARVAM_PCM_RATE = 16000
SARVAM_MAX_KEYTERMS = 50
SARVAM_MAX_KEYTERM_CHARS = 64
VALID_SARVAM_MODES = frozenset({"codemix", "transcribe", "verbatim", "translit", "translate"})


class SarvamASRError(RuntimeError):
    """Sanitized Sarvam ASR error compatible with Freefall's `stt_failure_reason`."""

    def __init__(self, message: str, *, code: str = "asr_error", status: int | None = None) -> None:
        super().__init__(redact_provider_text(message))
        self.code = code
        self.status = status


@dataclass(frozen=True)
class SarvamTranscript:
    """Verbatim transcript plus language and request provenance metadata."""

    text: str
    model: str
    mode: str
    language_code: str | None = None
    language_probability: float | None = None
    detected_languages: tuple[str, ...] = ()
    script_hint: str | None = None
    request_id: str | None = None
    audio_duration_s: float = 0.0
    latency_ms: float = 0.0
    input_rate_hz: int = SARVAM_PCM_RATE
    sent_rate_hz: int = SARVAM_PCM_RATE
    raw_preserved: bool = True


def _detect_scripts(text: str) -> tuple[tuple[str, ...], str | None]:
    if not text.strip():
        return (), None
    has_te = any(0x0C00 <= ord(ch) <= 0x0C7F for ch in text)
    has_en = any(("a" <= ch <= "z") or ("A" <= ch <= "Z") for ch in text)
    langs: list[str] = []
    if has_te:
        langs.append("te")
    if has_en:
        langs.append("en")
    if has_te and has_en:
        return tuple(langs), "mixed"
    if has_te:
        return tuple(langs), "telugu"
    if has_en:
        return tuple(langs), "latin"
    return (), None


def validate_keyterms(
    keyterms: tuple[str, ...] | list[str],
    *,
    model: str = DEFAULT_SARVAM_MODEL,
) -> list[str]:
    """Validate optional Saaras v4 keyterms (<= 50 distinct items, <= 64 chars each)."""
    if not keyterms:
        return []
    if model.strip().lower() != DEFAULT_SARVAM_MODEL:
        raise SarvamASRError(
            f"Keyterm prompting is supported on '{DEFAULT_SARVAM_MODEL}' only (got '{model}').",
            code="invalid_keyterms",
        )
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in keyterms:
        term = str(raw).strip()
        if not term:
            continue
        if len(term) > SARVAM_MAX_KEYTERM_CHARS:
            raise SarvamASRError(
                f"Keyterm length {len(term)} exceeds Sarvam limit ({SARVAM_MAX_KEYTERM_CHARS} chars).",
                code="invalid_keyterms",
            )
        norm = term.lower()
        if norm in seen:
            continue
        seen.add(norm)
        cleaned.append(term)
    if len(cleaned) > SARVAM_MAX_KEYTERMS:
        raise SarvamASRError(
            f"Too many keyterms ({len(cleaned)} > {SARVAM_MAX_KEYTERMS} max).",
            code="invalid_keyterms",
        )
    return cleaned


class SarvamTranscription:
    """Sarvam AI `saaras:v4` adapter implementing Freefall's `STT` protocol."""

    vendor = "sarvam"

    def __init__(
        self,
        model: str = DEFAULT_SARVAM_MODEL,
        api_key: str | None = None,
        base_url: str = DEFAULT_SARVAM_BASE_URL,
        *,
        mode: str = DEFAULT_SARVAM_MODE,
        language_code: str = DEFAULT_SARVAM_LANGUAGE_CODE,
        keyterms: tuple[str, ...] = (),
        timeout_s: float = 30.0,
        connect_timeout_s: float = 10.0,
        max_audio_bytes: int = 2 * 1024 * 1024,
    ) -> None:
        self.model = (model or DEFAULT_SARVAM_MODEL).strip()
        self.name = f"sarvam:{self.model}"
        self._key = (api_key or "").strip() or None
        self.base_url = (base_url or DEFAULT_SARVAM_BASE_URL).rstrip("/")
        normalized_mode = (mode or DEFAULT_SARVAM_MODE).strip().lower()
        if normalized_mode not in VALID_SARVAM_MODES:
            raise ValueError(
                f"unsupported Sarvam ASR mode {mode!r}: expected one of {', '.join(sorted(VALID_SARVAM_MODES))}"
            )
        self.mode = normalized_mode
        lang = (language_code or DEFAULT_SARVAM_LANGUAGE_CODE).strip()
        if not lang:
            raise ValueError("Sarvam language_code cannot be blank")
        self.language_code = lang
        self.keyterms = tuple(keyterms)
        self.timeout_s = timeout_s
        self.connect_timeout_s = connect_timeout_s
        self.max_audio_bytes = max_audio_bytes
        self.last_ms = 0.0
        self.last_status_code: int | None = None
        self.last_request: dict[str, str] = {}
        self.last_result: SarvamTranscript | None = None

    @property
    def key_missing(self) -> bool:
        return not self._key

    def _safe_error(self, text: str) -> str:
        extra = (self._key,) if self._key else ()
        return redact_provider_text(text, extra=extra)[:300]

    def _http_error(self, status_code: int, body_text: str) -> SarvamASRError:
        safe = self._safe_error(body_text)
        if status_code in (401, 403):
            return SarvamASRError(
                f"STT HTTP {status_code}: Sarvam ASR authentication failed (check SARVAM_API_KEY).",
                code="asr_auth_error",
                status=status_code,
            )
        if status_code == 429:
            return SarvamASRError(
                "STT HTTP 429: Sarvam ASR rate limit reached.",
                code="asr_rate_limit",
                status=status_code,
            )
        if status_code in (400, 422):
            return SarvamASRError(
                f"STT HTTP {status_code}: Sarvam ASR rejected request: {safe}",
                code="asr_bad_request",
                status=status_code,
            )
        return SarvamASRError(
            f"STT HTTP {status_code}: Sarvam ASR error: {safe}",
            code="asr_http_error",
            status=status_code,
        )

    def _prepare_pcm(self, pcm: bytes, rate: int) -> bytes:
        if rate <= 0:
            raise SarvamASRError(f"Invalid audio sample rate {rate} Hz.", code="invalid_audio")
        if not pcm:
            raise SarvamASRError("Cannot transcribe empty PCM audio buffer.", code="empty_audio")
        if len(pcm) % 2 != 0:
            raise SarvamASRError(
                f"Unaligned PCM16 audio ({len(pcm)} bytes, expected even byte count).",
                code="invalid_audio",
            )
        pcm_16k = resample(pcm, rate, SARVAM_PCM_RATE) if rate != SARVAM_PCM_RATE else pcm
        if not pcm_16k or len(pcm_16k) % 2 != 0:
            raise SarvamASRError("Resampled PCM audio contains no complete sample frames.", code="invalid_audio")
        if len(pcm_16k) > self.max_audio_bytes:
            raise SarvamASRError(
                f"Audio buffer ({len(pcm_16k)} bytes) exceeds max limit ({self.max_audio_bytes} bytes).",
                code="audio_too_large",
            )
        return pcm_16k

    async def transcribe(
        self,
        pcm: bytes,
        rate: int,
        *,
        mode: str | None = None,
        language_code: str | None = None,
        keyterms: tuple[str, ...] | list[str] | None = None,
        timeout_s: float | None = None,
    ) -> str:
        if self.key_missing:
            raise MissingSTTKey(self.name)
        assert self._key is not None

        resolved_mode = (mode or self.mode).strip().lower()
        if resolved_mode not in VALID_SARVAM_MODES:
            raise SarvamASRError(f"Unsupported Sarvam transcription mode '{resolved_mode}'.", code="invalid_mode")
        resolved_lang = (language_code or self.language_code).strip()
        if not resolved_lang:
            raise SarvamASRError("Sarvam language_code cannot be blank.", code="invalid_language")
        validated_terms = validate_keyterms(
            self.keyterms if keyterms is None else keyterms,
            model=self.model,
        )
        if self._key and any(term == self._key for term in validated_terms):
            raise SarvamASRError(
                "Keyterms must not contain API credentials.",
                code="invalid_keyterms",
            )
        pcm_16k = self._prepare_pcm(pcm, rate)

        form_data: dict[str, str] = {
            "model": self.model,
            "mode": resolved_mode,
            "language_code": resolved_lang,
            "input_audio_codec": "pcm_s16le",
        }
        if validated_terms:
            form_data["keyterms"] = json.dumps(validated_terms, ensure_ascii=False)
        self.last_request = dict(form_data)
        self.last_result = None
        self.last_status_code = None

        timeout_val = self.timeout_s if timeout_s is None else timeout_s
        timeout = httpx.Timeout(timeout=timeout_val, connect=self.connect_timeout_s)
        duration_s = round((len(pcm_16k) / 2.0) / float(SARVAM_PCM_RATE), 3)
        t0 = time.perf_counter()

        try:
            resp = await _http.client(self.base_url).post(
                f"{self.base_url}/speech-to-text",
                headers={"api-subscription-key": self._key},
                data=form_data,
                files={"file": ("recording.pcm", pcm_16k, "audio/pcm_s16le")},
                timeout=timeout,
            )
        except asyncio.CancelledError:
            raise
        except httpx.TimeoutException:
            raise SarvamASRError(
                f"Sarvam ASR request timed out after {timeout_val:.1f}s.",
                code="asr_timeout",
            ) from None
        except httpx.HTTPError as exc:
            raise SarvamASRError(
                f"Sarvam ASR network error: {self._safe_error(str(exc))}",
                code="asr_network_error",
            ) from None

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.last_ms = elapsed_ms
        self.last_status_code = int(resp.status_code)
        if resp.status_code != 200:
            raise self._http_error(resp.status_code, resp.text)

        try:
            payload = resp.json()
        except ValueError:
            raise SarvamASRError(
                "Sarvam ASR returned malformed non-JSON response.",
                code="asr_invalid_response",
            ) from None

        if not isinstance(payload, dict) or not isinstance(payload.get("transcript"), str):
            raise SarvamASRError(
                "Sarvam ASR response missing required string 'transcript' field.",
                code="asr_invalid_response",
            )

        transcript = payload["transcript"]
        raw_lang = payload.get("language_code")
        lang_str = str(raw_lang) if isinstance(raw_lang, str) and raw_lang.strip() else None
        raw_prob = payload.get("language_probability")
        lang_prob = float(raw_prob) if isinstance(raw_prob, (int, float)) and not isinstance(raw_prob, bool) else None
        raw_req_id = payload.get("request_id")
        req_id = str(raw_req_id) if isinstance(raw_req_id, str) and raw_req_id.strip() else None
        detected_langs, script_hint = _detect_scripts(transcript)

        self.last_result = SarvamTranscript(
            text=transcript,
            model=self.model,
            mode=resolved_mode,
            language_code=lang_str,
            language_probability=lang_prob,
            detected_languages=detected_langs,
            script_hint=script_hint,
            request_id=req_id,
            audio_duration_s=duration_s,
            latency_ms=elapsed_ms,
            input_rate_hz=rate,
            sent_rate_hz=SARVAM_PCM_RATE,
            raw_preserved=True,
        )
        return transcript


__all__ = [
    "DEFAULT_SARVAM_BASE_URL",
    "DEFAULT_SARVAM_KEYTERMS",
    "DEFAULT_SARVAM_LANGUAGE_CODE",
    "DEFAULT_SARVAM_MODE",
    "DEFAULT_SARVAM_MODEL",
    "SARVAM_MAX_KEYTERMS",
    "SARVAM_MAX_KEYTERM_CHARS",
    "SARVAM_PCM_RATE",
    "SarvamASRError",
    "SarvamTranscript",
    "SarvamTranscription",
    "VALID_SARVAM_MODES",
    "validate_keyterms",
]
