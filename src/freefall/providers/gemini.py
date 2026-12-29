"""Google Gemini Developer API provider (`streamGenerateContent` SSE + `generateContent`) over httpx.

Reuses Freefall's existing native Gemini transport (`_http.sse_json` / `_http.client`),
provider registry (`"gemini"`, `"google"`), `x-goog-api-key` auth, `GEMINI_API_KEY` /
`GOOGLE_API_KEY` key lookup, and `default_thinking` / `THINKING_HEADROOM` handling.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from typing import Any, AsyncIterator, Sequence

import httpx

from ..redact import redact_provider_text
from . import _http
from ._http import sse_json
from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec, parse_retry_after

DEFAULT_MODEL = "gemini-4-hydrogen"
DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


def resolve_model(model: str = "") -> str:
    """Resolve an explicit model ID, else `GEMINI_MODEL`, else `DEFAULT_MODEL`."""
    explicit = (model or "").strip().removeprefix("models/")
    if explicit:
        return explicit
    env_model = (os.environ.get("GEMINI_MODEL") or "").strip().removeprefix("models/")
    return env_model or DEFAULT_MODEL


def default_thinking(model: str) -> dict | None:
    """Lowest-latency thinking setting for a control loop.

    Gemini 2.x Flash takes `thinkingBudget: 0`; Gemini 3.x Flash (except 3.8)
    uses `thinkingLevel: minimal`; Gemini 4 models and `gemini-3.8-flash`
    reject `minimal` and support `low` as their lowest level. Gemini 2/3 Pro
    models keep defaults.
    """
    m = re.search(r"gemini-(\d+)(?:\.(\d+))?", model)
    major = int(m.group(1)) if m else 2
    minor = int(m.group(2)) if m and m.group(2) is not None else 0
    if major >= 4:
        if any(tag in model for tag in ("live", "image", "tts", "embedding", "decision")):
            return None
        return {"thinkingLevel": "low"}
    if "flash" not in model:
        return None
    if major < 3:
        return {"thinkingBudget": 0}
    if major == 3 and minor >= 8:
        return {"thinkingLevel": "low"}
    return {"thinkingLevel": "minimal"}


# Gemini counts thinking tokens against maxOutputTokens: gemini-4-hydrogen at
# thinkingLevel low spent 53 to 183 of them on one planner turn, and with a
# budget below that it returned no text (finishReason MAX_TOKENS). A model
# that may think gets this much room on top of the turn's own max_tokens;
# unused room costs nothing.
THINKING_HEADROOM = 2048
# The lowest output cap among current models (gemini-4-argon and -carbon).
MAX_OUTPUT_CAP = 32768


def output_budget(max_tokens: int, thinking: dict | None) -> int:
    """maxOutputTokens for a turn of `max_tokens` visible tokens. No headroom
    when thinking is off (thinkingBudget 0) or minimal; otherwise the model
    may think, at the level asked or at its own default."""
    if thinking and (thinking.get("thinkingBudget") == 0 or thinking.get("thinkingLevel") == "minimal"):
        return max_tokens
    return max(max_tokens, min(max_tokens + THINKING_HEADROOM, MAX_OUTPUT_CAP))


def _check_images(images: Sequence[Frame]) -> None:
    for frame in images:
        if not frame.jpeg:
            raise ProviderError("gemini cannot send an empty image frame")


def _scrub_exc(exc: BaseException, secret: str | None) -> ProviderError:
    extra = (secret,) if secret else ()
    raw = str(exc)
    safe = redact_provider_text(raw, extra=extra)[:300]
    if isinstance(exc, httpx.TimeoutException):
        label = f"gemini request timed out: {safe}" if safe else "gemini request timed out"
    elif isinstance(exc, httpx.TransportError):
        label = f"gemini connection error ({type(exc).__name__}): {safe}"
    else:
        label = f"gemini error ({type(exc).__name__}): {safe}"
    err = ProviderError(label)
    # Never chain a raw exception whose string representation holds the secret.
    err.__cause__ = None if (secret and secret in raw) else exc
    return err


def _extract_usage(usage: Any, timing: StreamTiming) -> None:
    if not isinstance(usage, dict):
        return
    if isinstance(usage.get("promptTokenCount"), int):
        timing.input_tokens = usage["promptTokenCount"]
    if isinstance(usage.get("candidatesTokenCount"), int):
        timing.output_tokens = usage["candidatesTokenCount"]


def _iter_visible_parts(data: dict) -> tuple[list[str], bool]:
    """Extract non-thought text deltas and whether `MAX_TOKENS` fired; reject malformed shapes."""
    candidates = data.get("candidates")
    if candidates is None:
        return [], False
    if not isinstance(candidates, list):
        raise ProviderError("gemini returned malformed response: 'candidates' must be a list")
    texts: list[str] = []
    truncated = False
    for cand in candidates:
        if not isinstance(cand, dict):
            raise ProviderError("gemini returned malformed response: candidate must be an object")
        content = cand.get("content")
        if content is not None and not isinstance(content, dict):
            raise ProviderError("gemini returned malformed response: content must be an object")
        parts = content.get("parts") if isinstance(content, dict) else None
        if parts is not None and not isinstance(parts, list):
            raise ProviderError("gemini returned malformed response: parts must be a list")
        for part in parts or []:
            if not isinstance(part, dict):
                raise ProviderError("gemini returned malformed response: part must be an object")
            text = part.get("text")
            if text is not None and not isinstance(text, str):
                raise ProviderError("gemini returned malformed response: part text must be text")
            if text and not part.get("thought"):
                texts.append(text)
        if cand.get("finishReason") == "MAX_TOKENS":
            truncated = True
    return texts, truncated


def build_payload(messages: list[Message], images: Sequence[Frame], max_tokens: int, thinking: dict | None) -> dict:
    _check_images(images)
    system = "\n\n".join(m.content for m in messages if m.role == "system")
    contents: list[dict] = []
    for m in messages:
        if m.role == "system":
            continue
        role = "model" if m.role == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": m.content}]})
    if images:
        if not contents or contents[-1]["role"] != "user":
            contents.append({"role": "user", "parts": []})
        parts = [{"inline_data": {"mime_type": f.mime, "data": f.b64()}} for f in images]
        contents[-1]["parts"] = parts + contents[-1]["parts"]
    gen: dict = {"maxOutputTokens": output_budget(max_tokens, thinking), "temperature": 0.2}
    if thinking:
        gen["thinkingConfig"] = dict(thinking)
    payload: dict = {"contents": contents, "generationConfig": gen}
    if system:
        payload["systemInstruction"] = {"parts": [{"text": system}]}
    return payload


def _drop_thinking_for_retry(payload: dict, exc: ProviderError) -> bool:
    """Retry a bad request once, reusing the frames encoded for this turn."""
    # Only the prefix comes from the HTTP status. The error body or an SSE
    # error on a successful response can also mention "HTTP 400".
    if not str(exc).startswith("HTTP 400 from "):
        return False
    return payload["generationConfig"].pop("thinkingConfig", None) is not None


class GeminiProvider:
    vendor = "gemini"
    supports_images = True
    supports_audio_in = True  # via inline audio parts; the MVP streams text only
    # Gemini writes points and box_2d on a 0-1000 grid whatever the prompt asks:
    # points convert via commands.grid_to_frame, and boxes arrive as [y1,x1,y2,x2]
    # (confirmed in Stage 14.3.6) and convert via visual_coords.parse_gemini_box_2d.
    coordinate_space = "norm1000"
    box_order = "yxyx"

    def __init__(
        self,
        model: str = "",
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        thinking: dict | None | str = "auto",
    ):
        self.model = resolve_model(model)
        self.name = f"gemini:{self.model}"
        self._key = api_key
        self.base_url = base_url.rstrip("/") if base_url else ""
        # Flash models think by default; for a control loop latency matters more.
        self.thinking = default_thinking(self.model) if thinking == "auto" else thinking
        self.timing = StreamTiming()

    def headers(self) -> dict[str, str]:
        if not self._key:
            raise ProviderError("no Gemini API key (set GEMINI_API_KEY)")
        return {"x-goog-api-key": self._key, "content-type": "application/json"}

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        if not self.base_url:
            raise ProviderError("no base URL for gemini")
        req_headers = self.headers()
        url = f"{self.base_url}/models/{self.model}:streamGenerateContent?alt=sse"
        self.timing = StreamTiming()
        payload = build_payload(messages, images, max_tokens, self.thinking)
        retried = False
        while True:
            yielded = False
            try:
                async for ev in sse_json(
                    url,
                    headers=req_headers,
                    payload=payload,
                    timing=self.timing,
                    base_url=self.base_url,
                    model_spec=self.name,
                ):
                    if not isinstance(ev, dict):
                        raise ProviderError("gemini returned malformed stream event: expected JSON object")
                    if "error" in ev:
                        err = ev["error"] if isinstance(ev["error"], dict) else {}
                        status = err.get("status", "unknown")
                        extra = (self._key,) if self._key else ()
                        detail = redact_provider_text(str(err.get("message") or ""), extra=extra)[:200]
                        raise ProviderError(f"Gemini error: {status}" + (f": {detail}" if detail else ""))
                    texts, truncated = _iter_visible_parts(ev)
                    for text in texts:
                        self.timing.mark_token()
                        # Any output rules out retrying the first request.
                        # Only a nonblank reply confirms the fallback.
                        if not yielded:
                            yielded = not retried or not text.isspace()
                        yield text
                    if truncated:
                        self.timing.truncated = True
                    _extract_usage(ev.get("usageMetadata"), self.timing)
            except asyncio.CancelledError:
                raise
            except ProviderError as exc:
                if not yielded and _drop_thinking_for_retry(payload, exc):
                    retried = True
                    self.timing = StreamTiming()
                    continue
                raise
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                raise _scrub_exc(exc, self._key) from None
            if retried and yielded:
                self.thinking = None
            self.timing.mark_done()
            return

    async def complete(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        max_tokens: int = 800,
        timeout: httpx.Timeout | float | None = None,
    ) -> str:
        """Non-streaming `generateContent` call sharing payload, auth, filtering, and redaction."""
        if not self.base_url:
            raise ProviderError("no base URL for gemini")
        req_headers = self.headers()
        payload = build_payload(messages, images, max_tokens, self.thinking)
        url = f"{self.base_url}/models/{self.model}:generateContent"
        self.timing = StreamTiming()
        try:
            c = _http.client(self.base_url or _http._origin(url))
            resp = await c.post(
                url,
                headers=req_headers,
                json=payload,
                timeout=_http.DEFAULT_TIMEOUT if timeout is None else timeout,
            )
            self.timing.mark_headers()
        except asyncio.CancelledError:
            raise
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise _scrub_exc(exc, self._key) from None

        if resp.status_code >= 400:
            extra = (self._key,) if self._key else ()
            body_text = redact_provider_text(_http._safe_error_text(resp.content), extra=extra)
            raise ProviderError(
                f"HTTP {resp.status_code} from {httpx.URL(url).host}: {body_text}",
                status=resp.status_code,
                retry_after=parse_retry_after(resp.headers.get("retry-after")),
            )

        try:
            data = resp.json()
        except (ValueError, json.JSONDecodeError):
            raise ProviderError("gemini returned malformed non-JSON response") from None
        if not isinstance(data, dict):
            raise ProviderError("gemini returned malformed response: expected JSON object")
        if "error" in data:
            err = data["error"] if isinstance(data["error"], dict) else {}
            status = err.get("status", "unknown")
            extra = (self._key,) if self._key else ()
            detail = redact_provider_text(str(err.get("message") or ""), extra=extra)[:200]
            raise ProviderError(f"Gemini error: {status}" + (f": {detail}" if detail else ""))

        texts, truncated = _iter_visible_parts(data)
        if truncated:
            self.timing.truncated = True
        _extract_usage(data.get("usageMetadata"), self.timing)
        reply = "".join(texts)
        if reply:
            self.timing.mark_token()
        self.timing.mark_done()
        return reply


def create(model: str, config) -> GeminiProvider:
    return GeminiProvider(resolve_model(model), config.api_key("gemini"), config.base_url("gemini"))
