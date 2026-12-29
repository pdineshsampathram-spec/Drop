"""NVIDIA NIM Chat Completions provider (streamed + non-streamed) via httpx.

Uses Freefall's existing `OpenAICompatibleProvider` and `_http` helpers with zero
vendor SDK dependencies (`openai` / `httpx2` are NOT required).

Model-specific reasoning control:
- `chat_template_kwargs: {"enable_thinking": False}` is sent at the top level of
  the request body ONLY for models explicitly listed in `THINKING_DISABLE_MODELS`
  (currently `qwen/qwen4-35b-a3b`) when `disable_thinking` is True.
- Never combines `reasoning_effort`, `think`, and `chat_template_kwargs`.
"""

from __future__ import annotations

import asyncio
import copy
import json
from typing import Any, AsyncIterator, Sequence

import httpx

from . import _http
from ..redact import redact_provider_text
from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec, parse_retry_after
from .openai_compatible import OpenAICompatibleProvider, build_payload

DEFAULT_MODEL = "qwen/qwen4-35b-a3b"
DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"

# Explicit opt-in map so unverified models never receive unsupported kwargs.
THINKING_DISABLE_MODELS: dict[str, dict[str, Any]] = {
    DEFAULT_MODEL: {"chat_template_kwargs": {"enable_thinking": False}},
}

# Models verified against official NVIDIA API documentation to accept OpenAI-compatible
# `image_url` data URL blocks (`data:image/jpeg;base64,...`) alongside text.
# Official ref: https://build.nvidia.com/qwen/qwen4-35b-a3b/apireference
VERIFIED_IMAGE_MODELS: frozenset[str] = frozenset({DEFAULT_MODEL})


def _has_hidden_reasoning(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    for key in ("reasoning_content", "reasoning"):
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            return True
    return False


def _scrub_exc(vendor: str, exc: BaseException, secret: str | None) -> ProviderError:
    extra = (secret,) if secret else ()
    raw = str(exc)
    safe = redact_provider_text(raw, extra=extra)[:300]
    if isinstance(exc, httpx.TimeoutException):
        label = f"{vendor} request timed out: {safe}" if safe else f"{vendor} request timed out"
    elif isinstance(exc, httpx.TransportError):
        label = f"{vendor} connection error ({type(exc).__name__}): {safe}"
    else:
        label = f"{vendor} error ({type(exc).__name__}): {safe}"
    err = ProviderError(label)
    if secret and secret in raw:
        # Never attach a raw exception whose string representation holds the secret.
        err.__cause__ = None
    else:
        err.__cause__ = exc
    return err


def _extract_usage(usage: Any, timing: StreamTiming) -> None:
    if not isinstance(usage, dict):
        return
    if isinstance(usage.get("prompt_tokens"), int):
        timing.input_tokens = usage["prompt_tokens"]
    if isinstance(usage.get("completion_tokens"), int):
        timing.output_tokens = usage["completion_tokens"]


class NvidiaProvider(OpenAICompatibleProvider):
    """NVIDIA NIM provider adhering to Freefall's `Provider` contract."""

    vendor = "nvidia"
    supports_images = False
    supports_audio_in = False

    def __init__(
        self,
        model: str,
        api_key: str | None,
        base_url: str = DEFAULT_BASE_URL,
        *,
        disable_thinking: bool = True,
        thinking_disable_models: dict[str, dict[str, Any]] | None = None,
        supports_images: bool | None = None,
        temperature: float = 0.2,
    ) -> None:
        super().__init__(
            model or DEFAULT_MODEL,
            api_key,
            base_url.rstrip("/") if base_url else "",
            vendor="nvidia",
            think_off=False,
            reasoning_effort="",
        )
        self.disable_thinking = bool(disable_thinking)
        self.thinking_disable_models = (
            dict(THINKING_DISABLE_MODELS) if thinking_disable_models is None else dict(thinking_disable_models)
        )
        self.supports_images = (
            (self.model in VERIFIED_IMAGE_MODELS) if supports_images is None else bool(supports_images)
        )
        self.temperature = temperature
        self.hidden_reasoning_seen = False

    def headers(self) -> dict[str, str]:
        if not self._key:
            raise ProviderError("no NVIDIA API key (set NVIDIA_API_KEY)")
        return super().headers()

    def _model_extra_body(self) -> dict[str, Any]:
        if not self.disable_thinking:
            return {}
        opts = self.thinking_disable_models.get(self.model)
        if not isinstance(opts, dict) or not opts:
            return {}
        return copy.deepcopy(opts)

    def _check_images(self, images: Sequence[Frame]) -> None:
        if not images:
            return
        if not self.supports_images:
            raise ProviderError(f"{self.vendor} model {self.model!r} does not have verified image input support")
        for frame in images:
            if not frame.jpeg:
                raise ProviderError(f"{self.vendor} cannot send an empty image frame")

    def payload(
        self,
        messages: list[Message],
        images: Sequence[Frame] = (),
        max_tokens: int = 800,
        *,
        stream: bool = True,
    ) -> dict[str, Any]:
        self._check_images(images)
        p = build_payload(self.model, messages, images, max_tokens)
        p["temperature"] = self.temperature
        p["stream"] = stream
        if not stream:
            p.pop("stream_options", None)
        # Never mix `reasoning_effort`, `think`, and `chat_template_kwargs`.
        p.pop("reasoning_effort", None)
        p.pop("think", None)
        extra = self._model_extra_body()
        if extra:
            p.update(extra)
        return p

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        if not self.base_url:
            raise ProviderError("no base URL for nvidia")
        req_headers = self.headers()
        req_payload = self.payload(messages, images, max_tokens, stream=True)
        self.timing = StreamTiming()
        self.hidden_reasoning_seen = False
        try:
            async for ev in _http.sse_json(
                f"{self.base_url}/chat/completions",
                headers=req_headers,
                payload=req_payload,
                timing=self.timing,
                base_url=self.base_url,
                model_spec=self.name,
            ):
                if "error" in ev:
                    err = ev["error"]
                    msg = err.get("message", "") if isinstance(err, dict) else str(err)
                    extra = (self._key,) if self._key else ()
                    raise ProviderError(f"nvidia error: {redact_provider_text(msg, extra=extra)[:200]}")
                choices = ev.get("choices")
                if choices is not None and not isinstance(choices, list):
                    raise ProviderError("nvidia returned malformed stream event: 'choices' must be a list")
                for choice in choices or []:
                    if not isinstance(choice, dict):
                        raise ProviderError("nvidia returned malformed stream event: choice must be an object")
                    delta = choice.get("delta")
                    if delta is not None and not isinstance(delta, dict):
                        raise ProviderError("nvidia returned malformed stream event: delta must be an object")
                    if _has_hidden_reasoning(delta):
                        self.hidden_reasoning_seen = True
                    text = delta.get("content") if isinstance(delta, dict) else None
                    if text is not None and not isinstance(text, str):
                        raise ProviderError("nvidia returned malformed stream event: delta content must be text")
                    if text:
                        self.timing.mark_token()
                        yield text
                    if choice.get("finish_reason") == "length":
                        self.timing.truncated = True
                _extract_usage(ev.get("usage"), self.timing)
            self.timing.mark_done()
        except asyncio.CancelledError:
            raise
        except ProviderError:
            raise
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise _scrub_exc(self.vendor, exc, self._key) from None

    async def complete(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        max_tokens: int = 800,
        timeout: httpx.Timeout | float | None = None,
    ) -> str:
        """Non-streaming completion sharing the same endpoint, payload rules, and redaction."""
        if not self.base_url:
            raise ProviderError("no base URL for nvidia")
        req_headers = self.headers()
        req_payload = self.payload(messages, images, max_tokens, stream=False)
        self.timing = StreamTiming()
        self.hidden_reasoning_seen = False
        url = f"{self.base_url}/chat/completions"
        try:
            c = _http.client(self.base_url or _http._origin(url))
            resp = await c.post(
                url,
                headers=req_headers,
                json=req_payload,
                timeout=_http.DEFAULT_TIMEOUT if timeout is None else timeout,
            )
            self.timing.mark_headers()
        except asyncio.CancelledError:
            raise
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise _scrub_exc(self.vendor, exc, self._key) from None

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
            raise ProviderError("nvidia returned malformed non-JSON response") from None
        if not isinstance(data, dict):
            raise ProviderError("nvidia returned malformed response: expected JSON object")
        if "error" in data:
            err = data["error"]
            msg = err.get("message", "") if isinstance(err, dict) else str(err)
            extra = (self._key,) if self._key else ()
            raise ProviderError(f"nvidia error: {redact_provider_text(msg, extra=extra)[:200]}")

        choices = data.get("choices")
        if not isinstance(choices, list):
            raise ProviderError("nvidia returned malformed response: missing 'choices' list")
        _extract_usage(data.get("usage"), self.timing)
        if not choices:
            self.timing.mark_done()
            return ""
        choice = choices[0]
        if not isinstance(choice, dict):
            raise ProviderError("nvidia returned malformed response: choice must be an object")
        message = choice.get("message")
        if message is not None and not isinstance(message, dict):
            raise ProviderError("nvidia returned malformed response: message must be an object")
        if _has_hidden_reasoning(message):
            self.hidden_reasoning_seen = True
        content = message.get("content") if isinstance(message, dict) else None
        if content is not None and not isinstance(content, str):
            raise ProviderError("nvidia returned malformed response: message content must be text")
        if choice.get("finish_reason") == "length":
            self.timing.truncated = True
        text = content or ""
        if text:
            self.timing.mark_token()
        self.timing.mark_done()
        return text


def create(model: str, config) -> NvidiaProvider:
    return NvidiaProvider(
        model or DEFAULT_MODEL,
        config.api_key("nvidia"),
        config.base_url("nvidia"),
        disable_thinking=getattr(config, "nvidia_disable_thinking", True),
    )
