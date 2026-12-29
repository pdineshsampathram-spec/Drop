"""Offline tests for NVIDIA NIM Qwen provider integration (HTTPX mocks only)."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from freefall.config import Config, ConfigError, load_config
from freefall.providers import _http, get_provider
from freefall.providers.base import Message, ProviderError, blip_delay
from freefall.providers.nvidia import DEFAULT_BASE_URL, DEFAULT_MODEL, NvidiaProvider
from freefall.redact import MARK, redact
from freefall.types import Frame

DUMMY_KEY = "nvapi-" + "Ab12Cd34Ef56Gh78Ij90"  # synthetic test key
MSGS = [Message("system", "You are DROP."), Message("user", "AI agents gurinchi cheppu.")]


def _sse(events: list[dict], *, done: bool = True) -> httpx.Response:
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events)
    if done:
        body += "data: [DONE]\n\n"
    return httpx.Response(200, content=body.encode("utf-8"), headers={"content-type": "text/event-stream"})


@pytest.fixture(autouse=True)
def block_real_http(monkeypatch):
    def refuse(base_url=""):
        raise AssertionError(f"unexpected unmocked HTTP client access for {base_url!r}")

    monkeypatch.setattr(_http, "client", refuse)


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


def _collect_stream(provider: NvidiaProvider, messages=MSGS, *, images=(), max_tokens=256) -> list[str]:
    async def go():
        return [chunk async for chunk in provider.stream(messages, images=images, max_tokens=max_tokens)]

    return asyncio.run(go())


def test_registry_and_config_defaults(monkeypatch, tmp_path):
    monkeypatch.setenv("NVIDIA_API_KEY", DUMMY_KEY)
    cfg = load_config(path=tmp_path / "missing.toml") if (tmp_path / "missing.toml").exists() else Config()
    assert cfg.base_url("nvidia") == DEFAULT_BASE_URL
    assert cfg.api_key_source("nvidia") == "NVIDIA_API_KEY"
    p = get_provider(f"nvidia:{DEFAULT_MODEL}", cfg)
    assert isinstance(p, NvidiaProvider)
    assert p.name == f"nvidia:{DEFAULT_MODEL}"
    assert p.supports_images is True
    unverified = get_provider("nvidia:meta/llama-3.3-70b-instruct", cfg)
    assert unverified.supports_images is False
    assert DUMMY_KEY not in repr(cfg.public_dict())


def test_streaming_request_shape_and_thinking_toggle(mock_http, monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", DUMMY_KEY)
    seen = mock_http(
        lambda r: _sse(
            [
                {"choices": [{"delta": {"reasoning_content": "secret internal chain"}, "finish_reason": None}]},
                {"choices": [{"delta": {"content": "AI agents "}, "finish_reason": None}]},
                {"choices": [{"delta": {"content": "tools వాడతాయి."}, "finish_reason": "stop"}]},
                {"choices": [], "usage": {"prompt_tokens": 18, "completion_tokens": 9}},
            ]
        )
    )
    p = get_provider(f"nvidia:{DEFAULT_MODEL}", Config())
    chunks = _collect_stream(p)
    assert "".join(chunks) == "AI agents tools వాడతాయి."
    assert "secret internal chain" not in "".join(chunks)
    assert p.hidden_reasoning_seen is True
    assert p.timing.first_token_at is not None
    assert p.timing.done_at is not None
    assert p.timing.input_tokens == 18
    assert p.timing.output_tokens == 9

    req = seen[0]
    assert str(req.url) == f"{DEFAULT_BASE_URL}/chat/completions"
    assert req.headers["authorization"] == f"Bearer {DUMMY_KEY}"
    body = json.loads(req.content)
    assert body["model"] == DEFAULT_MODEL
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in body
    assert "think" not in body


def test_unverified_model_and_disable_flag_do_not_inject_chat_template_kwargs(mock_http, monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", DUMMY_KEY)
    seen = mock_http(lambda r: _sse([{"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}]))
    other = get_provider("nvidia:meta/llama-3.3-70b-instruct", Config())
    assert "".join(_collect_stream(other)) == "ok"
    body1 = json.loads(seen[0].content)
    assert "chat_template_kwargs" not in body1
    assert "reasoning_effort" not in body1
    assert "think" not in body1

    qwen_on = get_provider(f"nvidia:{DEFAULT_MODEL}", Config(nvidia_disable_thinking=False))
    assert "".join(_collect_stream(qwen_on)) == "ok"
    body2 = json.loads(seen[1].content)
    assert "chat_template_kwargs" not in body2


def test_non_streaming_complete_and_truncation(mock_http, monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", DUMMY_KEY)
    seen = mock_http(
        lambda r: httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "Hello తెలుగు", "reasoning": "hidden"},
                        "finish_reason": "length",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 20},
            },
        )
    )
    p = get_provider(f"nvidia:{DEFAULT_MODEL}", Config())
    text = asyncio.run(p.complete(MSGS, max_tokens=20))
    assert text == "Hello తెలుగు"
    assert p.hidden_reasoning_seen is True
    assert p.timing.truncated is True
    assert p.timing.input_tokens == 10 and p.timing.output_tokens == 20
    body = json.loads(seen[0].content)
    assert body["stream"] is False
    assert "stream_options" not in body
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


def test_missing_key_empty_base_url_and_images_rejected(monkeypatch):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    p = NvidiaProvider(DEFAULT_MODEL, None, DEFAULT_BASE_URL)
    with pytest.raises(ProviderError, match="NVIDIA_API_KEY"):
        _collect_stream(p)
    p_no_url = NvidiaProvider(DEFAULT_MODEL, DUMMY_KEY, "")
    with pytest.raises(ProviderError, match="no base URL"):
        _collect_stream(p_no_url)
    with pytest.raises(ProviderError, match="no base URL"):
        asyncio.run(p_no_url.complete(MSGS))
    p_unverified = NvidiaProvider("meta/llama-3.3-70b-instruct", DUMMY_KEY, DEFAULT_BASE_URL)
    with pytest.raises(ProviderError, match="image input"):
        _collect_stream(p_unverified, images=(Frame(b"jpg", 4, 2, 0.0),))
    p_verified = NvidiaProvider(DEFAULT_MODEL, DUMMY_KEY, DEFAULT_BASE_URL)
    with pytest.raises(ProviderError, match="empty image"):
        _collect_stream(p_verified, images=(Frame(b"", 4, 2, 0.0),))


def test_empty_and_malformed_responses(mock_http, monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", DUMMY_KEY)
    p = get_provider(f"nvidia:{DEFAULT_MODEL}", Config())

    # Empty stream events -> ProviderError
    mock_http(lambda r: httpx.Response(200, content=b"", headers={"content-type": "text/event-stream"}))
    with pytest.raises(ProviderError, match="no stream events"):
        _collect_stream(p)

    # Empty choices in stream -> yields nothing
    mock_http(lambda r: _sse([{"choices": []}]))
    assert _collect_stream(p) == []

    # Malformed choices / choice / delta / content / error event
    for bad_ev in (
        {"choices": "not-a-list"},
        {"choices": ["bad"]},
        {"choices": [{"delta": "bad"}]},
        {"choices": [{"delta": {"content": 123}}]},
        {"error": {"message": f"boom {DUMMY_KEY}"}},
    ):
        mock_http(lambda r, ev=bad_ev: _sse([ev]))
        with pytest.raises(ProviderError) as exc:
            _collect_stream(p)
        assert DUMMY_KEY not in str(exc.value)

    # Non-streaming empty choices & empty content
    mock_http(lambda r: httpx.Response(200, json={"choices": []}))
    assert asyncio.run(p.complete(MSGS)) == ""
    mock_http(lambda r: httpx.Response(200, json={"choices": [{"message": {"content": None}}]}))
    assert asyncio.run(p.complete(MSGS)) == ""

    # Non-streaming malformed responses
    mock_http(lambda r: httpx.Response(200, content=b"{not-json"))
    with pytest.raises(ProviderError, match="malformed non-JSON"):
        asyncio.run(p.complete(MSGS))
    for bad_body in (
        [],
        {"error": {"message": f"bad {DUMMY_KEY}"}},
        {"choices": "bad"},
        {"choices": [1]},
        {"choices": [{"message": "bad"}]},
        {"choices": [{"message": {"content": 99}}]},
    ):
        mock_http(lambda r, b=bad_body: httpx.Response(200, json=b))
        with pytest.raises(ProviderError) as exc:
            asyncio.run(p.complete(MSGS))
        assert DUMMY_KEY not in str(exc.value)


@pytest.mark.parametrize("status", [401, 429, 500, 503])
def test_http_errors_and_secret_redaction(mock_http, monkeypatch, status):
    monkeypatch.setenv("NVIDIA_API_KEY", DUMMY_KEY)
    p = get_provider(f"nvidia:{DEFAULT_MODEL}", Config())
    mock_http(
        lambda r: httpx.Response(
            status,
            json={"error": {"message": f"rejected {DUMMY_KEY}"}},
            headers={"retry-after": "2"} if status == 429 else {},
        )
    )
    with pytest.raises(ProviderError) as s_exc:
        _collect_stream(p)
    assert s_exc.value.status == status
    assert DUMMY_KEY not in str(s_exc.value)
    assert MARK in str(s_exc.value)
    if status == 429:
        assert blip_delay(s_exc.value) == 2.0

    with pytest.raises(ProviderError) as c_exc:
        asyncio.run(p.complete(MSGS))
    assert c_exc.value.status == status
    assert DUMMY_KEY not in str(c_exc.value)


def test_timeout_incomplete_stream_and_cancellation(mock_http, monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", DUMMY_KEY)
    p = get_provider(f"nvidia:{DEFAULT_MODEL}", Config())

    # Timeout scrubbed (even if exception echoes key)
    def raise_timeout(request):
        raise httpx.ReadTimeout(f"timeout with {DUMMY_KEY}")

    mock_http(raise_timeout)
    with pytest.raises(ProviderError) as exc:
        _collect_stream(p)
    assert "timed out" in str(exc.value)
    assert DUMMY_KEY not in str(exc.value)
    assert exc.value.__cause__ is None

    with pytest.raises(ProviderError) as c_exc:
        asyncio.run(p.complete(MSGS))
    assert "timed out" in str(c_exc.value)
    assert DUMMY_KEY not in str(c_exc.value)

    # Transport error without key preserves __cause__ for blip_delay
    def raise_read_err(request):
        raise httpx.ReadError("connection dropped mid-stream")

    mock_http(raise_read_err)
    with pytest.raises(ProviderError) as m_exc:
        _collect_stream(p)
    assert "connection error" in str(m_exc.value)
    assert blip_delay(m_exc.value) == 1.0

    # Incomplete SSE stream
    class PartialStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"delta":{"content":"hel"}}]}\n\n'
            raise httpx.RemoteProtocolError("peer closed")

    mock_http(lambda r: httpx.Response(200, stream=PartialStream(), headers={"content-type": "text/event-stream"}))
    got = []

    async def read_partial():
        async for ch in p.stream(MSGS):
            got.append(ch)

    with pytest.raises(ProviderError, match="connection error"):
        asyncio.run(read_partial())
    assert got == ["hel"]

    # Cooperative cancellation propagates CancelledError immediately
    def raise_cancel(request):
        raise asyncio.CancelledError("stop")

    mock_http(raise_cancel)
    with pytest.raises(asyncio.CancelledError):
        _collect_stream(p)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(p.complete(MSGS))


def test_nvapi_shape_redaction_and_config_validation(monkeypatch, tmp_path):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    assert DUMMY_KEY not in redact(f"Authorization: Bearer {DUMMY_KEY}")
    assert DUMMY_KEY not in redact(f"bad key {DUMMY_KEY}")

    bad_cfg = tmp_path / "bad.toml"
    bad_cfg.write_text('sarvam_asr_mode = "bogus"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="sarvam_asr_mode"):
        load_config(path=bad_cfg)

    env_cfg = tmp_path / "ok.toml"
    env_cfg.write_text('provider = "nvidia:qwen/qwen4-35b-a3b"\ntts = "sarvam:bulbul:v4-flash"\n', encoding="utf-8")
    loaded = load_config(path=env_cfg)
    assert loaded.provider == f"nvidia:{DEFAULT_MODEL}"
    assert loaded.tts == "sarvam:bulbul:v4-flash"


def test_multimodal_image_serialization_stream_and_complete(mock_http, monkeypatch):
    import base64

    monkeypatch.setenv("NVIDIA_API_KEY", DUMMY_KEY)
    jpeg_bytes = b"\xff\xd8\xff\xe0\x00\x10JFIFfakejpeg\xff\xd9"
    frame = Frame(jpeg_bytes, 640, 360, 1.0)
    expected_url = f"data:image/jpeg;base64,{base64.b64encode(jpeg_bytes).decode('ascii')}"

    # Text-only request keeps plain string content (no multimodal list)
    seen = mock_http(lambda r: _sse([{"choices": [{"delta": {"content": "text-only"}, "finish_reason": "stop"}]}]))
    p = get_provider(f"nvidia:{DEFAULT_MODEL}", Config())
    assert "".join(_collect_stream(p, images=())) == "text-only"
    assert isinstance(json.loads(seen[0].content)["messages"][-1]["content"], str)

    # Stream request with screenshot serializes image_url data URL + text block intact
    seen = mock_http(lambda r: _sse([{"choices": [{"delta": {"content": "click 10 20\n"}, "finish_reason": "stop"}]}]))
    assert "".join(_collect_stream(p, images=(frame,))) == "click 10 20\n"
    s_body = json.loads(seen[-1].content)
    s_parts = s_body["messages"][-1]["content"]
    assert isinstance(s_parts, list)
    assert s_parts[0] == {"type": "image_url", "image_url": {"url": expected_url}}
    assert s_parts[1] == {"type": "text", "text": MSGS[-1].content}
    assert s_body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in s_body

    # Non-streaming complete() also preserves image_url payload and handles HTTP 400
    seen = mock_http(lambda r: httpx.Response(200, json={"choices": [{"message": {"content": "saw screenshot"}}]}))
    assert asyncio.run(p.complete(MSGS, images=(frame,))) == "saw screenshot"
    c_parts = json.loads(seen[-1].content)["messages"][-1]["content"]
    assert c_parts[0] == {"type": "image_url", "image_url": {"url": expected_url}}
    assert c_parts[1] == {"type": "text", "text": MSGS[-1].content}

    mock_http(lambda r: httpx.Response(400, json={"error": {"message": f"bad image {DUMMY_KEY}"}}))
    with pytest.raises(ProviderError) as err:
        _collect_stream(p, images=(frame,))
    assert err.value.status == 400
    assert DUMMY_KEY not in str(err.value)
