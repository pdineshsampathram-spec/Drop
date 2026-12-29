"""Stage 14 offline tests for capability-aware fallback registry, failure
classification, circuit breakers, retry/backoff/Retry-After, egress consent,
context preservation, interrupted streams, and zero duplicated desktop actions.

Strictly offline: uses mocked providers only, zero network/API/screen/mic access.
"""

from __future__ import annotations

import asyncio
import random

import httpx
import pytest

from freefall.config import Config
from freefall.conversation import ConversationResponder
from freefall.intent_router import IntentRouter
from freefall.providers.base import Frame, Message, ProviderError, StreamTiming
from freefall.providers.fallback import (
    CAPABILITY_REGISTRY,
    CapabilityVerification,
    FailureKind,
    FallbackCoordinator,
    capabilities_for,
    classify_failure,
)
from freefall.server.session import Session


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, delta: float) -> None:
        self.t += delta


class _MockProvider:
    def __init__(
        self,
        spec: str,
        outcomes: list[object],
        *,
        supports_images: bool = True,
        key: str = "",
        partial_before_error: str = "",
        input_tokens: int | None = 100,
        output_tokens: int | None = 25,
    ) -> None:
        self.name = spec
        self.supports_images = supports_images
        self.supports_audio_in = False
        self._key = key
        self._outcomes = list(outcomes)
        self._partial = partial_before_error
        self._in_tok = input_tokens
        self._out_tok = output_tokens
        self.timing = StreamTiming()
        self.calls: list[tuple[list[Message], tuple[Frame, ...]]] = []

    async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
        self.calls.append((list(messages), tuple(images)))
        self.timing = StreamTiming()
        self.timing.mark_headers()
        outcome = self._outcomes.pop(0) if len(self._outcomes) > 1 else self._outcomes[0]
        if isinstance(outcome, BaseException):
            if self._partial:
                self.timing.mark_token()
                yield self._partial
            raise outcome
        if isinstance(outcome, str):
            if outcome:
                self.timing.mark_token()
                yield outcome
            self.timing.input_tokens = self._in_tok
            self.timing.output_tokens = self._out_tok
            self.timing.mark_done()
            return
        raise AssertionError(f"unexpected outcome: {outcome!r}")


def _frame() -> Frame:
    return Frame(jpeg=b"\xff\xd8\xff\xe0MOCK\xff\xd9", width=64, height=64, t=1.0, seq=1)


def test_capability_registry_and_unknown_vision_fail_closed() -> None:
    gem = CAPABILITY_REGISTRY["gemini:gemini-3.5-flash-lite"]
    assert gem.text is True and gem.vision is True and gem.streaming is True
    assert gem.tier == "free"
    # Adapter does not yet wire responseSchema / functionDeclarations -> fail closed.
    assert gem.structured_json is False and gem.tools is False
    assert gem.context_window == 1_048_576
    assert gem.estimate_cost(1_000_000, 1_000_000) == pytest.approx(2.80)

    # Separate per-capability offline vs. live verification:
    # Stage 14.3.8 live-verified read-only structured vision for Gemini 3.5 Flash-Lite,
    # while schema-enforced structured_json, tools, clicking, and desktop automation remain unverified.
    assert gem.live_verification.text == "verified"
    assert gem.live_verification.streaming == "verified"
    assert gem.live_verification.vision == "verified"
    assert gem.live_verification.structured_json == "unverified"
    assert gem.live_verification.tools == "unverified"
    assert gem.offline_verification.vision == "verified"
    assert gem.is_live_verified("text") is True
    assert gem.is_live_verified("vision") is True
    assert gem.is_live_verified("structured_json") is False
    assert gem.is_live_verified("tools") is False
    assert gem.live_verified is True
    assert "NOT live-verified" in gem.notes

    # Updating text live verification must never promote vision/tools or overwrite offline state.
    base = CAPABILITY_REGISTRY["gemini:gemini-4-hydrogen"]
    promoted = base.with_verification("text", scope="live", state="verified")
    assert promoted.live_verification.text == "verified"
    assert promoted.live_verification.vision == "unverified"
    assert promoted.live_verification.streaming == "unverified"
    assert promoted.live_verification.structured_json == "unverified"
    assert promoted.live_verification.tools == "unverified"
    assert promoted.offline_verification == CapabilityVerification()
    assert promoted.live_verified is False

    # Offline and live verification remain independent for NVIDIA failures.
    nv = CAPABILITY_REGISTRY["nvidia:qwen/qwen4-35b-a3b"]
    assert nv.tier == "free"
    assert nv.offline_verification.vision == "verified"
    assert nv.live_verification.text == "failed"
    assert nv.live_verification.streaming == "failed"
    assert nv.live_verification.vision == "failed"
    assert nv.live_verified is False

    # Paid models are explicitly marked paid and unverified.
    assert CAPABILITY_REGISTRY["openrouter:anthropic/claude-haiku-5.5"].tier == "paid"
    assert CAPABILITY_REGISTRY["openai:gpt-6-luna"].tier == "paid"
    assert CAPABILITY_REGISTRY["gemini:gemini-helium"].live_verification.text == "failed"
    assert CAPABILITY_REGISTRY["gemini:gemini-helium"].live_verified is False

    # Unknown model fails closed on vision and remote billing tier.
    unk = capabilities_for("custom:text-only")
    assert unk.text is True and unk.vision is False and unk.tier == "unknown"
    assert unk.supports({"text", "vision"}) is False


def test_failure_classification_matrix() -> None:
    d429 = classify_failure(ProviderError("HTTP 429 from host: slow down", status=429, retry_after=1.5))
    assert d429.kind == FailureKind.RATE_LIMIT and d429.retryable is True and d429.retry_after_s == 1.5

    d503 = classify_failure(ProviderError("HTTP 503 from host: busy", status=503))
    assert d503.kind == FailureKind.TRANSIENT_SERVER and d503.retryable is True and d503.fallback_eligible is True

    d401 = classify_failure(ProviderError("HTTP 401 from host: bad key", status=401))
    assert d401.kind == FailureKind.AUTH and d401.retryable is False and d401.open_circuit_immediately is True

    d404 = classify_failure(ProviderError("HTTP 404 from host: missing", status=404))
    assert d404.kind == FailureKind.MODEL_UNAVAILABLE and d404.retryable is False and d404.open_circuit_immediately

    d400 = classify_failure(ProviderError("HTTP 400 from host: bad body", status=400))
    assert d400.kind == FailureKind.INVALID_REQUEST and d400.retryable is False and d400.fallback_eligible is False

    dto = classify_failure(httpx.ReadTimeout("timed out"))
    assert dto.kind == FailureKind.TIMEOUT and dto.retryable is True

    dconn = classify_failure(httpx.ConnectError("refused"))
    assert dconn.kind == FailureKind.CONNECTION and dconn.retryable is True

    dkey = classify_failure(ProviderError("no Gemini API key (set GEMINI_API_KEY)"))
    assert dkey.kind == FailureKind.MISSING_CREDENTIALS and dkey.retryable is False and dkey.fallback_eligible

    dmid = classify_failure(httpx.RemoteProtocolError("reset"), yielded_any=True)
    assert dmid.kind == FailureKind.INTERRUPTED_STREAM and dmid.retryable is False and dmid.fallback_eligible is False


@pytest.mark.parametrize(
    ("exc", "expected_primary_calls", "expected_err"),
    [
        (ProviderError("HTTP 429 from host: quota", status=429, retry_after=0.5), 2, "http_429"),
        (ProviderError("HTTP 503 from host: overloaded", status=503), 2, "http_503"),
        (httpx.ReadTimeout("read timeout"), 2, "timeout"),
        (ProviderError("HTTP 401 from host: invalid key", status=401), 1, "http_401"),
        (ProviderError("HTTP 404 from host: not found", status=404), 1, "http_404"),
        (ProviderError("no Gemini API key (set GEMINI_API_KEY)"), 1, "missing_credentials"),
    ],
)
def test_fallback_from_primary_preserves_context_and_notifies_user(
    exc: BaseException,
    expected_primary_calls: int,
    expected_err: str,
) -> None:
    sleeps: list[float] = []

    async def fake_sleep(s: float) -> None:
        sleeps.append(s)

    cfg = Config(provider="gemini:gemini-3.5-flash-lite", allowed_providers=["nvidia:qwen/qwen4-35b-a3b"])
    fb = FallbackCoordinator(
        "gemini:gemini-3.5-flash-lite",
        ["nvidia:qwen/qwen4-35b-a3b"],
        cfg,
        sleeper=fake_sleep,
        rng=random.Random(0),
        base_backoff_s=0.1,
    )
    primary = _MockProvider("gemini:gemini-3.5-flash-lite", [exc], key="SECRET_KEY_123")
    backup = _MockProvider("nvidia:qwen/qwen4-35b-a3b", ["Fallback reply from backup."])
    fb.register_provider("gemini:gemini-3.5-flash-lite", primary)
    fb.register_provider("nvidia:qwen/qwen4-35b-a3b", backup)

    history = [
        Message("system", "sys"),
        Message("user", "prev Q"),
        Message("assistant", "prev A"),
        Message("user", "new Q"),
    ]
    res = asyncio.run(fb.generate(history, max_tokens=128))
    assert res.ok is True
    assert res.fallback_used is True
    assert res.provider_spec == "nvidia:qwen/qwen4-35b-a3b"
    assert res.text == "Fallback reply from backup."
    assert "gemini:gemini-3.5-flash-lite" in res.fallback_notice
    assert "nvidia:qwen/qwen4-35b-a3b" in res.fallback_notice
    assert expected_err in res.fallback_notice
    assert len(primary.calls) == expected_primary_calls
    # Full conversation context preserved on fallback switch.
    assert [m.content for m in backup.calls[0][0]] == ["sys", "prev Q", "prev A", "new Q"]
    if expected_err == "http_429":
        assert sleeps == [0.5]  # Retry-After honored
    snap = fb.health_snapshot()
    assert snap[0]["failures"] == expected_primary_calls
    assert snap[1]["successes"] == 1
    assert "SECRET_KEY_123" not in repr(snap) and "new Q" not in repr(snap)


def test_all_providers_fail_returns_clear_error_and_deterministic_fallback() -> None:
    cfg = Config(provider="gemini:gemini-3.5-flash-lite", allowed_providers=["nvidia:qwen/qwen4-35b-a3b"])
    fb = FallbackCoordinator("gemini:gemini-3.5-flash-lite", ["nvidia:qwen/qwen4-35b-a3b"], cfg, base_backoff_s=0.0)
    fb.register_provider(
        "gemini:gemini-3.5-flash-lite",
        _MockProvider("gemini:gemini-3.5-flash-lite", [ProviderError("HTTP 503 from h: down", status=503)]),
    )
    fb.register_provider(
        "nvidia:qwen/qwen4-35b-a3b", _MockProvider("nvidia:qwen/qwen4-35b-a3b", [httpx.ReadTimeout("timeout")])
    )

    responder = ConversationResponder(fallback_coordinator=fb, timeout_s=5.0)
    res = asyncio.run(responder.respond("Explain quantum computing briefly."))
    assert res.mode == "ai_fallback_deterministic"
    assert res.error_code == "timeout"
    assert "timed out" in res.text.lower()


def test_circuit_breaker_opens_skips_and_recovers_after_cooldown() -> None:
    clock = _FakeClock()
    cfg = Config(provider="gemini:gemini-3.5-flash-lite", allowed_providers=["nvidia:qwen/qwen4-35b-a3b"])
    fb = FallbackCoordinator(
        "gemini:gemini-3.5-flash-lite",
        ["nvidia:qwen/qwen4-35b-a3b"],
        cfg,
        clock=clock,
        failure_threshold=2,
        cooldown_s=30.0,
        base_backoff_s=0.0,
    )
    primary = _MockProvider("gemini:gemini-3.5-flash-lite", [ProviderError("HTTP 503 from h: down", status=503)])
    backup = _MockProvider("nvidia:qwen/qwen4-35b-a3b", ["backup ok"])
    fb.register_provider("gemini:gemini-3.5-flash-lite", primary)
    fb.register_provider("nvidia:qwen/qwen4-35b-a3b", backup)

    # First call hits primary twice (1 + 1 retry) -> hits failure_threshold=2 -> opens circuit.
    r1 = asyncio.run(fb.generate([Message("user", "hi")]))
    assert r1.ok and r1.fallback_used and fb.health("gemini:gemini-3.5-flash-lite").state == "open"
    assert len(primary.calls) == 2

    # Second call during cooldown skips primary immediately (0 calls to primary).
    r2 = asyncio.run(fb.generate([Message("user", "hi2")]))
    assert r2.ok and r2.fallback_used and len(primary.calls) == 2
    assert any(a.error_kind == "circuit_open" for a in r2.attempts)

    # Advance past cooldown -> half_open recovery probe succeeds -> circuit closes!
    clock.advance(31.0)
    primary._outcomes = ["primary recovered"]
    r3 = asyncio.run(fb.generate([Message("user", "hi3")]))
    assert r3.ok and r3.fallback_used is False and r3.text == "primary recovered"
    assert fb.health("gemini:gemini-3.5-flash-lite").state == "closed"


def test_vision_never_routes_to_text_only_or_unconsented_provider() -> None:
    # 1) Text-only fallback must be skipped for vision requests.
    cfg = Config(
        provider="gemini:gemini-3.5-flash-lite",
        allowed_providers=["custom:text-only", "nvidia:qwen/qwen4-35b-a3b"],
    )
    fb = FallbackCoordinator(
        "gemini:gemini-3.5-flash-lite",
        ["custom:text-only", "nvidia:qwen/qwen4-35b-a3b"],
        cfg,
        base_backoff_s=0.0,
    )
    primary = _MockProvider("gemini:gemini-3.5-flash-lite", [ProviderError("HTTP 503 from h: down", status=503)])
    text_only = _MockProvider("custom:text-only", ["should never see image"], supports_images=False)
    vision_ok = _MockProvider("nvidia:qwen/qwen4-35b-a3b", ["I see a test frame."], supports_images=True)
    fb.register_provider("gemini:gemini-3.5-flash-lite", primary)
    fb.register_provider("custom:text-only", text_only)
    fb.register_provider("nvidia:qwen/qwen4-35b-a3b", vision_ok)

    res = asyncio.run(fb.generate([Message("user", "what is visible?")], images=(_frame(),)))
    assert res.ok and res.provider_spec == "nvidia:qwen/qwen4-35b-a3b"
    assert text_only.calls == []
    assert any(a.spec == "custom:text-only" and a.error_kind == "capability_mismatch" for a in res.attempts)

    # 2) Unconsented fallback vendor (NOT in allowed_providers) MUST NOT receive screen images.
    cfg_no_consent = Config(provider="gemini:gemini-3.5-flash-lite", allowed_providers=[])
    fb2 = FallbackCoordinator(
        "gemini:gemini-3.5-flash-lite",
        ["nvidia:qwen/qwen4-35b-a3b"],
        cfg_no_consent,
        base_backoff_s=0.0,
    )
    p2 = _MockProvider("gemini:gemini-3.5-flash-lite", [ProviderError("HTTP 503 from h: down", status=503)])
    unconsented = _MockProvider("nvidia:qwen/qwen4-35b-a3b", ["must never run"], supports_images=True)
    fb2.register_provider("gemini:gemini-3.5-flash-lite", p2)
    fb2.register_provider("nvidia:qwen/qwen4-35b-a3b", unconsented)

    res2 = asyncio.run(fb2.generate([Message("user", "what is visible?")], images=(_frame(),)))
    assert res2.ok is False
    assert unconsented.calls == []
    assert any(a.spec == "nvidia:qwen/qwen4-35b-a3b" and a.error_kind == "egress_denied" for a in res2.attempts)


def test_interrupted_stream_never_retries_or_switches_and_no_duplicate_tasks() -> None:
    cfg = Config(provider="gemini:gemini-3.5-flash-lite", allowed_providers=["nvidia:qwen/qwen4-35b-a3b"])
    fb = FallbackCoordinator("gemini:gemini-3.5-flash-lite", ["nvidia:qwen/qwen4-35b-a3b"], cfg, base_backoff_s=0.0)
    primary = _MockProvider(
        "gemini:gemini-3.5-flash-lite",
        [httpx.RemoteProtocolError("stream cut")],
        partial_before_error="Partial answer ",
    )
    backup = _MockProvider("nvidia:qwen/qwen4-35b-a3b", ["duplicate reply must not run"])
    fb.register_provider("gemini:gemini-3.5-flash-lite", primary)
    fb.register_provider("nvidia:qwen/qwen4-35b-a3b", backup)

    res = asyncio.run(fb.generate([Message("user", "Explain TCP.")]))
    assert res.ok is False
    assert res.error_code == "interrupted_stream"
    assert res.partial_text == "Partial answer"
    assert len(primary.calls) == 1
    assert backup.calls == []

    # Session integration: visual/chat fallback creates ZERO desktop tasks and announces fallback provider.
    class _FakeWS:
        def __init__(self) -> None:
            self.events: list[dict] = []

        async def send(self, payload: str | bytes) -> None:
            import json

            if isinstance(payload, str):
                self.events.append(json.loads(payload))

    async def run_session() -> None:
        ws = _FakeWS()
        scfg = Config(
            provider="gemini:gemini-3.5-flash-lite",
            fallback_providers=["nvidia:qwen/qwen4-35b-a3b"],
            allowed_providers=["nvidia:qwen/qwen4-35b-a3b"],
            decider="local",
            stt="off",
            tts="off",
            tts_enabled=False,
            dry_run=True,
            intent_router_ai=False,
            persist_transcripts=False,
        )
        s = Session(scfg, ws)
        fb_s = FallbackCoordinator("gemini:gemini-3.5-flash-lite", scfg.fallback_providers, scfg, base_backoff_s=0.0)
        p_s = _MockProvider("gemini:gemini-3.5-flash-lite", [ProviderError("HTTP 503 from h: busy", status=503)])
        b_s = _MockProvider("nvidia:qwen/qwen4-35b-a3b", ["Backup answered."])
        fb_s.register_provider("gemini:gemini-3.5-flash-lite", p_s)
        fb_s.register_provider("nvidia:qwen/qwen4-35b-a3b", b_s)
        s.intent_router = IntentRouter(p_s, allow_classifier=False)
        s.responder = ConversationResponder(p_s, fallback_coordinator=fb_s)
        try:
            await s.handle_turn("Explain recursion simply.")
            assert s.tasks.list() == []
            say = [e for e in ws.events if e["type"] == "say"]
            assert len(say) == 1
            assert "nvidia:qwen/qwen4-35b-a3b" in say[0]["data"]["text"]
            assert "Backup answered." in say[0]["data"]["text"]
        finally:
            await s.close()

    asyncio.run(run_session())


def test_text_fallback_enforces_cloud_consent_and_local_bypass() -> None:
    secret_prompt = "CONFIDENTIAL_USER_PROMPT_XYZ_987"

    # 1) Unapproved remote fallback MUST be skipped even for ordinary text.
    cfg_no_consent = Config(provider="gemini:gemini-3.5-flash-lite", allowed_providers=[])
    fb = FallbackCoordinator(
        "gemini:gemini-3.5-flash-lite", ["nvidia:qwen/qwen4-35b-a3b"], cfg_no_consent, base_backoff_s=0.0
    )
    primary = _MockProvider("gemini:gemini-3.5-flash-lite", [ProviderError("HTTP 503 from h: down", status=503)])
    backup = _MockProvider("nvidia:qwen/qwen4-35b-a3b", ["must not receive text"])
    fb.register_provider("gemini:gemini-3.5-flash-lite", primary)
    fb.register_provider("nvidia:qwen/qwen4-35b-a3b", backup)

    res = asyncio.run(fb.generate([Message("user", secret_prompt)]))
    assert res.ok is False
    assert backup.calls == []
    assert res.unapproved_providers == ("nvidia:qwen/qwen4-35b-a3b",)
    assert "nvidia:qwen/qwen4-35b-a3b" in res.fallback_notice
    assert "allowed_providers" in res.fallback_notice
    assert secret_prompt not in res.fallback_notice

    # Responder surfaces the approval hint without exposing prompt contents.
    responder = ConversationResponder(fallback_coordinator=fb, timeout_s=5.0)
    cresp = asyncio.run(responder.respond(secret_prompt))
    assert cresp.mode == "ai_fallback_deterministic"
    assert "nvidia:qwen/qwen4-35b-a3b" in cresp.text
    assert secret_prompt not in cresp.text

    # 2) Genuinely local loopback provider bypasses cloud egress consent for text.
    cfg_local = Config(
        provider="gemini:gemini-3.5-flash-lite",
        allowed_providers=[],
        base_urls={"ollama": "http://127.0.0.1:11434/v1"},
    )
    fb_local = FallbackCoordinator("gemini:gemini-3.5-flash-lite", ["ollama:qwen"], cfg_local, base_backoff_s=0.0)
    p_l = _MockProvider("gemini:gemini-3.5-flash-lite", [ProviderError("HTTP 503 from h: down", status=503)])
    local_ok = _MockProvider("ollama:qwen", ["Local loopback reply."], supports_images=False)
    fb_local.register_provider("gemini:gemini-3.5-flash-lite", p_l)
    fb_local.register_provider("ollama:qwen", local_ok)

    res_local = asyncio.run(fb_local.generate([Message("user", "Hello local")]))
    assert res_local.ok is True and res_local.provider_spec == "ollama:qwen"
    assert res_local.fallback_used is True and len(local_ok.calls) == 1

    # 3) Non-loopback self-hosted URL is NOT local and must be blocked without consent.
    cfg_remote_ollama = Config(
        provider="gemini:gemini-3.5-flash-lite",
        allowed_providers=[],
        base_urls={"ollama": "https://remote-ollama.example/v1"},
    )
    fb_remote = FallbackCoordinator(
        "gemini:gemini-3.5-flash-lite", ["ollama:qwen"], cfg_remote_ollama, base_backoff_s=0.0
    )
    p_r = _MockProvider("gemini:gemini-3.5-flash-lite", [ProviderError("HTTP 503 from h: down", status=503)])
    remote_ollama = _MockProvider("ollama:qwen", ["must not run"], supports_images=False)
    fb_remote.register_provider("gemini:gemini-3.5-flash-lite", p_r)
    fb_remote.register_provider("ollama:qwen", remote_ollama)

    res_remote = asyncio.run(fb_remote.generate([Message("user", "Hello remote")]))
    assert res_remote.ok is False and remote_ollama.calls == []
    assert any(a.spec == "ollama:qwen" and a.error_kind == "paid_tier_blocked" for a in res_remote.attempts)

    # Even with free_tier_only=False, non-loopback remote ollama still fails egress consent!
    fb_remote_egress = FallbackCoordinator(
        "gemini:gemini-3.5-flash-lite",
        ["ollama:qwen"],
        cfg_remote_ollama,
        base_backoff_s=0.0,
        free_tier_only=False,
    )
    fb_remote_egress.register_provider("gemini:gemini-3.5-flash-lite", p_r)
    fb_remote_egress.register_provider("ollama:qwen", remote_ollama)
    res_eg = asyncio.run(fb_remote_egress.generate([Message("user", "Hello remote")]))
    assert res_eg.ok is False and remote_ollama.calls == []
    assert res_eg.unapproved_providers == ("ollama:qwen",)


def test_free_tier_only_blocks_paid_fallbacks_and_skips_hard_quota_retries() -> None:
    # 1) Known paid models + unknown remote models are NEVER auto-switched to when free_tier_only=True.
    cfg = Config(
        provider="gemini:gemini-3.5-flash-lite",
        allowed_providers=[
            "openai:gpt-6-luna",
            "openrouter:anthropic/claude-haiku-5.5",
            "anthropic:claude-haiku-5-5",
        ],
    )
    fb = FallbackCoordinator(
        "gemini:gemini-3.5-flash-lite",
        ["openai:gpt-6-luna", "openrouter:anthropic/claude-haiku-5.5", "anthropic:claude-haiku-5-5"],
        cfg,
        base_backoff_s=0.0,
    )
    primary = _MockProvider(
        "gemini:gemini-3.5-flash-lite",
        [ProviderError("HTTP 429 from h: RESOURCE_EXHAUSTED daily quota exceeded", status=429)],
    )
    paid_openai = _MockProvider("openai:gpt-6-luna", ["must never call paid"])
    paid_or = _MockProvider("openrouter:anthropic/claude-haiku-5.5", ["must never call paid"])
    paid_anth = _MockProvider("anthropic:claude-haiku-5-5", ["must never call unknown remote"])
    fb.register_provider("gemini:gemini-3.5-flash-lite", primary)
    fb.register_provider("openai:gpt-6-luna", paid_openai)
    fb.register_provider("openrouter:anthropic/claude-haiku-5.5", paid_or)
    fb.register_provider("anthropic:claude-haiku-5-5", paid_anth)

    res = asyncio.run(fb.generate([Message("user", "Summarize free tiers.")]))
    assert res.ok is False
    # Hard daily quota 429 MUST NOT retry (saves free-tier quota).
    assert len(primary.calls) == 1
    assert paid_openai.calls == [] and paid_or.calls == [] and paid_anth.calls == []
    assert set(res.blocked_paid_providers) == {
        "openai:gpt-6-luna",
        "openrouter:anthropic/claude-haiku-5.5",
        "anthropic:claude-haiku-5-5",
    }
    assert "free-tier-only" in res.fallback_notice

    # Long Retry-After (>2s) also skips retry to avoid blocking / burning quota.
    d_long = classify_failure(ProviderError("HTTP 429 from h: slow down", status=429, retry_after=30.0))
    assert d_long.kind == FailureKind.RATE_LIMIT and d_long.retryable is False and d_long.fallback_eligible is True


def test_streaming_pre_first_token_vs_post_partial_output_and_single_speech() -> None:
    import json

    class _FakeWS:
        def __init__(self) -> None:
            self.events: list[dict] = []

        async def send(self, payload: str | bytes) -> None:
            if isinstance(payload, str):
                self.events.append(json.loads(payload))

    class _RecordingTTS:
        def __init__(self) -> None:
            self.spoken: list[str] = []

        async def stream_pcm(self, text: str, *, language_code=None, speaker=None, cancel_event=None):
            self.spoken.append(text)
            yield b"\x00\x00" * 16

    async def run_case(primary_exc: BaseException, partial: str) -> tuple[list[dict], list[str], int, int]:
        ws = _FakeWS()
        scfg = Config(
            provider="gemini:gemini-3.5-flash-lite",
            fallback_providers=["nvidia:qwen/qwen4-35b-a3b"],
            allowed_providers=["nvidia:qwen/qwen4-35b-a3b"],
            decider="local",
            stt="off",
            tts="sarvam:bulbul:v4-flash",
            tts_enabled=True,
            dry_run=True,
            intent_router_ai=False,
            persist_transcripts=False,
        )
        s = Session(scfg, ws)
        tts = _RecordingTTS()
        s._tts = tts
        fb_s = FallbackCoordinator("gemini:gemini-3.5-flash-lite", scfg.fallback_providers, scfg, base_backoff_s=0.0)
        p_s = _MockProvider("gemini:gemini-3.5-flash-lite", [primary_exc], partial_before_error=partial)
        b_s = _MockProvider("nvidia:qwen/qwen4-35b-a3b", ["Free-tier backup answer."])
        fb_s.register_provider("gemini:gemini-3.5-flash-lite", p_s)
        fb_s.register_provider("nvidia:qwen/qwen4-35b-a3b", b_s)
        s.intent_router = IntentRouter(p_s, allow_classifier=False)
        s.responder = ConversationResponder(p_s, fallback_coordinator=fb_s)
        try:
            await s.handle_turn("Explain how DNS works simply.")
            if s.speech is not None:
                await s.speech.wait_idle(timeout=2.0)
            return ws.events, list(tts.spoken), len(b_s.calls), len(s.tasks.list())
        finally:
            await s.close()

    # Case A: Primary fails BEFORE first token -> backup responds, single speech, 0 tasks.
    events_a, spoken_a, backup_calls_a, tasks_a = asyncio.run(
        run_case(ProviderError("HTTP 503 from h: overloaded", status=503), "")
    )
    say_a = [e for e in events_a if e["type"] == "say"]
    assert backup_calls_a == 1
    assert tasks_a == 0
    assert len(say_a) == 1
    assert "nvidia:qwen/qwen4-35b-a3b" in say_a[0]["data"]["text"]
    assert "Free-tier backup answer." in say_a[0]["data"]["text"]
    assert len(spoken_a) == 1

    # Case B: Primary fails AFTER partial output -> NO switch, NO stitching, interruption notice, single speech, 0 tasks.
    events_b, spoken_b, backup_calls_b, tasks_b = asyncio.run(
        run_case(httpx.RemoteProtocolError("stream dropped"), "DNS maps names")
    )
    say_b = [e for e in events_b if e["type"] == "say"]
    assert backup_calls_b == 0
    assert tasks_b == 0
    assert len(say_b) == 1
    text_b = say_b[0]["data"]["text"]
    assert "DNS maps names" in text_b
    assert "interrupted" in text_b.lower()
    assert "Free-tier backup answer." not in text_b
    assert len(spoken_b) == 1
