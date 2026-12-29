"""Capability-aware AI model/provider fallback system for DROP.

Reuses Freefall's existing `Provider` protocol, `get_provider()`, `ProviderError`,
`BLIP_STATUS`, `redact_provider_text()`, and `safety/egress.py` consent checks.

Guarantees:
- Pure inference routing only: never retries desktop clicks, typing, emails, or tasks.
- Vision requests never route to text-only models.
- ALL non-primary remote fallback providers (text and vision) require explicit
  `allowed_providers` consent; only genuinely local providers bypass cloud egress.
- Free-tier-only guard (`free_tier_only=True` by default) never auto-switches to
  paid or unverified-tier remote providers.
- Verification states are tracked per capability and separately for offline vs. live.
- Never switches providers silently: returns an explicit `fallback_notice`.
- Interrupted streams (after partial output) never replay/stitch a second provider.
- Health/cost/latency metrics remain strictly local and never store keys, prompts,
  or screenshots.
"""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable, Literal, Sequence

import httpx

from ..config import APPROVED_FREE_TIER_LLM_VENDORS, Config, split_spec
from ..redact import redact_provider_text
from ..safety import egress
from . import get_provider
from .base import Frame, Message, Provider, ProviderError, StreamTiming, _chain, _status

CircuitState = Literal["closed", "open", "half_open"]
Capability = Literal["text", "vision", "streaming", "structured_json", "tools"]
VerificationState = Literal["unverified", "verified", "failed"]
VerificationScope = Literal["offline", "live"]
BillingTier = Literal["free", "local", "paid", "unknown"]

_ALL_CAPABILITIES: tuple[Capability, ...] = ("text", "streaming", "vision", "structured_json", "tools")

# Phrases indicating an exhausted hard/daily free-tier quota where retrying wastes quota.
_HARD_QUOTA_MARKERS: tuple[str, ...] = (
    "resource_exhausted",
    "quota exceeded",
    "exceeded your current quota",
    "insufficient_quota",
    "per day",
    "daily",
    "rpd",
    "tpd",
    "billing",
)
_MAX_RETRY_AFTER_S = 2.0


@dataclass(frozen=True)
class CapabilityVerification:
    """Per-capability verification state within one scope (offline or live).

    Updating one capability never promotes sibling capabilities.
    """

    text: VerificationState = "unverified"
    streaming: VerificationState = "unverified"
    vision: VerificationState = "unverified"
    structured_json: VerificationState = "unverified"
    tools: VerificationState = "unverified"

    def status_for(self, capability: str) -> VerificationState:
        return getattr(self, capability, "unverified")

    def with_result(self, capability: Capability, state: VerificationState) -> CapabilityVerification:
        return CapabilityVerification(
            text=state if capability == "text" else self.text,
            streaming=state if capability == "streaming" else self.streaming,
            vision=state if capability == "vision" else self.vision,
            structured_json=state if capability == "structured_json" else self.structured_json,
            tools=state if capability == "tools" else self.tools,
        )

    def as_dict(self) -> dict[str, VerificationState]:
        return {cap: self.status_for(cap) for cap in _ALL_CAPABILITIES}


def format_egress_approval_notice(blocked: Sequence[str]) -> str:
    """Non-sensitive notice naming unapproved fallback providers without prompt content."""
    unique = list(dict.fromkeys(s for s in blocked if s))
    if not unique:
        return ""
    joined = ", ".join(unique)
    return f"Skipped unapproved fallback provider(s): {joined}. Add to allowed_providers to approve cloud egress."


def format_paid_tier_notice(blocked: Sequence[str]) -> str:
    """Non-sensitive notice explaining free-tier-only fallback exclusions."""
    unique = list(dict.fromkeys(s for s in blocked if s))
    if not unique:
        return ""
    joined = ", ".join(unique)
    return f"Skipped non-free-tier fallback provider(s): {joined}. DROP is configured for free-tier-only fallback."


@dataclass(frozen=True)
class ModelCapabilities:
    """Declared capabilities, billing tier, and separate offline/live verification."""

    spec: str
    vendor: str
    model: str
    text: bool = True
    vision: bool = False
    streaming: bool = True
    structured_json: bool = False
    tools: bool = False
    context_window: int | None = None
    max_output_tokens: int | None = None
    timeout_s: float = 20.0
    max_retries: int = 1
    # Reference paid-tier list rates (per 1M tokens) when published; None when unknown.
    # Free-tier calls cost $0 until quota is exhausted.
    cost_input_per_1m_usd: float | None = None
    cost_output_per_1m_usd: float | None = None
    tier: BillingTier = "unknown"
    offline_verification: CapabilityVerification = field(default_factory=CapabilityVerification)
    live_verification: CapabilityVerification = field(default_factory=CapabilityVerification)
    notes: str = ""

    @property
    def live_verified(self) -> bool:
        """True ONLY when every declared enabled capability is live-verified."""
        enabled = [cap for cap in _ALL_CAPABILITIES if getattr(self, cap, False)]
        return bool(enabled) and all(self.live_verification.status_for(cap) == "verified" for cap in enabled)

    def is_live_verified(self, capability: Capability) -> bool:
        return self.live_verification.status_for(capability) == "verified"

    def is_offline_verified(self, capability: Capability) -> bool:
        return self.offline_verification.status_for(capability) == "verified"

    def verification_snapshot(self) -> dict[str, dict[str, VerificationState]]:
        return {
            "offline": self.offline_verification.as_dict(),
            "live": self.live_verification.as_dict(),
        }

    def with_verification(
        self,
        capability: Capability,
        *,
        scope: VerificationScope,
        state: VerificationState,
    ) -> ModelCapabilities:
        """Return a copy updating only one capability inside one scope (offline or live)."""
        if scope == "live":
            return ModelCapabilities(
                spec=self.spec,
                vendor=self.vendor,
                model=self.model,
                text=self.text,
                vision=self.vision,
                streaming=self.streaming,
                structured_json=self.structured_json,
                tools=self.tools,
                context_window=self.context_window,
                max_output_tokens=self.max_output_tokens,
                timeout_s=self.timeout_s,
                max_retries=self.max_retries,
                cost_input_per_1m_usd=self.cost_input_per_1m_usd,
                cost_output_per_1m_usd=self.cost_output_per_1m_usd,
                tier=self.tier,
                offline_verification=self.offline_verification,
                live_verification=self.live_verification.with_result(capability, state),
                notes=self.notes,
            )
        return ModelCapabilities(
            spec=self.spec,
            vendor=self.vendor,
            model=self.model,
            text=self.text,
            vision=self.vision,
            streaming=self.streaming,
            structured_json=self.structured_json,
            tools=self.tools,
            context_window=self.context_window,
            max_output_tokens=self.max_output_tokens,
            timeout_s=self.timeout_s,
            max_retries=self.max_retries,
            cost_input_per_1m_usd=self.cost_input_per_1m_usd,
            cost_output_per_1m_usd=self.cost_output_per_1m_usd,
            tier=self.tier,
            offline_verification=self.offline_verification.with_result(capability, state),
            live_verification=self.live_verification,
            notes=self.notes,
        )

    def supports(self, required: set[str] | frozenset[str]) -> bool:
        for cap in required:
            if not getattr(self, cap, False):
                return False
        return True

    def estimate_cost(self, input_tokens: int | None, output_tokens: int | None) -> float | None:
        if self.cost_input_per_1m_usd is None or self.cost_output_per_1m_usd is None:
            return None
        in_tok = max(0, int(input_tokens or 0))
        out_tok = max(0, int(output_tokens or 0))
        return round(
            (in_tok / 1_000_000.0) * self.cost_input_per_1m_usd + (out_tok / 1_000_000.0) * self.cost_output_per_1m_usd,
            8,
        )


# Conservative built-in registry. Unknown specs default to `vision=False`, `tier="unknown"`,
# and all verification states `"unverified"`.
# `structured_json` and `tools` are False where DROP's adapter does not yet serialize
# `responseSchema` / `functionDeclarations`.
CAPABILITY_REGISTRY: dict[str, ModelCapabilities] = {
    "gemini:gemini-3.5-flash-lite": ModelCapabilities(
        spec="gemini:gemini-3.5-flash-lite",
        vendor="gemini",
        model="gemini-3.5-flash-lite",
        text=True,
        vision=True,
        streaming=True,
        structured_json=False,  # gemini.py does not yet emit responseMimeType/responseSchema
        tools=False,  # gemini.py does not yet emit functionDeclarations
        context_window=1_048_576,
        max_output_tokens=65_536,
        timeout_s=20.0,
        max_retries=1,
        # Paid-tier reference list rates (free-tier calls cost $0 under project quota).
        cost_input_per_1m_usd=0.30,
        cost_output_per_1m_usd=2.50,
        tier="free",
        offline_verification=CapabilityVerification(text="verified", streaming="verified", vision="verified"),
        live_verification=CapabilityVerification(text="verified", streaming="verified", vision="verified"),
        notes=(
            "Free tier active (no card; Google may use free-tier content to improve products). "
            "Text (Stage 6.2, 1.42s), SSE streaming (Stage 6.3, 1.70s), and read-only structured "
            "screen vision (Stage 14.3.8, 2026-12-27, HTTP 200, 1 req, 0 retries, 2.86s, "
            "1378 in / 425 out of 544, truncated=False, timing_monotonic=True, 8/8 controls "
            "converted norm1000_yxyx->norm1000_xyxy, x_err=0.0/1000, max y linear-fit residual "
            "0.82/1000 diagnostic-only) are live-verified. "
            "NOT live-verified: schema-enforced structured_json (responseSchema not wired), "
            "tools/function calling, AX-grounded clicking, and desktop automation."
        ),
    ),
    "gemini:gemini-4-hydrogen": ModelCapabilities(
        spec="gemini:gemini-4-hydrogen",
        vendor="gemini",
        model="gemini-4-hydrogen",
        text=True,
        vision=True,
        streaming=True,
        structured_json=False,
        tools=False,
        context_window=1_048_576,
        max_output_tokens=32_768,
        timeout_s=25.0,
        max_retries=1,
        tier="free",
        offline_verification=CapabilityVerification(),
        live_verification=CapabilityVerification(),
        notes="Listed on Google AI Studio Free Tier; account availability and DROP live behavior unverified.",
    ),
    "gemini:gemini-helium": ModelCapabilities(
        spec="gemini:gemini-helium",
        vendor="gemini",
        model="gemini-helium",
        text=True,
        vision=True,
        streaming=True,
        structured_json=False,
        tools=False,
        timeout_s=25.0,
        max_retries=1,
        tier="unknown",
        offline_verification=CapabilityVerification(),
        live_verification=CapabilityVerification(text="failed"),
        notes="Returned HTTP 503 (temporary high demand) in Stage 6.1; free-tier quota unverified.",
    ),
    "nvidia:qwen/qwen4-35b-a3b": ModelCapabilities(
        spec="nvidia:qwen/qwen4-35b-a3b",
        vendor="nvidia",
        model="qwen/qwen4-35b-a3b",
        text=True,
        vision=True,
        streaming=True,
        structured_json=True,
        tools=False,
        timeout_s=30.0,
        max_retries=1,
        tier="free",
        offline_verification=CapabilityVerification(text="verified", streaming="verified", vision="verified"),
        live_verification=CapabilityVerification(text="failed", streaming="failed", vision="failed"),
        notes=(
            "NVIDIA NIM developer free prototyping tier (no card, ~40 RPM dynamic, non-commercial). "
            "Offline mocks pass; live Stages 5/5.2/5.3 timed out at 45s before_headers."
        ),
    ),
    "openrouter:anthropic/claude-haiku-5.5": ModelCapabilities(
        spec="openrouter:anthropic/claude-haiku-5.5",
        vendor="openrouter",
        model="anthropic/claude-haiku-5.5",
        text=True,
        vision=True,
        streaming=True,
        structured_json=False,
        tools=False,
        timeout_s=25.0,
        max_retries=1,
        tier="paid",
        offline_verification=CapabilityVerification(),
        live_verification=CapabilityVerification(),
        notes="PAID API ONLY (excluded from DROP free-tier fallback). Upstream Freefall model_picks.json entry only.",
    ),
    "openai:gpt-6-luna": ModelCapabilities(
        spec="openai:gpt-6-luna",
        vendor="openai",
        model="gpt-6-luna",
        text=True,
        vision=True,
        streaming=True,
        structured_json=False,
        tools=False,
        context_window=1_050_000,
        max_output_tokens=128_000,
        timeout_s=25.0,
        max_retries=1,
        cost_input_per_1m_usd=0.10,
        cost_output_per_1m_usd=0.50,
        tier="paid",
        offline_verification=CapabilityVerification(),
        live_verification=CapabilityVerification(),
        notes=(
            "PAID API ONLY — no permanent OpenAI API free tier (consumer ChatGPT Free only). "
            "Excluded from DROP free-tier fallback."
        ),
    ),
}


def capabilities_for(spec: str, provider: Provider | None = None, *, is_local: bool = False) -> ModelCapabilities:
    """Look up declared capabilities for `spec`, failing closed on unknown vision/tier."""
    clean = (spec or "").strip()
    if clean in CAPABILITY_REGISTRY:
        return CAPABILITY_REGISTRY[clean]
    vendor, model = split_spec(clean)
    return ModelCapabilities(
        spec=clean,
        vendor=vendor,
        model=model,
        text=True,
        vision=bool(getattr(provider, "supports_images", False)) if provider is not None else False,
        streaming=provider is not None or vendor != "fake",
        structured_json=False,
        tools=False,
        tier="local" if is_local else "unknown",
        offline_verification=CapabilityVerification(),
        live_verification=CapabilityVerification(),
        notes="Unregistered spec; vision requires explicit provider declaration and remote tier fails closed.",
    )


class FailureKind(str, Enum):
    RATE_LIMIT = "rate_limit"
    TRANSIENT_SERVER = "transient_server"
    TIMEOUT = "timeout"
    CONNECTION = "connection_error"
    AUTH = "auth_error"
    MODEL_UNAVAILABLE = "model_unavailable"
    INVALID_REQUEST = "invalid_request"
    MALFORMED_RESPONSE = "malformed_response"
    INTERRUPTED_STREAM = "interrupted_stream"
    MISSING_CREDENTIALS = "missing_credentials"
    CAPABILITY_MISMATCH = "capability_mismatch"
    EGRESS_DENIED = "egress_denied"
    UNKNOWN = "unknown_error"


@dataclass(frozen=True)
class FailureDecision:
    kind: FailureKind
    retryable: bool
    fallback_eligible: bool
    open_circuit_immediately: bool
    status: int | None = None
    retry_after_s: float | None = None
    detail: str = ""


def classify_failure(
    exc: BaseException,
    *,
    yielded_any: bool = False,
    secret: str | None = None,
) -> FailureDecision:
    """Classify provider failures into retryable/permanent and fallback-eligible rules."""
    extra = (secret,) if secret else ()
    raw_msg = str(exc)
    safe_detail = redact_provider_text(raw_msg, extra=extra)[:200]
    low = raw_msg.lower()

    if yielded_any:
        return FailureDecision(
            kind=FailureKind.INTERRUPTED_STREAM,
            retryable=False,
            fallback_eligible=False,
            open_circuit_immediately=False,
            detail=safe_detail,
        )

    status: int | None = None
    retry_after: float | None = None
    for item in _chain(exc):
        if status is None:
            status = _status(item)
        if retry_after is None and isinstance(item, ProviderError):
            retry_after = item.retry_after

    if status == 429:
        hard_quota = any(tok in low for tok in _HARD_QUOTA_MARKERS) or (
            retry_after is not None and retry_after > _MAX_RETRY_AFTER_S
        )
        return FailureDecision(
            kind=FailureKind.RATE_LIMIT,
            retryable=not hard_quota,
            fallback_eligible=True,
            open_circuit_immediately=False,
            status=429,
            retry_after_s=retry_after,
            detail=safe_detail,
        )
    if status in (500, 502, 503, 504):
        return FailureDecision(
            kind=FailureKind.TRANSIENT_SERVER,
            retryable=True,
            fallback_eligible=True,
            open_circuit_immediately=False,
            status=status,
            retry_after_s=retry_after,
            detail=safe_detail,
        )
    if status in (401, 403):
        return FailureDecision(
            kind=FailureKind.AUTH,
            retryable=False,
            fallback_eligible=True,
            open_circuit_immediately=True,
            status=status,
            detail=safe_detail,
        )
    if status == 404:
        return FailureDecision(
            kind=FailureKind.MODEL_UNAVAILABLE,
            retryable=False,
            fallback_eligible=True,
            open_circuit_immediately=True,
            status=404,
            detail=safe_detail,
        )
    if status == 400:
        return FailureDecision(
            kind=FailureKind.INVALID_REQUEST,
            retryable=False,
            fallback_eligible=False,
            open_circuit_immediately=False,
            status=400,
            detail=safe_detail,
        )

    if any(tok in low for tok in ("api key", "set gemini_api_key", "set nvidia_api_key", "no openai api key")):
        return FailureDecision(
            kind=FailureKind.MISSING_CREDENTIALS,
            retryable=False,
            fallback_eligible=True,
            open_circuit_immediately=True,
            detail=safe_detail,
        )
    if "does not have verified image input support" in low or "empty image frame" in low:
        return FailureDecision(
            kind=FailureKind.CAPABILITY_MISMATCH,
            retryable=False,
            fallback_eligible=True,
            open_circuit_immediately=False,
            detail=safe_detail,
        )
    if "malformed" in low or "empty response" in low:
        return FailureDecision(
            kind=FailureKind.MALFORMED_RESPONSE,
            retryable=False,
            fallback_eligible=True,
            open_circuit_immediately=False,
            detail=safe_detail,
        )
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)) or isinstance(exc.__cause__, httpx.TimeoutException):
        return FailureDecision(
            kind=FailureKind.TIMEOUT,
            retryable=True,
            fallback_eligible=True,
            open_circuit_immediately=False,
            detail=safe_detail,
        )
    if "timed out" in low or "timeout" in low:
        return FailureDecision(
            kind=FailureKind.TIMEOUT,
            retryable=True,
            fallback_eligible=True,
            open_circuit_immediately=False,
            detail=safe_detail,
        )
    if (
        isinstance(exc, httpx.TransportError)
        or isinstance(exc.__cause__, httpx.TransportError)
        or "connection error" in low
    ):
        return FailureDecision(
            kind=FailureKind.CONNECTION,
            retryable=True,
            fallback_eligible=True,
            open_circuit_immediately=False,
            detail=safe_detail,
        )
    return FailureDecision(
        kind=FailureKind.UNKNOWN,
        retryable=False,
        fallback_eligible=True,
        open_circuit_immediately=False,
        detail=safe_detail,
    )


@dataclass
class ProviderHealth:
    """Local-only operational health and circuit-breaker state for one provider:model."""

    spec: str
    failure_threshold: int = 3
    cooldown_s: float = 30.0
    state: CircuitState = "closed"
    consecutive_failures: int = 0
    opened_at: float | None = None
    requests: int = 0
    successes: int = 0
    failures: int = 0
    last_error_kind: str = ""
    ema_latency_ms: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0

    def allow_request(self, now: float) -> bool:
        if self.state == "closed":
            return True
        if self.state == "open":
            if self.opened_at is not None and (now - self.opened_at) >= self.cooldown_s:
                self.state = "half_open"
                return True
            return False
        return True  # half_open permits a controlled recovery probe

    def record_success(
        self,
        latency_ms: float,
        *,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        cost_usd: float | None = None,
    ) -> None:
        self.requests += 1
        self.successes += 1
        self.consecutive_failures = 0
        self.last_error_kind = ""
        self.state = "closed"
        self.opened_at = None
        if self.ema_latency_ms is None:
            self.ema_latency_ms = latency_ms
        else:
            self.ema_latency_ms = 0.3 * latency_ms + 0.7 * self.ema_latency_ms
        self.input_tokens += max(0, int(input_tokens or 0))
        self.output_tokens += max(0, int(output_tokens or 0))
        if cost_usd is not None:
            self.estimated_cost_usd = round(self.estimated_cost_usd + cost_usd, 8)

    def record_failure(self, now: float, decision: FailureDecision, latency_ms: float = 0.0) -> None:
        self.requests += 1
        self.failures += 1
        self.consecutive_failures += 1
        self.last_error_kind = decision.kind.value
        if latency_ms > 0 and self.ema_latency_ms is None:
            self.ema_latency_ms = latency_ms
        if decision.open_circuit_immediately or self.state == "half_open":
            self.state = "open"
            self.opened_at = now
        elif self.consecutive_failures >= self.failure_threshold:
            self.state = "open"
            self.opened_at = now

    @property
    def success_rate(self) -> float:
        return (self.successes / self.requests) if self.requests > 0 else 1.0

    def snapshot(self) -> dict[str, Any]:
        return {
            "spec": self.spec,
            "state": self.state,
            "requests": self.requests,
            "successes": self.successes,
            "failures": self.failures,
            "success_rate": round(self.success_rate, 3),
            "last_error_kind": self.last_error_kind,
            "ema_latency_ms": round(self.ema_latency_ms, 1) if self.ema_latency_ms is not None else None,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "estimated_cost_usd": self.estimated_cost_usd,
        }


@dataclass(frozen=True)
class FallbackAttempt:
    spec: str
    attempt_num: int
    ok: bool
    error_kind: str = ""
    status: int | None = None
    elapsed_ms: float = 0.0
    diagnostic: str = ""


@dataclass(frozen=True)
class FallbackResult:
    ok: bool
    text: str
    provider_spec: str
    vendor: str
    model: str
    fallback_used: bool
    fallback_notice: str
    error_code: str
    diagnostic: str
    attempts: tuple[FallbackAttempt, ...] = ()
    partial_text: str = ""
    unapproved_providers: tuple[str, ...] = ()
    blocked_paid_providers: tuple[str, ...] = ()
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_cost_usd: float | None = None


def _stream_phase(provider: Provider | None, elapsed_ms: float) -> str:
    timing: StreamTiming | None = getattr(provider, "timing", None)
    if timing is None:
        return f"phase=unknown elapsed_ms={elapsed_ms:.1f}"
    if getattr(timing, "done_at", None) is not None:
        phase = "done"
    elif getattr(timing, "first_token_at", None) is not None:
        phase = "streaming"
    elif getattr(timing, "headers_at", None) is not None:
        phase = "after_headers_no_token"
    else:
        phase = "before_headers"
    return f"phase={phase} elapsed_ms={elapsed_ms:.1f}"


class FallbackCoordinator:
    """Capability- and consent-aware model fallback coordinator with circuit breakers."""

    def __init__(
        self,
        primary_spec: str,
        fallback_specs: Sequence[str] = (),
        cfg: Config | None = None,
        *,
        provider_factory: Callable[[str, Config], Provider] = get_provider,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: random.Random | None = None,
        failure_threshold: int = 3,
        cooldown_s: float = 30.0,
        base_backoff_s: float = 0.25,
        max_backoff_s: float = 2.0,
        max_total_deadline_s: float = 45.0,
        free_tier_only: bool = True,
    ) -> None:
        self.primary_spec = primary_spec.strip()
        seen: list[str] = []
        for raw in [self.primary_spec, *fallback_specs]:
            s = (raw or "").strip()
            if s and s not in seen:
                seen.append(s)
        self.chain: tuple[str, ...] = tuple(seen)
        self.cfg = cfg or Config()
        self._factory = provider_factory
        self._clock = clock
        self._sleeper = sleeper
        self._rng = rng or random.Random()
        self._failure_threshold = max(1, int(failure_threshold))
        self._cooldown_s = max(1.0, float(cooldown_s))
        self._base_backoff_s = max(0.0, float(base_backoff_s))
        self._max_backoff_s = max(0.0, float(max_backoff_s))
        self.max_total_deadline_s = max(0.5, float(max_total_deadline_s))
        self.free_tier_only = bool(free_tier_only)
        self._health: dict[str, ProviderHealth] = {}
        self._providers: dict[str, Provider] = {}

    def health(self, spec: str) -> ProviderHealth:
        h = self._health.get(spec)
        if h is None:
            h = ProviderHealth(
                spec=spec,
                failure_threshold=self._failure_threshold,
                cooldown_s=self._cooldown_s,
            )
            self._health[spec] = h
        return h

    def register_provider(self, spec: str, provider: Provider) -> None:
        """Register a prebuilt (or mocked) provider instance for `spec`."""
        self._providers[spec] = provider

    def health_snapshot(self) -> list[dict[str, Any]]:
        return [self.health(s).snapshot() for s in self.chain]

    def _egress_allowed(self, spec: str) -> bool:
        """Require explicit consent for ALL non-primary remote providers (text and vision)."""
        if spec == self.primary_spec:
            return True
        if egress.is_local("provider", spec, self.cfg):
            return True
        try:
            egress.check("provider", spec, self.cfg)
            return True
        except ValueError:
            return False

    def _free_tier_allowed(self, spec: str, caps: ModelCapabilities, *, is_local: bool) -> bool:
        """Enforce free-tier-only on ALL candidates including `primary_spec`."""
        if not self.free_tier_only:
            return True
        if is_local:
            return True
        vendor, _ = split_spec(spec)
        if vendor == "fake":
            return caps.tier != "paid"
        if vendor not in APPROVED_FREE_TIER_LLM_VENDORS:
            return False
        if caps.tier == "paid":
            return False
        return caps.tier == "free"

    def _get_or_build(self, spec: str) -> Provider:
        if spec in self._providers:
            return self._providers[spec]
        p = self._factory(spec, self.cfg)
        self._providers[spec] = p
        return p

    def _rank_candidates(
        self,
        required: set[str],
    ) -> tuple[list[tuple[str, ModelCapabilities]], list[FallbackAttempt]]:
        now = self._clock()
        eligible: list[tuple[tuple[int, float, float, float], str, ModelCapabilities]] = []
        skipped: list[FallbackAttempt] = []
        for idx, spec in enumerate(self.chain):
            existing = self._providers.get(spec)
            local = egress.is_local("provider", spec, self.cfg)
            caps = capabilities_for(spec, existing, is_local=local)
            if not caps.supports(required):
                skipped.append(FallbackAttempt(spec=spec, attempt_num=0, ok=False, error_kind="capability_mismatch"))
                continue
            if not self._free_tier_allowed(spec, caps, is_local=local):
                skipped.append(FallbackAttempt(spec=spec, attempt_num=0, ok=False, error_kind="paid_tier_blocked"))
                continue
            if not self._egress_allowed(spec):
                skipped.append(FallbackAttempt(spec=spec, attempt_num=0, ok=False, error_kind="egress_denied"))
                continue
            h = self.health(spec)
            if not h.allow_request(now):
                skipped.append(FallbackAttempt(spec=spec, attempt_num=0, ok=False, error_kind="circuit_open"))
                continue
            # Keep primary first when healthy/closed; break ties among fallbacks by
            # reliability, measured latency, and known output cost.
            is_primary_penalty = 0 if (idx == 0 and h.state in ("closed", "half_open")) else 1
            reliability_penalty = 1.0 - h.success_rate
            latency_ms = h.ema_latency_ms if h.ema_latency_ms is not None else 5_000.0
            cost = caps.cost_output_per_1m_usd if caps.cost_output_per_1m_usd is not None else 10.0
            score = (is_primary_penalty, round(reliability_penalty, 2), idx, latency_ms + cost * 100.0)
            eligible.append((score, spec, caps))
        eligible.sort(key=lambda item: item[0])
        return [(spec, caps) for _, spec, caps in eligible], skipped

    def _backoff_s(self, attempt_idx: int, retry_after_s: float | None, remaining_s: float) -> float:
        if retry_after_s is not None:
            delay = retry_after_s
        else:
            raw = self._base_backoff_s * (2**attempt_idx)
            jitter = self._rng.uniform(0.0, min(0.15, raw * 0.25)) if raw > 0 else 0.0
            delay = min(self._max_backoff_s, raw + jitter)
        return max(0.0, min(delay, max(0.0, remaining_s - 0.05)))

    async def generate(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        max_tokens: int = 360,
        required: set[str] | None = None,
        timeout_s: float | None = None,
        on_delta: Callable[[str], Awaitable[None] | None] | None = None,
    ) -> FallbackResult:
        """Run one pure inference request across ranked eligible providers."""
        has_images = bool(images)
        req_caps = set(required or {"text", "streaming"})
        if has_images:
            req_caps.add("vision")

        deadline = self._clock() + min(self.max_total_deadline_s, timeout_s or self.max_total_deadline_s)
        candidates, skipped = self._rank_candidates(req_caps)
        attempts: list[FallbackAttempt] = list(skipped)
        blocked_egress = tuple(dict.fromkeys(a.spec for a in skipped if a.error_kind == "egress_denied"))
        blocked_paid = tuple(dict.fromkeys(a.spec for a in skipped if a.error_kind == "paid_tier_blocked"))
        skip_notices = [
            msg
            for msg in (
                format_egress_approval_notice(blocked_egress),
                format_paid_tier_notice(blocked_paid),
            )
            if msg
        ]
        skip_notice_text = " ".join(skip_notices)

        if not candidates:
            if blocked_egress:
                err_code = "egress_denied"
            elif blocked_paid:
                err_code = "paid_tier_blocked"
            else:
                err_code = "no_eligible_provider"
            return FallbackResult(
                ok=False,
                text="",
                provider_spec="",
                vendor="",
                model="",
                fallback_used=False,
                fallback_notice=skip_notice_text,
                error_code=err_code,
                diagnostic=f"eligible=0 skipped={len(skipped)}",
                attempts=tuple(attempts),
                unapproved_providers=blocked_egress,
                blocked_paid_providers=blocked_paid,
            )

        last_error_code = "no_eligible_provider"
        last_diag = ""
        primary_failed_reason = ""

        for spec, caps in candidates:
            remaining = deadline - self._clock()
            if remaining <= 0.05:
                last_error_code = "timeout"
                last_diag = "deadline_exhausted"
                break

            try:
                provider = self._get_or_build(spec)
            except Exception as exc:
                dec = classify_failure(exc)
                self.health(spec).record_failure(self._clock(), dec)
                attempts.append(FallbackAttempt(spec=spec, attempt_num=1, ok=False, error_kind=dec.kind.value))
                last_error_code = dec.kind.value
                if spec == self.primary_spec:
                    primary_failed_reason = dec.kind.value
                continue

            # Double-check runtime instance image support before sending any frame.
            actual_caps = capabilities_for(spec, provider, is_local=egress.is_local("provider", spec, self.cfg))
            if has_images and not actual_caps.supports({"vision"}):
                self.health(spec).last_error_kind = FailureKind.CAPABILITY_MISMATCH.value
                attempts.append(FallbackAttempt(spec=spec, attempt_num=0, ok=False, error_kind="capability_mismatch"))
                last_error_code = "capability_mismatch"
                if spec == self.primary_spec:
                    primary_failed_reason = "capability_mismatch"
                continue

            max_attempts = 1 + max(0, min(caps.max_retries, 2))
            for retry_idx in range(max_attempts):
                remaining = deadline - self._clock()
                if remaining <= 0.05:
                    last_error_code = "timeout"
                    last_diag = "deadline_exhausted"
                    break

                per_call_timeout = min(caps.timeout_s, timeout_s or caps.timeout_s, remaining)
                started = self._clock()
                chunks: list[str] = []
                try:
                    async with asyncio.timeout(per_call_timeout):
                        async for delta in provider.stream(messages, images=images, max_tokens=max_tokens):
                            if delta:
                                chunks.append(delta)
                                if on_delta is not None:
                                    cb_res = on_delta(delta)
                                    if asyncio.iscoroutine(cb_res):
                                        await cb_res
                    reply = "".join(chunks).strip()
                    elapsed_ms = (self._clock() - started) * 1000.0
                    diag = _stream_phase(provider, elapsed_ms)
                    if not reply:
                        dec = FailureDecision(
                            kind=FailureKind.MALFORMED_RESPONSE,
                            retryable=False,
                            fallback_eligible=True,
                            open_circuit_immediately=False,
                            detail="empty response",
                        )
                        self.health(spec).record_failure(self._clock(), dec, elapsed_ms)
                        attempts.append(
                            FallbackAttempt(
                                spec=spec,
                                attempt_num=retry_idx + 1,
                                ok=False,
                                error_kind="empty_response",
                                elapsed_ms=round(elapsed_ms, 1),
                                diagnostic=diag,
                            )
                        )
                        last_error_code = "empty_response"
                        last_diag = diag
                        if spec == self.primary_spec:
                            primary_failed_reason = "empty_response"
                        break

                    timing = getattr(provider, "timing", None)
                    in_tok = getattr(timing, "input_tokens", None)
                    out_tok = getattr(timing, "output_tokens", None)
                    cost = actual_caps.estimate_cost(in_tok, out_tok)
                    self.health(spec).record_success(
                        elapsed_ms,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        cost_usd=cost,
                    )
                    attempts.append(
                        FallbackAttempt(
                            spec=spec,
                            attempt_num=retry_idx + 1,
                            ok=True,
                            elapsed_ms=round(elapsed_ms, 1),
                            diagnostic=diag,
                        )
                    )
                    fallback_used = spec != self.primary_spec
                    vendor, model = split_spec(spec)
                    notice_parts: list[str] = []
                    if fallback_used:
                        notice_parts.append(
                            f"[Fallback: {self.primary_spec} failed ({primary_failed_reason or 'unavailable'}); "
                            f"answered by {spec}.]"
                        )
                    if skip_notice_text:
                        notice_parts.append(skip_notice_text)
                    return FallbackResult(
                        ok=True,
                        text=reply,
                        provider_spec=spec,
                        vendor=vendor,
                        model=model,
                        fallback_used=fallback_used,
                        fallback_notice=" ".join(notice_parts),
                        error_code="",
                        diagnostic=diag,
                        attempts=tuple(attempts),
                        unapproved_providers=blocked_egress,
                        blocked_paid_providers=blocked_paid,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        estimated_cost_usd=cost,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    elapsed_ms = (self._clock() - started) * 1000.0
                    yielded_any = bool("".join(chunks).strip())
                    secret = getattr(provider, "_key", None)
                    dec = classify_failure(exc, yielded_any=yielded_any, secret=secret)
                    diag = _stream_phase(provider, elapsed_ms)
                    self.health(spec).record_failure(self._clock(), dec, elapsed_ms)
                    err_label = f"http_{dec.status}" if dec.status is not None else dec.kind.value
                    attempts.append(
                        FallbackAttempt(
                            spec=spec,
                            attempt_num=retry_idx + 1,
                            ok=False,
                            error_kind=err_label,
                            status=dec.status,
                            elapsed_ms=round(elapsed_ms, 1),
                            diagnostic=diag,
                        )
                    )
                    last_error_code = err_label
                    last_diag = diag
                    if spec == self.primary_spec:
                        primary_failed_reason = err_label

                    # Never replay/switch after emitting partial output (no duplicate responses).
                    if dec.kind == FailureKind.INTERRUPTED_STREAM:
                        return FallbackResult(
                            ok=False,
                            text="",
                            provider_spec=spec,
                            vendor=caps.vendor,
                            model=caps.model,
                            fallback_used=spec != self.primary_spec,
                            fallback_notice="",
                            error_code="interrupted_stream",
                            diagnostic=diag,
                            attempts=tuple(attempts),
                            partial_text="".join(chunks).strip(),
                        )
                    if dec.retryable and (retry_idx + 1) < max_attempts:
                        delay = self._backoff_s(retry_idx, dec.retry_after_s, deadline - self._clock())
                        if delay > 0:
                            await self._sleeper(delay)
                        continue
                    if not dec.fallback_eligible:
                        return FallbackResult(
                            ok=False,
                            text="",
                            provider_spec=spec,
                            vendor=caps.vendor,
                            model=caps.model,
                            fallback_used=spec != self.primary_spec,
                            fallback_notice="",
                            error_code=err_label,
                            diagnostic=diag,
                            attempts=tuple(attempts),
                        )
                    break

        return FallbackResult(
            ok=False,
            text="",
            provider_spec="",
            vendor="",
            model="",
            fallback_used=False,
            fallback_notice=skip_notice_text,
            error_code=last_error_code,
            diagnostic=last_diag,
            attempts=tuple(attempts),
            unapproved_providers=blocked_egress,
            blocked_paid_providers=blocked_paid,
        )
