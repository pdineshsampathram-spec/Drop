"""Core typed contracts for DROP's unified automation layer.

Reuses Freefall's four execution modes (`dry-run`, `guide`, `background`,
`drive`) and existing `WireGate`/`SafetyGate` authorization boundaries rather
than creating a second independent safety bypass.
"""

from __future__ import annotations

import asyncio
import math
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Protocol, runtime_checkable

from ..types import ToolSpec as LegacyToolSpec

SafetyLevel = Literal["read_only", "reversible", "confirm_required", "sensitive_irreversible"]
ExecutionMode = Literal["dry-run", "guide", "background", "drive"]
ParamKind = Literal["str", "int", "float", "bool", "list", "dict"]
ActionStatus = Literal[
    "succeeded",
    "dry_run_preview",
    "denied",
    "refused",
    "awaiting_approval",
    "cancelled",
    "timed_out",
    "failed",
    "verification_failed",
    "not_available",
    "clarification_required",
]
ErrorPhase = Literal["lookup", "validation", "authorization", "execution", "verification"]

ALL_MODES: frozenset[ExecutionMode] = frozenset({"dry-run", "guide", "background", "drive"})
_TOOL_ID_RE = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z0-9_]+)+$")
_PARAM_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_SECRET_KEY_RE = re.compile(r"api[_-]?key|token|secret|password|authorization|credential", re.I)


class CancellationError(Exception):
    """Raised when an operation observes a cancelled `CancellationToken`."""

    def __init__(self, reason: str = "cancelled") -> None:
        super().__init__(reason)
        self.reason = reason


class CancellationToken:
    """Thread- and asyncio-safe cooperative cancellation token with hierarchy."""

    def __init__(self, *, parent: CancellationToken | None = None) -> None:
        self._lock = threading.Lock()
        self._cancelled = False
        self._reason = ""
        self._callbacks: list[Callable[[str], None]] = []
        self._children: list[CancellationToken] = []
        self._events: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []
        if parent is not None:
            parent._attach_child(self)

    def _attach_child(self, child: CancellationToken) -> None:
        with self._lock:
            if self._cancelled:
                reason = self._reason
                already = True
            else:
                self._children.append(child)
                reason = ""
                already = False
        if already:
            child.cancel(reason)

    @property
    def is_cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    @property
    def reason(self) -> str:
        with self._lock:
            return self._reason

    def check(self) -> None:
        with self._lock:
            if self._cancelled:
                raise CancellationError(self._reason or "cancelled")

    def on_cancel(self, callback: Callable[[str], None]) -> None:
        with self._lock:
            if self._cancelled:
                reason = self._reason
                run_now = True
            else:
                self._callbacks.append(callback)
                reason = ""
                run_now = False
        if run_now:
            callback(reason)

    def cancel(self, reason: str = "cancelled") -> bool:
        with self._lock:
            if self._cancelled:
                return False
            self._cancelled = True
            self._reason = (reason or "cancelled").strip() or "cancelled"
            callbacks = list(self._callbacks)
            self._callbacks.clear()
            children = list(self._children)
            self._children.clear()
            events = list(self._events)
            self._events.clear()
            msg = self._reason
        for cb in callbacks:
            try:
                cb(msg)
            except Exception:
                pass
        for loop, ev in events:
            try:
                loop.call_soon_threadsafe(ev.set)
            except RuntimeError:
                pass
        for child in children:
            child.cancel(msg)
        return True

    async def wait(self) -> str:
        if self.is_cancelled:
            return self.reason
        loop = asyncio.get_running_loop()
        ev = asyncio.Event()
        with self._lock:
            if self._cancelled:
                return self._reason
            self._events.append((loop, ev))
        await ev.wait()
        return self.reason


@dataclass(frozen=True)
class ParamSpec:
    """Declarative validation schema for one tool parameter."""

    name: str
    kind: ParamKind
    description: str = ""
    required: bool = True
    default: Any = None
    min_value: float | None = None
    max_value: float | None = None
    max_len: int | None = None
    choices: tuple[Any, ...] | None = None

    def __post_init__(self) -> None:
        if not _PARAM_NAME_RE.fullmatch(self.name):
            raise ValueError(f"invalid parameter name: {self.name!r}")
        if self.min_value is not None and self.max_value is not None and self.min_value > self.max_value:
            raise ValueError(f"min_value > max_value for {self.name!r}")
        if self.max_len is not None and self.max_len < 0:
            raise ValueError(f"max_len must be >= 0 for {self.name!r}")

    def to_json_schema(self) -> dict[str, Any]:
        type_map = {
            "str": "string",
            "int": "integer",
            "float": "number",
            "bool": "boolean",
            "list": "array",
            "dict": "object",
        }
        schema: dict[str, Any] = {"type": type_map[self.kind]}
        if self.description:
            schema["description"] = self.description
        if self.choices is not None:
            schema["enum"] = list(self.choices)
        if self.min_value is not None:
            schema["minimum"] = self.min_value
        if self.max_value is not None:
            schema["maximum"] = self.max_value
        if self.max_len is not None:
            schema["maxLength" if self.kind == "str" else "maxItems"] = self.max_len
        return schema


@dataclass(frozen=True)
class ToolSpec:
    """Immutable specification of one registered automation tool."""

    tool_id: str
    description: str
    params: tuple[ParamSpec, ...] = ()
    safety: SafetyLevel = "read_only"
    allowed_modes: frozenset[ExecutionMode] = ALL_MODES
    requires_permissions: tuple[str, ...] = ()
    supports_dry_run: bool = True
    default_timeout_s: float = 10.0
    requires_verification: bool = False
    allow_in_voice_only: bool = False

    def __post_init__(self) -> None:
        if not _TOOL_ID_RE.fullmatch(self.tool_id):
            raise ValueError(f"invalid stable tool_id (expected domain.action): {self.tool_id!r}")
        if not self.description or not self.description.strip():
            raise ValueError(f"tool {self.tool_id!r} requires a non-empty description")
        if self.default_timeout_s <= 0 or not math.isfinite(self.default_timeout_s):
            raise ValueError(f"tool {self.tool_id!r} default_timeout_s must be finite and > 0")
        names = [p.name for p in self.params]
        if len(names) != len(set(names)):
            raise ValueError(f"tool {self.tool_id!r} has duplicate parameter names")
        if not self.allowed_modes or not self.allowed_modes.issubset(ALL_MODES):
            raise ValueError(f"tool {self.tool_id!r} has invalid allowed_modes: {self.allowed_modes!r}")

    def json_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {p.name: p.to_json_schema() for p in self.params},
            "required": [p.name for p in self.params if p.required],
        }

    def to_types_tool_spec(self) -> LegacyToolSpec:
        """Bridge cleanly to existing `freefall.types.ToolSpec`."""
        return LegacyToolSpec(
            name=self.tool_id,
            description=self.description,
            parameters=self.json_schema(),
        )


def _check_value_type(kind: ParamKind, val: Any) -> bool:
    if kind == "bool":
        return isinstance(val, bool)
    if kind == "int":
        return isinstance(val, int) and not isinstance(val, bool)
    if kind == "float":
        return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))
    if kind == "str":
        return isinstance(val, str)
    if kind == "list":
        return isinstance(val, list)
    if kind == "dict":
        return isinstance(val, dict)
    return False


def validate_arguments(spec: ToolSpec, arguments: dict[str, Any]) -> tuple[dict[str, Any], ActionError | None]:
    """Validate and normalize arguments strictly against `spec.params`."""
    if not isinstance(arguments, dict):
        return {}, ActionError(
            code="invalid_arguments",
            message="arguments must be a dictionary",
            phase="validation",
        )
    by_name = {p.name: p for p in spec.params}
    unknown = sorted(set(arguments) - set(by_name))
    if unknown:
        return {}, ActionError(
            code="unknown_argument",
            message=f"unknown argument(s) for {spec.tool_id}: {', '.join(unknown)}",
            phase="validation",
        )
    normalized: dict[str, Any] = {}
    for p in spec.params:
        if p.name not in arguments:
            if p.required:
                return {}, ActionError(
                    code="missing_argument",
                    message=f"missing required argument '{p.name}' for {spec.tool_id}",
                    phase="validation",
                )
            normalized[p.name] = p.default
            continue
        val = arguments[p.name]
        if not _check_value_type(p.kind, val):
            return {}, ActionError(
                code="invalid_argument_type",
                message=f"argument '{p.name}' must be {p.kind}",
                phase="validation",
            )
        if p.kind in ("int", "float"):
            if p.min_value is not None and val < p.min_value:
                return {}, ActionError(
                    code="argument_out_of_range",
                    message=f"argument '{p.name}' must be >= {p.min_value}",
                    phase="validation",
                )
            if p.max_value is not None and val > p.max_value:
                return {}, ActionError(
                    code="argument_out_of_range",
                    message=f"argument '{p.name}' must be <= {p.max_value}",
                    phase="validation",
                )
        if p.kind in ("str", "list", "dict") and p.max_len is not None and len(val) > p.max_len:
            return {}, ActionError(
                code="argument_too_long",
                message=f"argument '{p.name}' exceeds max_len {p.max_len}",
                phase="validation",
            )
        if p.choices is not None and val not in p.choices:
            return {}, ActionError(
                code="invalid_argument_choice",
                message=f"argument '{p.name}' must be one of {list(p.choices)!r}",
                phase="validation",
            )
        if p.kind == "str" and "\x00" in val:
            return {}, ActionError(
                code="invalid_argument_value",
                message=f"argument '{p.name}' must not contain NUL bytes",
                phase="validation",
            )
        normalized[p.name] = val
    return normalized, None


def sanitize_metadata(data: dict[str, Any] | None) -> dict[str, Any]:
    """Return a copy omitting keys that look like credentials or secrets."""
    if not isinstance(data, dict):
        return {}
    out: dict[str, Any] = {}
    for k, v in data.items():
        if _SECRET_KEY_RE.search(str(k)):
            out[str(k)] = "[REDACTED]"
        elif isinstance(v, dict):
            out[str(k)] = sanitize_metadata(v)
        else:
            out[str(k)] = v
    return out


@dataclass(frozen=True)
class AuthorizationContext:
    """Caller authorization snapshot passed to the registry and existing gates."""

    mode: ExecutionMode = "dry-run"
    dry_run: bool = True
    drive_consent: bool = False
    confirmations_enabled: bool = True
    voice_only: bool = False
    approved_by_user: bool = False
    authorization_id: str = ""
    expires_at: float | None = None
    permissions: frozenset[str] = frozenset()
    source: str = "session"

    def is_expired(self, *, now: float | None = None) -> bool:
        if self.expires_at is None:
            return False
        return (time.monotonic() if now is None else now) > self.expires_at


@dataclass(frozen=True)
class ActionRequest:
    """Validated, traceable action request."""

    tool_id: str
    arguments: dict[str, Any] = field(default_factory=dict)
    task_id: int | None = None
    request_id: str = field(default_factory=lambda: f"act_{uuid.uuid4().hex[:12]}")
    auth: AuthorizationContext = field(default_factory=AuthorizationContext)
    timeout_s: float | None = None
    expected_state: dict[str, Any] | None = None


@dataclass(frozen=True)
class ActionError:
    """Structured non-swallowed failure descriptor."""

    code: str
    message: str
    phase: ErrorPhase
    retryable: bool = False


@dataclass(frozen=True)
class VerificationResult:
    """Structured outcome of a post-action `Verifier`."""

    ok: bool
    code: str
    message: str = ""
    observed: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ActionResult:
    """Structured result emitted by `ToolRegistry.dispatch()`."""

    request_id: str
    tool_id: str
    task_id: int | None
    status: ActionStatus
    output: dict[str, Any] = field(default_factory=dict)
    preview: str = ""
    error: ActionError | None = None
    verification: VerificationResult | None = None
    elapsed_ms: float = 0.0
    dry_run: bool = False

    @property
    def ok(self) -> bool:
        return self.status in ("succeeded", "dry_run_preview")

    @property
    def is_refused(self) -> bool:
        return self.status in ("denied", "refused")


@runtime_checkable
class Verifier(Protocol):
    """Post-action state verifier contract."""

    async def verify(
        self,
        request: ActionRequest,
        raw_output: dict[str, Any],
        token: CancellationToken,
    ) -> VerificationResult: ...


@dataclass(frozen=True)
class AuthorizationDecision:
    allowed: bool
    status: Literal["allow", "denied", "awaiting_approval"] = "allow"
    code: str = "allowed"
    message: str = ""


@runtime_checkable
class AuthorizationAdapter(Protocol):
    """Delegates tool authorization to existing Freefall safety boundaries."""

    async def authorize(
        self,
        spec: ToolSpec,
        request: ActionRequest,
    ) -> AuthorizationDecision: ...


GateHook = Callable[[ToolSpec, ActionRequest], Any]


class ModePolicyAuthorizer:
    """Default adapter enforcing Freefall's four modes and delegating to an optional gate hook.

    Does NOT bypass `WireGate` or `SafetyGate`: callers in live sessions pass
    `gate_hook` wrapping the existing session gate/confirmation path.
    """

    def __init__(self, *, gate_hook: GateHook | None = None) -> None:
        self._gate_hook = gate_hook

    async def authorize(self, spec: ToolSpec, request: ActionRequest) -> AuthorizationDecision:
        auth = request.auth
        if auth.mode not in ALL_MODES:
            return AuthorizationDecision(False, "denied", "invalid_mode", f"unknown execution mode {auth.mode!r}")
        if auth.voice_only and not spec.allow_in_voice_only:
            return AuthorizationDecision(False, "denied", "voice_only_refused", "disabled in voice-only mode")
        if auth.mode not in spec.allowed_modes:
            return AuthorizationDecision(
                False, "denied", "mode_not_allowed", f"{spec.tool_id} is not allowed in {auth.mode} mode"
            )
        if auth.mode == "guide" and spec.safety != "read_only":
            return AuthorizationDecision(
                False, "denied", "guide_read_only", f"guide mode forbids mutating tool {spec.tool_id}"
            )
        if auth.mode == "drive" and spec.safety != "read_only" and not auth.drive_consent:
            return AuthorizationDecision(
                False, "denied", "drive_consent_required", "drive mode requires explicit user consent"
            )
        if auth.is_expired():
            return AuthorizationDecision(False, "denied", "authorization_expired", "authorization context has expired")
        # In dry-run mode we allow preview generation without granting execution permissions.
        is_dry = auth.mode == "dry-run" or auth.dry_run
        if not is_dry:
            missing_perms = [p for p in spec.requires_permissions if p not in auth.permissions]
            if missing_perms:
                return AuthorizationDecision(
                    False,
                    "denied",
                    "permission_missing",
                    f"missing required permission(s): {', '.join(missing_perms)}",
                )
            if spec.safety == "sensitive_irreversible" and not auth.approved_by_user:
                return AuthorizationDecision(
                    False,
                    "awaiting_approval",
                    "explicit_approval_required",
                    f"{spec.tool_id} requires explicit user approval",
                )
            if spec.safety == "confirm_required" and auth.confirmations_enabled and not auth.approved_by_user:
                return AuthorizationDecision(
                    False,
                    "awaiting_approval",
                    "confirmation_required",
                    f"{spec.tool_id} requires confirmation before execution",
                )
        if self._gate_hook is not None:
            decision = self._gate_hook(spec, request)
            if asyncio.iscoroutine(decision):
                decision = await decision
            if isinstance(decision, AuthorizationDecision):
                return decision
            if isinstance(decision, tuple) and len(decision) == 2 and isinstance(decision[0], bool):
                ok, reason = decision
                return AuthorizationDecision(
                    ok,
                    "allow" if ok else "denied",
                    "allowed" if ok else (str(reason) or "gate_denied"),
                    "" if ok else str(reason),
                )
            if not isinstance(decision, bool):
                return AuthorizationDecision(
                    False, "denied", "gate_invalid_response", "authorization hook returned invalid decision"
                )
            if not decision:
                return AuthorizationDecision(False, "denied", "gate_denied", "blocked by existing safety gate")
        return AuthorizationDecision(True, "allow", "allowed", "")
