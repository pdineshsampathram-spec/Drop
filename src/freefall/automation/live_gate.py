"""Narrowly scoped, default-disabled one-use authorization gate for live window tests (M2.8).

Security invariants:
- Disabled by default (`enabled=False`, empty allowlists, zero active tokens).
- Never activated in production `Session` and never weakens `PlannerBridge`'s dry-run lock.
- Tokens are bound to ONE exact `(bundle_id, window_id, pid, operation)` tuple,
  expire rapidly (default 30 s, max 120 s), and are atomically consumed on single use.
- Minimize and restore NEVER share an approval token.
- Refuses DROP companion overlays, `MenuBarAgent`, desktop surfaces, menus,
  system helpers, unknown surfaces, and unavailable AX placeholders.
- Permits ONLY `window.minimize` and `window.restore` (no bulk/destructive/shell/HID ops).
"""

from __future__ import annotations

import math
import secrets
import threading
import time
from dataclasses import dataclass
from typing import Callable

from .contracts import CancellationToken
from .tools.backends import WindowInfo
from .tools.window_classify import DROP_COMPANION_BUNDLE_IDS

PERMITTED_LIVE_OPERATIONS: frozenset[str] = frozenset({"window.minimize", "window.restore"})
_DISALLOWED_LIVE_BUNDLE_IDS: frozenset[str] = DROP_COMPANION_BUNDLE_IDS | frozenset(
    {
        "com.apple.menubaragent",
        "com.apple.systemuiserver",
        "com.apple.controlcenter",
        "com.apple.dock",
        "com.apple.loginwindow",
        "com.apple.windowserver",
    }
)
_DISALLOWED_LIVE_CATEGORIES: frozenset[str] = frozenset({"menu", "desktop_surface", "helper_system", "unknown"})
_MAX_TTL_S = 120.0
_DEFAULT_TTL_S = 30.0


@dataclass(frozen=True)
class LiveAuthorizationToken:
    """Immutable snapshot of a one-use authorization token bound to a single target and operation."""

    token_id: str
    bundle_id: str
    window_id: str
    pid: int
    operation: str
    issued_at: float
    expires_at: float
    native_window_id: str = ""
    identity_source: str = ""


class _TokenState:
    __slots__ = ("token", "consumed", "cancelled")

    def __init__(self, token: LiveAuthorizationToken) -> None:
        self.token = token
        self.consumed = False
        self.cancelled = False


class LiveInteractionGate:
    """Fail-closed allowlist + single-use token gate for supervised live window operations."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        allowed_bundle_ids: frozenset[str] = frozenset(),
        allowed_window_ids: frozenset[str] = frozenset(),
        allowed_operations: frozenset[str] = frozenset(),
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.enabled = bool(enabled)
        self.allowed_bundle_ids = frozenset(b.strip() for b in allowed_bundle_ids if b and b.strip())
        self.allowed_window_ids = frozenset(w.strip() for w in allowed_window_ids if w and w.strip())
        # Never allow operations outside the hard M2.8 safe subset even if misconfigured.
        self.allowed_operations = frozenset(
            op.strip() for op in allowed_operations if op and op.strip() in PERMITTED_LIVE_OPERATIONS
        )
        self._clock = clock
        self._lock = threading.Lock()
        self._tokens: dict[str, _TokenState] = {}

    def active_token_count(self) -> int:
        now = self._clock()
        with self._lock:
            return sum(
                1 for st in self._tokens.values() if not st.consumed and not st.cancelled and now < st.token.expires_at
            )

    def issue_token(
        self,
        *,
        bundle_id: str,
        window_id: str,
        pid: int,
        operation: str,
        native_window_id: str = "",
        identity_source: str = "",
        ttl_s: float = _DEFAULT_TTL_S,
    ) -> tuple[LiveAuthorizationToken | None, str]:
        """Issue one short-lived token bound to an exact target and single operation."""
        if not self.enabled:
            return None, "live_gate_disabled"
        bid = (bundle_id or "").strip()
        wid = (window_id or "").strip()
        op = (operation or "").strip()
        nid = (native_window_id or "").strip()
        isrc = (identity_source or "").strip()
        if isrc == "enumeration_index":
            return None, "enumeration_index_only_rejected"
        if not bid or bid.lower() in {b.lower() for b in _DISALLOWED_LIVE_BUNDLE_IDS}:
            return None, "disallowed_bundle_id"
        if not wid:
            return None, "missing_window_id"
        if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
            return None, "invalid_pid"
        if op not in PERMITTED_LIVE_OPERATIONS:
            return None, "operation_not_permitted"
        if op not in self.allowed_operations:
            return None, "operation_not_allowlisted"
        if bid not in self.allowed_bundle_ids:
            return None, "bundle_not_allowlisted"
        if wid not in self.allowed_window_ids and not (nid and nid in self.allowed_window_ids):
            return None, "window_not_allowlisted"
        if isinstance(ttl_s, bool) or not isinstance(ttl_s, (int, float)) or not math.isfinite(ttl_s) or ttl_s <= 0:
            return None, "invalid_ttl"
        clamped_ttl = min(float(ttl_s), _MAX_TTL_S)
        now = self._clock()
        tok = LiveAuthorizationToken(
            token_id=secrets.token_hex(16),
            bundle_id=bid,
            window_id=wid,
            pid=pid,
            operation=op,
            issued_at=now,
            expires_at=now + clamped_ttl,
            native_window_id=nid,
            identity_source=isrc,
        )
        with self._lock:
            self._tokens[tok.token_id] = _TokenState(tok)
        return tok, "issued"

    def revoke(self, token_id: str) -> bool:
        with self._lock:
            st = self._tokens.get(token_id)
            if st is None or st.cancelled:
                return False
            st.cancelled = True
            return True

    def revoke_all(self) -> int:
        count = 0
        with self._lock:
            for st in self._tokens.values():
                if not st.cancelled and not st.consumed:
                    st.cancelled = True
                    count += 1
        return count

    def validate_target_surface(self, win: WindowInfo, *, operation: str = "") -> tuple[bool, str]:
        """Reject unavailable, system, overlay, menu, desktop, unknown, and full-screen minimize targets."""
        if not win.ax_available:
            return False, "ax_unavailable"
        if not win.bundle_id.strip():
            return False, "missing_bundle_id"
        if win.bundle_id.strip().lower() in {b.lower() for b in _DISALLOWED_LIVE_BUNDLE_IDS}:
            return False, "disallowed_bundle_id"
        if win.surface_category in _DISALLOWED_LIVE_CATEGORIES or win.surface_subtype == "companion_overlay":
            return False, "disallowed_surface_category"
        if win.classification_ambiguous:
            return False, "ambiguous_surface_classification"
        # M2.8.1: refuse minimize when full-screen is confirmed OR cannot be determined (never assume False).
        if operation == "window.minimize":
            if win.fullscreen is True:
                return False, "window_is_fullscreen"
            if win.fullscreen is None:
                return False, "fullscreen_state_unavailable"
        return True, "ok"

    def consume_and_authorize(
        self,
        *,
        token_id: str,
        window: WindowInfo,
        operation: str,
        cancellation_token: CancellationToken | None = None,
    ) -> tuple[bool, str]:
        """Atomically verify target, identity, expiry, and single-use semantics, then consume."""
        if not self.enabled:
            return False, "live_gate_disabled"
        if cancellation_token is not None and cancellation_token.is_cancelled:
            return False, "cancelled"
        op = (operation or "").strip()
        ok_surf, surf_err = self.validate_target_surface(window, operation=op)
        if not ok_surf:
            return False, surf_err
        if op not in PERMITTED_LIVE_OPERATIONS or op not in self.allowed_operations:
            return False, "operation_not_allowlisted"
        if window.identity_ambiguous:
            return False, "ambiguous_window_identity"
        if window.bundle_id not in self.allowed_bundle_ids:
            return False, "bundle_not_allowlisted"
        if window.window_id not in self.allowed_window_ids and not (
            window.native_window_id and window.native_window_id in self.allowed_window_ids
        ):
            return False, "window_not_allowlisted"
        if window.pid is None or window.pid <= 0:
            return False, "invalid_pid"

        now = self._clock()
        with self._lock:
            st = self._tokens.get(token_id)
            if st is None:
                return False, "unknown_token"
            if st.cancelled:
                return False, "token_revoked"
            if st.consumed:
                return False, "token_already_consumed"
            if now >= st.token.expires_at:
                return False, "token_expired"
            if st.token.bundle_id != window.bundle_id:
                return False, "token_bundle_mismatch"
            if st.token.native_window_id:
                if not window.native_window_id or window.native_window_id != st.token.native_window_id:
                    return False, "native_window_id_mismatch"
                if st.token.identity_source and window.identity_source != st.token.identity_source:
                    return False, "native_window_id_mismatch"
            elif st.token.window_id != window.window_id:
                return False, "token_window_mismatch"
            if st.token.pid != window.pid:
                return False, "token_pid_mismatch"
            if st.token.operation != op:
                return False, "token_operation_mismatch"
            # Atomic single-use consumption before execution proceeds.
            st.consumed = True
        return True, "authorized"


__all__ = [
    "LiveAuthorizationToken",
    "LiveInteractionGate",
    "PERMITTED_LIVE_OPERATIONS",
]
