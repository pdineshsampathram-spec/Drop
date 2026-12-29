"""Gated native macOS backend adapters behind M2 `AppBackend`, `WindowAXBackend`, `FinderBackend`.

Safety invariants:
- Disabled by default (`enabled=False`): never imports AppKit/ApplicationServices,
  never invokes macOS APIs, and never triggers TCC permission prompts unless
  the caller explicitly passes `enabled=True`.
- All platform handles (`workspace`, `ax`, `trusted_fn`, `finder_opener`) are
  injectable so offline tests can exercise every native code path safely.
- Uses zero shell commands or `osascript`; clean `terminate()` only (never force quit).
- Never prompts `AXIsProcessTrustedWithOptions` (non-prompting `is_trusted()` only).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from ...safety.validators import DEFAULT_APPROVED_ROOTS, validate_safe_path
from ..contracts import AuthorizationAdapter
from ..registry import ToolRegistry
from ..window_identity import (
    AXWindowCandidate,
    WindowIdentity,
    correlate_ax_windows_with_cg,
    validate_mutation_identity,
)
from .apps import PROTECTED_HIDE_BUNDLE_IDS, PROTECTED_QUIT_BUNDLE_IDS
from .backends import (
    DEFAULT_DISCOVERY_LIMITATION,
    AppIdentity,
    WindowDiscoveryReport,
    WindowInfo,
    format_window_id,
)
from .window_classify import classify_window_surface_detail

_ACTIVATION_POLICIES: dict[int, str] = {
    0: "regular",
    1: "accessory",
    2: "prohibited",
}

# Documented Apple HIServices/AXError.h constants.
_AX_ERROR_NAMES: dict[int, str] = {
    0: "kAXErrorSuccess",
    -25200: "kAXErrorFailure",
    -25201: "kAXErrorIllegalArgument",
    -25202: "kAXErrorInvalidUIElement",
    -25203: "kAXErrorInvalidUIElementObserver",
    -25204: "kAXErrorCannotComplete",
    -25205: "kAXErrorAttributeUnsupported",
    -25206: "kAXErrorActionUnsupported",
    -25207: "kAXErrorNotificationUnsupported",
    -25208: "kAXErrorNotImplemented",
    -25209: "kAXErrorNotificationAlreadyRegistered",
    -25210: "kAXErrorNotificationNotRegistered",
    -25211: "kAXErrorAPIDisabled",
    -25212: "kAXErrorNoValue",
    -25213: "kAXErrorParameterizedAttributeUnsupported",
    -25214: "kAXErrorNotEnoughPrecision",
}

_AX_ERROR_CODES: dict[int, str] = {
    0: "",
    -25200: "ax_failure",
    -25201: "ax_illegal_argument",
    -25202: "ax_invalid_ui_element",
    -25203: "ax_invalid_observer",
    -25204: "ax_cannot_complete",
    -25205: "ax_attribute_unsupported",
    -25206: "ax_action_unsupported",
    -25207: "ax_notification_unsupported",
    -25208: "ax_not_implemented",
    -25209: "ax_notification_already_registered",
    -25210: "ax_notification_not_registered",
    -25211: "ax_api_disabled",
    -25212: "ax_no_value",
    -25213: "ax_parameterized_attribute_unsupported",
    -25214: "ax_not_enough_precision",
}

_REJECTED_COLLECTION_TYPES = (
    str,
    bytes,
    bytearray,
    memoryview,
    dict,
    set,
    frozenset,
    int,
    float,
    complex,
    bool,
)


@dataclass(frozen=True)
class AXAttrResult:
    """Structured result from reading one Accessibility attribute (preserves exact error codes)."""

    ok: bool
    value: Any = None
    ax_error_code: int | None = None
    error_name: str = ""
    error_code: str = ""
    reason: str = ""
    exception_type: str = ""


def _ax_error_name(code: int) -> str:
    return _AX_ERROR_NAMES.get(code, f"kAXErrorUnknown({code})")


def _ax_error_code(code: int) -> str:
    return _AX_ERROR_CODES.get(code, "ax_error")


def _coerce_ax_window_list(raw: Any) -> tuple[bool, list[Any], str, str]:
    """Safely convert Python or PyObjC NSArray/CFArray window collections without losing handles.

    Rejects strings, bytes, mappings (incl. NSDictionary-like proxies), sets,
    scalars, None, and objects whose iteration/indexing raises.
    """
    if raw is None:
        return False, [], "ax_malformed_windows", "AXWindows returned None"
    if isinstance(raw, _REJECTED_COLLECTION_TYPES) or isinstance(raw, Mapping):
        return False, [], "ax_malformed_windows", f"AXWindows returned unsupported type {type(raw).__name__}"
    # Reject Objective-C dictionary-like proxies before checking Iterable/Sequence.
    if callable(getattr(raw, "objectForKey_", None)) and not callable(getattr(raw, "objectAtIndex_", None)):
        return False, [], "ax_malformed_windows", f"AXWindows returned mapping-like type {type(raw).__name__}"
    if isinstance(raw, (list, tuple)):
        return True, list(raw), "", ""
    # Prefer Objective-C NSArray/CFArray indexed access when exposed (works even without __iter__).
    count_fn = getattr(raw, "count", None)
    obj_at_idx_fn = getattr(raw, "objectAtIndex_", None)
    if callable(count_fn) and callable(obj_at_idx_fn):
        try:
            n = count_fn()
            if not isinstance(n, int) or isinstance(n, bool) or n < 0:
                return False, [], "ax_malformed_windows", f"AXWindows count() returned invalid value {type(n).__name__}"
            return True, [obj_at_idx_fn(i) for i in range(n)], "", ""
        except Exception as exc:
            return False, [], "ax_collection_error", f"AXWindows indexed access raised {type(exc).__name__}"
    if isinstance(raw, (Sequence, Iterable)):
        try:
            return True, list(raw), "", ""
        except Exception as exc:
            return False, [], "ax_collection_error", f"AXWindows iteration raised {type(exc).__name__}"
    # Support custom indexable collections defining __len__ + __getitem__ without __iter__.
    len_fn = getattr(raw, "__len__", None)
    getitem_fn = getattr(raw, "__getitem__", None)
    if callable(len_fn) and callable(getitem_fn):
        try:
            n = len_fn()
            if not isinstance(n, int) or isinstance(n, bool) or n < 0:
                return False, [], "ax_malformed_windows", f"AXWindows __len__ returned invalid value {type(n).__name__}"
            return True, [getitem_fn(i) for i in range(n)], "", ""
        except Exception as exc:
            return False, [], "ax_collection_error", f"AXWindows indexed access raised {type(exc).__name__}"
    return False, [], "ax_malformed_windows", f"AXWindows returned unsupported type {type(raw).__name__}"


def _window_sort_key(win: WindowInfo) -> tuple[str, int, int, str]:
    """Preserve numeric window ordering within each process (bundle or PID)."""
    parts = win.window_id.rsplit(":", 2)
    if len(parts) == 3:
        bid_part, pid_part, idx_part = parts
        pid_num = int(pid_part) if pid_part.isdigit() else 0
        if idx_part.isdigit():
            return (bid_part.lower(), pid_num, 0, f"{int(idx_part):09d}")
        return (bid_part.lower(), pid_num, 1, idx_part)
    return (win.process_key.lower(), win.pid or 0, 2, win.window_id)


def _unavailable_window(
    app: AppIdentity,
    *,
    suffix: str,
    error_code: str,
    error_reason: str,
    ax_error_code: int | None = None,
    title: str = "",
    ax_role: str = "",
    ax_subrole: str = "",
) -> WindowInfo:
    valid_pid = app.pid if isinstance(app.pid, int) and not isinstance(app.pid, bool) and app.pid > 0 else None
    return WindowInfo(
        window_id=format_window_id(app.bundle_id, valid_pid, suffix),
        bundle_id=app.bundle_id,
        app_name=app.display_name,
        title=title,
        x=0,
        y=0,
        width=0,
        height=0,
        ax_available=False,
        focused=False,
        minimized=False,
        resizable=False,
        movable=False,
        error_code=error_code,
        error_reason=error_reason,
        ax_error_code=ax_error_code,
        pid=valid_pid,
        ax_role=ax_role,
        ax_subrole=ax_subrole,
        surface_category="unknown",
        surface_subtype="",
        classification_rule="ax_unavailable",
        classification_ambiguous=True,
        activation_policy=app.activation_policy,
        identity_source="unavailable",
        identity_confidence="none",
        identity_ambiguous=True,
    )


class BackendDisabledError(PermissionError):
    """Raised when a native macOS adapter is called while `enabled=False`."""


class AXOperationError(RuntimeError):
    """Structured Accessibility mutation/read error preserving exact `AXError` codes."""

    def __init__(
        self,
        *,
        operation: str,
        error_code: str,
        ax_error_code: int | None = None,
        error_name: str = "",
        reason: str = "",
    ) -> None:
        self.operation = operation
        self.error_code = error_code
        self.ax_error_code = ax_error_code
        self.error_name = error_name or (f"kAXErrorUnknown({ax_error_code})" if ax_error_code is not None else "")
        self.reason = reason or f"{operation}: {self.error_name or error_code}"
        super().__init__(self.reason)


def _default_is_trusted() -> bool:
    from ...act.ax import is_trusted

    return is_trusted()


def _normalize_bundle(raw: Any) -> str:
    return str(raw or "").strip()


class NativeMacAppBackend:
    """`AppBackend` backed by macOS `NSWorkspace` / `NSRunningApplication` (opt-in)."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        workspace: Any = None,
        running_apps_fn: Callable[[], list[Any]] | None = None,
        installed_apps_fn: Callable[[], list[AppIdentity]] | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self._workspace = workspace
        self._running_apps_fn = running_apps_fn
        self._installed_apps_fn = installed_apps_fn

    def _require_enabled(self) -> None:
        if not self.enabled:
            raise BackendDisabledError("native macOS app backend is disabled")

    def _ws(self) -> Any:
        self._require_enabled()
        if self._workspace is not None:
            return self._workspace
        from AppKit import NSWorkspace

        return NSWorkspace.sharedWorkspace()

    def _running(self) -> list[Any]:
        self._require_enabled()
        if self._running_apps_fn is not None:
            return list(self._running_apps_fn())
        return list(self._ws().runningApplications() or [])

    def _to_identity(self, app_obj: Any) -> AppIdentity:
        bid = _normalize_bundle(app_obj.bundleIdentifier())
        name = str(app_obj.localizedName() or bid)
        pid = int(app_obj.processIdentifier())
        exe = ""
        try:
            url = app_obj.executableURL()
            exe = str(url.path()) if url is not None else ""
        except Exception:
            exe = ""
        policy = ""
        pol_fn = getattr(app_obj, "activationPolicy", None)
        if callable(pol_fn):
            try:
                raw_pol = pol_fn()
                if isinstance(raw_pol, int) and not isinstance(raw_pol, bool):
                    policy = _ACTIVATION_POLICIES.get(raw_pol, "unknown")
            except Exception:
                policy = "unknown"
        low = bid.lower()
        return AppIdentity(
            bundle_id=bid,
            display_name=name,
            pid=pid if pid > 0 else None,
            running=True,
            active=bool(app_obj.isActive()),
            hidden=bool(app_obj.isHidden()),
            protected=low in PROTECTED_QUIT_BUNDLE_IDS or low in PROTECTED_HIDE_BUNDLE_IDS,
            executable_path=exe,
            activation_policy=policy,
        )

    def _find_running(self, bundle_id: str) -> Any | None:
        target = bundle_id.strip().lower()
        for app_obj in self._running():
            bid = _normalize_bundle(app_obj.bundleIdentifier()).lower()
            if bid == target:
                return app_obj
        return None

    async def list_apps(self, *, running_only: bool = False, regular_only: bool = False) -> list[AppIdentity]:
        self._require_enabled()
        by_bid: dict[str, AppIdentity] = {}
        for app_obj in self._running():
            ident = self._to_identity(app_obj)
            if not ident.bundle_id:
                continue
            if regular_only and ident.activation_policy != "regular":
                continue
            by_bid[ident.bundle_id.lower()] = ident
        if not running_only and self._installed_apps_fn is not None:
            for item in self._installed_apps_fn():
                if regular_only and item.activation_policy != "regular":
                    continue
                key = item.bundle_id.lower()
                if key not in by_bid:
                    by_bid[key] = item
        return sorted(by_bid.values(), key=lambda a: a.bundle_id.lower())

    async def launch(self, bundle_id: str, *, activate: bool = False) -> AppIdentity:
        self._require_enabled()
        ws = self._ws()
        app_url = ws.URLForApplicationWithBundleIdentifier_(bundle_id)
        if app_url is None:
            raise LookupError(f"application not found: {bundle_id}")
        # Never invoke shell commands; call NSWorkspace directly with exact bundle URL.
        if hasattr(ws, "openApplicationAtURL_configuration_completionHandler_"):
            from AppKit import NSWorkspaceOpenConfiguration

            cfg = NSWorkspaceOpenConfiguration.configuration()
            cfg.setActivates_(bool(activate))
            ws.openApplicationAtURL_configuration_completionHandler_(app_url, cfg, None)
        else:
            ws.openURL_(app_url)
        found = self._find_running(bundle_id)
        if found is None:
            raise LookupError(f"application did not appear after launch: {bundle_id}")
        return self._to_identity(found)

    async def activate(self, bundle_id: str) -> AppIdentity:
        self._require_enabled()
        found = self._find_running(bundle_id)
        if found is None:
            raise RuntimeError(f"application not running: {bundle_id}")
        # NSApplicationActivateIgnoringOtherApps = 1 << 1
        found.activateWithOptions_(1 << 1)
        return self._to_identity(found)

    async def hide(self, bundle_id: str) -> AppIdentity:
        self._require_enabled()
        if bundle_id.strip().lower() in PROTECTED_HIDE_BUNDLE_IDS:
            raise PermissionError("protected application")
        found = self._find_running(bundle_id)
        if found is None:
            raise RuntimeError(f"application not running: {bundle_id}")
        found.hide()
        return self._to_identity(found)

    async def quit(self, bundle_id: str) -> AppIdentity:
        self._require_enabled()
        if bundle_id.strip().lower() in PROTECTED_QUIT_BUNDLE_IDS:
            raise PermissionError("protected application")
        found = self._find_running(bundle_id)
        if found is None:
            raise LookupError(f"application not found: {bundle_id}")
        # Clean terminate() only — never forceTerminate().
        found.terminate()
        after = self._find_running(bundle_id)
        if after is not None:
            return self._to_identity(after)
        return AppIdentity(bundle_id=bundle_id, display_name=bundle_id, running=False, active=False, hidden=False)


class NativeMacWindowAXBackend:
    """`WindowAXBackend` backed by macOS Accessibility (`ApplicationServices`, opt-in)."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        allow_mutations: bool = False,
        ax: Any = None,
        trusted_fn: Callable[[], bool] | None = None,
        running_apps_fn: Callable[[], list[AppIdentity]] | None = None,
        cg_window_provider: Any = None,
        bounds_tolerance_px: int = 2,
    ) -> None:
        self.enabled = bool(enabled)
        # Mutations stay strictly disabled by default even if `enabled=True` for read-only discovery.
        self.allow_mutations = bool(allow_mutations)
        self._ax = ax
        self._trusted_fn = trusted_fn
        self._running_apps_fn = running_apps_fn
        self._cg_window_provider = cg_window_provider
        self._bounds_tolerance_px = max(0, int(bounds_tolerance_px))
        self._element_refs: dict[str, tuple[str, int, Any]] = {}
        self._identity_errors: dict[str, str] = {}

    def _require_enabled(self) -> None:
        if not self.enabled:
            raise BackendDisabledError("native macOS AX window backend is disabled")

    def _require_mutations_allowed(self) -> None:
        self._require_enabled()
        if not self.allow_mutations:
            raise BackendDisabledError("native macOS AX window mutations are disabled")

    def _as(self) -> Any:
        self._require_enabled()
        if self._ax is not None:
            return self._ax
        import ApplicationServices as AS

        return AS

    def _trusted(self) -> bool:
        self._require_enabled()
        fn = self._trusted_fn if self._trusted_fn is not None else _default_is_trusted
        return bool(fn())

    def _copy_attr_result(self, AS: Any, elem: Any, name: str) -> AXAttrResult:
        try:
            raw = AS.AXUIElementCopyAttributeValue(elem, name, None)
        except Exception as exc:
            exc_type = type(exc).__name__
            return AXAttrResult(
                ok=False,
                ax_error_code=None,
                error_name="exception",
                error_code="ax_exception",
                reason=f"{name} raised {exc_type}",
                exception_type=exc_type,
            )
        if not isinstance(raw, (list, tuple)) or len(raw) != 2:
            return AXAttrResult(
                ok=False,
                error_name="malformed_result",
                error_code="ax_malformed_result",
                reason=f"{name} returned malformed AX result",
            )
        err, val = raw
        if not isinstance(err, int) or isinstance(err, bool):
            return AXAttrResult(
                ok=False,
                error_name="malformed_error_code",
                error_code="ax_malformed_result",
                reason=f"{name} returned non-integer AX error code",
            )
        err_name = _ax_error_name(err)
        if err == 0:
            return AXAttrResult(ok=True, value=val, ax_error_code=0, error_name=err_name)
        return AXAttrResult(
            ok=False,
            value=None,
            ax_error_code=err,
            error_name=err_name,
            error_code=_ax_error_code(err),
            reason=f"{name}: {err_name} ({err})",
        )

    def _copy_attr(self, AS: Any, elem: Any, name: str) -> Any:
        res = self._copy_attr_result(AS, elem, name)
        return res.value if res.ok else None

    def _is_settable_result(self, AS: Any, elem: Any, name: str) -> AXAttrResult:
        try:
            raw = AS.AXUIElementIsAttributeSettable(elem, name, None)
        except Exception as exc:
            exc_type = type(exc).__name__
            return AXAttrResult(
                ok=False,
                error_name="exception",
                error_code="ax_exception",
                reason=f"{name} settability raised {exc_type}",
                exception_type=exc_type,
            )
        if not isinstance(raw, (list, tuple)) or len(raw) != 2:
            return AXAttrResult(
                ok=False,
                error_name="malformed_result",
                error_code="ax_malformed_result",
                reason=f"{name} settability returned malformed result",
            )
        err, ok = raw
        if not isinstance(err, int) or isinstance(err, bool):
            return AXAttrResult(
                ok=False,
                error_name="malformed_error_code",
                error_code="ax_malformed_result",
                reason=f"{name} settability returned non-integer error code",
            )
        err_name = _ax_error_name(err)
        if err == 0:
            return AXAttrResult(ok=True, value=bool(ok), ax_error_code=0, error_name=err_name)
        return AXAttrResult(
            ok=False,
            value=False,
            ax_error_code=err,
            error_name=err_name,
            error_code=_ax_error_code(err),
            reason=f"{name} settability: {err_name} ({err})",
        )

    def _is_settable(self, AS: Any, elem: Any, name: str) -> bool:
        res = self._is_settable_result(AS, elem, name)
        return bool(res.ok and res.value)

    def _set_attr_result(self, AS: Any, elem: Any, name: str, value: Any) -> AXAttrResult:
        try:
            err = AS.AXUIElementSetAttributeValue(elem, name, value)
        except Exception as exc:
            exc_type = type(exc).__name__
            return AXAttrResult(
                ok=False,
                error_name="exception",
                error_code="ax_exception",
                reason=f"set {name} raised {exc_type}",
                exception_type=exc_type,
            )
        if not isinstance(err, int) or isinstance(err, bool):
            return AXAttrResult(
                ok=False,
                error_name="malformed_error_code",
                error_code="ax_malformed_result",
                reason=f"set {name} returned non-integer AX error code",
            )
        err_name = _ax_error_name(err)
        if err == 0:
            return AXAttrResult(ok=True, value=True, ax_error_code=0, error_name=err_name)
        return AXAttrResult(
            ok=False,
            ax_error_code=err,
            error_name=err_name,
            error_code=_ax_error_code(err),
            reason=f"set {name}: {err_name} ({err})",
        )

    def _perform_action_result(self, AS: Any, elem: Any, action: str) -> AXAttrResult:
        try:
            err = AS.AXUIElementPerformAction(elem, action)
        except Exception as exc:
            exc_type = type(exc).__name__
            return AXAttrResult(
                ok=False,
                error_name="exception",
                error_code="ax_exception",
                reason=f"action {action} raised {exc_type}",
                exception_type=exc_type,
            )
        if not isinstance(err, int) or isinstance(err, bool):
            return AXAttrResult(
                ok=False,
                error_name="malformed_error_code",
                error_code="ax_malformed_result",
                reason=f"action {action} returned non-integer AX error code",
            )
        err_name = _ax_error_name(err)
        if err == 0:
            return AXAttrResult(ok=True, value=True, ax_error_code=0, error_name=err_name)
        return AXAttrResult(
            ok=False,
            ax_error_code=err,
            error_name=err_name,
            error_code=_ax_error_code(err),
            reason=f"action {action}: {err_name} ({err})",
        )

    def _extract_point_size_result(self, AS: Any, elem: Any, attr: str, kind: str) -> AXAttrResult:
        res = self._copy_attr_result(AS, elem, attr)
        if not res.ok:
            return res
        if res.value is None:
            return AXAttrResult(
                ok=False,
                ax_error_code=0,
                error_name="malformed_result",
                error_code="ax_malformed_result",
                reason=f"{attr} returned None",
            )
        try:
            val_type = AS.kAXValueCGPointType if kind == "point" else AS.kAXValueCGSizeType
            ok, parsed = AS.AXValueGetValue(res.value, val_type, None)
            if not ok:
                return AXAttrResult(
                    ok=False,
                    ax_error_code=0,
                    error_name="malformed_value",
                    error_code="ax_malformed_result",
                    reason=f"{attr} AXValueGetValue returned false",
                )
            pair = (int(parsed.x), int(parsed.y)) if kind == "point" else (int(parsed.width), int(parsed.height))
            return AXAttrResult(ok=True, value=pair, ax_error_code=0, error_name="kAXErrorSuccess")
        except Exception as exc:
            exc_type = type(exc).__name__
            return AXAttrResult(
                ok=False,
                error_name="exception",
                error_code="ax_exception",
                reason=f"{attr} decode raised {exc_type}",
                exception_type=exc_type,
            )

    def _extract_point_size(self, AS: Any, elem: Any, attr: str, kind: str) -> tuple[int, int] | None:
        res = self._extract_point_size_result(AS, elem, attr, kind)
        return res.value if res.ok else None

    def _read_fullscreen_result(self, AS: Any, elem: Any) -> AXAttrResult:
        """Read `AXFullScreen` as a strict tri-state bool (never coerces unavailable to False)."""
        res = self._copy_attr_result(AS, elem, "AXFullScreen")
        if not res.ok:
            return res
        if not isinstance(res.value, bool):
            return AXAttrResult(
                ok=False,
                ax_error_code=0,
                error_name="malformed_value",
                error_code="fullscreen_state_unavailable",
                reason=f"AXFullScreen returned non-bool value {type(res.value).__name__}",
            )
        return AXAttrResult(ok=True, value=res.value, ax_error_code=0, error_name="kAXErrorSuccess")

    def _same_ax_element(self, AS: Any, a: Any, b: Any) -> bool:
        """Identity equality for AXUIElement references (never compares bounds or titles)."""
        if a is b:
            return True
        cf_eq = getattr(AS, "CFEqual", None)
        if callable(cf_eq):
            try:
                return bool(cf_eq(a, b))
            except Exception:
                return False
        return False

    def _dedupe_ax_elements(self, AS: Any, items: list[tuple[str, Any]]) -> list[tuple[str, Any]]:
        out: list[tuple[str, Any]] = []
        for src, el in items:
            if el is None:
                out.append((src, el))
                continue
            if any(prev is not None and self._same_ax_element(AS, prev, el) for _ps, prev in out):
                continue
            out.append((src, el))
        return out

    def _is_ax_window_element(self, AS: Any, elem: Any) -> bool:
        role_res = self._copy_attr_result(AS, elem, "AXRole")
        return bool(role_res.ok and isinstance(role_res.value, str) and role_res.value.strip() == "AXWindow")

    def _fallback_ax_window_candidates(
        self,
        AS: Any,
        ax_app: Any,
    ) -> tuple[list[tuple[str, Any]], list[AXAttrResult]]:
        """Mirror Swift `AXNode.allWindows` fallback when `AXWindows` returns empty with `kAXErrorSuccess`.

        Checks `AXMainWindow`, `AXFocusedWindow`, `AXFocusedUIElement -> AXWindow`, and
        window-role `AXChildren` (bounded to 64 children). Preserves non-benign AX errors
        so permission denials/timeouts are never disguised as empty lists.
        """
        benign_codes = {-25212, -25205}  # kAXErrorNoValue, kAXErrorAttributeUnsupported
        raw_candidates: list[tuple[str, Any]] = []
        non_benign_errors: list[AXAttrResult] = []

        def _record_err(res: AXAttrResult) -> None:
            if not res.ok and res.ax_error_code not in benign_codes:
                non_benign_errors.append(res)

        for attr, src in (("AXMainWindow", "ax_main_window"), ("AXFocusedWindow", "ax_focused_window")):
            res = self._copy_attr_result(AS, ax_app, attr)
            if res.ok and res.value is not None:
                if self._is_ax_window_element(AS, res.value):
                    raw_candidates.append((src, res.value))
            else:
                _record_err(res)

        foc_res = self._copy_attr_result(AS, ax_app, "AXFocusedUIElement")
        if foc_res.ok and foc_res.value is not None:
            foc_el = foc_res.value
            if self._is_ax_window_element(AS, foc_el):
                raw_candidates.append(("ax_focused_element_window", foc_el))
            else:
                pw_res = self._copy_attr_result(AS, foc_el, "AXWindow")
                if pw_res.ok and pw_res.value is not None:
                    if self._is_ax_window_element(AS, pw_res.value):
                        raw_candidates.append(("ax_focused_element_window", pw_res.value))
                else:
                    _record_err(pw_res)
        else:
            _record_err(foc_res)

        ch_res = self._copy_attr_result(AS, ax_app, "AXChildren")
        if ch_res.ok and ch_res.value is not None:
            ch_ok, ch_list, _cc, _cr = _coerce_ax_window_list(ch_res.value)
            if ch_ok:
                for child in ch_list[:64]:
                    if child is not None and self._is_ax_window_element(AS, child):
                        raw_candidates.append(("ax_children", child))
        else:
            _record_err(ch_res)

        return self._dedupe_ax_elements(AS, raw_candidates), non_benign_errors

    async def is_ax_available(self) -> bool:
        if not self.enabled:
            return False
        return self._trusted()

    async def list_windows_report(
        self,
        *,
        bundle_id: str | None = None,
        regular_only: bool = False,
    ) -> WindowDiscoveryReport:
        self._require_enabled()
        t0 = time.monotonic()
        cur_thread = threading.current_thread()
        thread_name = cur_thread.name
        is_main_thread = cur_thread is threading.main_thread()
        if not self._trusted():
            raise PermissionError("accessibility permission unavailable")
        AS = self._as()
        apps = self._running_apps_fn() if self._running_apps_fn is not None else []
        out: list[WindowInfo] = []
        zero_window_apps: list[dict[str, Any]] = []
        app_errors: list[dict[str, Any]] = []
        metadata_errors: list[dict[str, Any]] = []
        discovered_by_policy: dict[str, int] = {}
        filtered_by_policy: dict[str, int] = {}
        filtered_apps_count = 0
        apps_checked = 0
        apps_accessible = 0
        apps_zero_windows = 0
        apps_unavailable = 0
        cg_window_count = 0
        ax_windows_count = 0
        ax_fallback_used = False
        ax_fallback_candidates = 0
        inactive_space_windows: list[dict[str, Any]] = []
        saw_api_disabled = False
        self._element_refs.clear()
        self._identity_errors.clear()

        def _probe_cg_layer0(bundle_id_val: str, pid_val: int) -> tuple[Any, ...]:
            nonlocal cg_window_count
            if self._cg_window_provider is None:
                return ()
            try:
                rows = tuple(self._cg_window_provider.list_cg_windows(owner_pid=pid_val))
            except Exception as exc:
                metadata_errors.append(
                    {
                        "window_id": "",
                        "bundle_id": bundle_id_val,
                        "pid": pid_val,
                        "attribute": "CGWindowListCopyWindowInfo",
                        "error_code": "cg_window_list_error",
                        "ax_error_code": None,
                        "error_name": type(exc).__name__,
                    }
                )
                return ()
            cg_window_count += sum(
                1 for r in rows if getattr(r, "owner_pid", None) == pid_val and getattr(r, "layer", None) == 0
            )
            return rows

        for app in apps:
            if not app.running:
                continue
            if bundle_id and app.bundle_id.lower() != bundle_id.lower():
                continue
            pol_key = (app.activation_policy or "").strip().lower() or "unknown"
            discovered_by_policy[pol_key] = discovered_by_policy.get(pol_key, 0) + 1
            if regular_only and pol_key != "regular":
                filtered_apps_count += 1
                filtered_by_policy[pol_key] = filtered_by_policy.get(pol_key, 0) + 1
                continue
            apps_checked += 1
            valid_pid = app.pid if isinstance(app.pid, int) and not isinstance(app.pid, bool) and app.pid > 0 else None
            if valid_pid is None:
                reason = "Running application lacked a valid PID"
                out.append(
                    _unavailable_window(
                        app,
                        suffix="unavailable",
                        error_code="missing_pid",
                        error_reason=reason,
                    )
                )
                app_errors.append(
                    {
                        "bundle_id": app.bundle_id,
                        "pid": None,
                        "process_key": app.identity_key,
                        "error_code": "missing_pid",
                        "ax_error_code": None,
                        "error_name": "missing_pid",
                        "reason": reason,
                    }
                )
                apps_unavailable += 1
                continue
            try:
                ax_app = AS.AXUIElementCreateApplication(valid_pid)
            except Exception as exc:
                exc_type = type(exc).__name__
                reason = f"AXUIElementCreateApplication raised {exc_type}"
                out.append(
                    _unavailable_window(
                        app,
                        suffix="unavailable",
                        error_code="ax_exception",
                        error_reason=reason,
                    )
                )
                app_errors.append(
                    {
                        "bundle_id": app.bundle_id,
                        "pid": valid_pid,
                        "process_key": app.identity_key,
                        "error_code": "ax_exception",
                        "ax_error_code": None,
                        "error_name": "exception",
                        "reason": reason,
                    }
                )
                apps_unavailable += 1
                continue

            win_res = self._copy_attr_result(AS, ax_app, "AXWindows")
            if not win_res.ok:
                if win_res.ax_error_code == -25211:
                    saw_api_disabled = True
                _probe_cg_layer0(app.bundle_id, valid_pid)
                out.append(
                    _unavailable_window(
                        app,
                        suffix="unavailable",
                        error_code=win_res.error_code or "ax_error",
                        error_reason=win_res.reason,
                        ax_error_code=win_res.ax_error_code,
                    )
                )
                app_errors.append(
                    {
                        "bundle_id": app.bundle_id,
                        "pid": valid_pid,
                        "process_key": app.identity_key,
                        "error_code": win_res.error_code or "ax_error",
                        "ax_error_code": win_res.ax_error_code,
                        "error_name": win_res.error_name,
                        "reason": win_res.reason,
                    }
                )
                apps_unavailable += 1
                continue

            coll_ok, win_list, coll_code, coll_reason = _coerce_ax_window_list(win_res.value)
            if not coll_ok:
                out.append(
                    _unavailable_window(
                        app,
                        suffix="unavailable",
                        error_code=coll_code,
                        error_reason=coll_reason,
                        ax_error_code=win_res.ax_error_code,
                    )
                )
                app_errors.append(
                    {
                        "bundle_id": app.bundle_id,
                        "pid": valid_pid,
                        "process_key": app.identity_key,
                        "error_code": coll_code,
                        "ax_error_code": win_res.ax_error_code,
                        "error_name": coll_code,
                        "reason": coll_reason,
                    }
                )
                apps_unavailable += 1
                continue

            ax_windows_count += len(win_list)
            candidate_pairs: list[tuple[str, Any]] = self._dedupe_ax_elements(
                AS, [("ax_windows", we) for we in win_list]
            )
            used_fallback_for_app = False
            if not candidate_pairs:
                ax_fallback_used = True
                used_fallback_for_app = True
                fb_pairs, fb_errors = self._fallback_ax_window_candidates(AS, ax_app)
                ax_fallback_candidates += len(fb_pairs)
                if any(e.ax_error_code == -25211 for e in fb_errors):
                    saw_api_disabled = True
                if not fb_pairs and fb_errors:
                    first_fb = fb_errors[0]
                    _probe_cg_layer0(app.bundle_id, valid_pid)
                    out.append(
                        _unavailable_window(
                            app,
                            suffix="unavailable",
                            error_code=first_fb.error_code or "ax_error",
                            error_reason=first_fb.reason,
                            ax_error_code=first_fb.ax_error_code,
                        )
                    )
                    app_errors.append(
                        {
                            "bundle_id": app.bundle_id,
                            "pid": valid_pid,
                            "process_key": app.identity_key,
                            "error_code": first_fb.error_code or "ax_error",
                            "ax_error_code": first_fb.ax_error_code,
                            "error_name": first_fb.error_name,
                            "reason": first_fb.reason,
                        }
                    )
                    apps_unavailable += 1
                    continue
                candidate_pairs = fb_pairs
                for fb_err in fb_errors:
                    metadata_errors.append(
                        {
                            "window_id": format_window_id(app.bundle_id, valid_pid, "fallback"),
                            "bundle_id": app.bundle_id,
                            "pid": valid_pid,
                            "attribute": "AXFallbackWindow",
                            "error_code": fb_err.error_code,
                            "ax_error_code": fb_err.ax_error_code,
                            "error_name": fb_err.error_name,
                        }
                    )

            if not candidate_pairs:
                apps_zero_windows += 1
                _probe_cg_layer0(app.bundle_id, valid_pid)
                zero_window_apps.append(
                    {
                        "bundle_id": app.bundle_id,
                        "pid": valid_pid,
                        "process_key": app.identity_key,
                        "display_name": app.display_name,
                        "activation_policy": app.activation_policy,
                        "windows_exposed": 0,
                        "window_scope": "ax_exposed_only",
                        "space_visibility": "ax_exposed_empty",
                        "global_window_presence": "unknown",
                        "discovery_limitation": "empty_ax_windows_may_hide_inactive_spaces",
                    }
                )
                continue

            app_has_accessible = False
            first_geom_err: AXAttrResult | None = None
            app_windows: list[tuple[int, WindowInfo]] = []
            app_welems: dict[int, Any] = {}
            app_candidates: list[AXWindowCandidate] = []
            for idx, (disc_src, welem) in enumerate(candidate_pairs):
                wid = format_window_id(app.bundle_id, valid_pid, str(idx))
                if welem is None:
                    reason = "AXWindows contained None element"
                    app_windows.append(
                        (
                            idx,
                            _unavailable_window(
                                app,
                                suffix=str(idx),
                                error_code="ax_invalid_ui_element",
                                error_reason=reason,
                                ax_error_code=-25202,
                            ),
                        )
                    )
                    app_candidates.append(
                        AXWindowCandidate(
                            enumeration_index=idx,
                            x=0,
                            y=0,
                            width=0,
                            height=0,
                            ax_available=False,
                        )
                    )
                    if first_geom_err is None:
                        first_geom_err = AXAttrResult(
                            ok=False,
                            ax_error_code=-25202,
                            error_name="kAXErrorInvalidUIElement",
                            error_code="ax_invalid_ui_element",
                            reason=reason,
                        )
                    continue
                pos_res = self._extract_point_size_result(AS, welem, "AXPosition", "point")
                size_res = self._extract_point_size_result(AS, welem, "AXSize", "size")
                title_res = self._copy_attr_result(AS, welem, "AXTitle")
                role_res = self._copy_attr_result(AS, welem, "AXRole")
                subrole_res = self._copy_attr_result(AS, welem, "AXSubrole")
                fs_res = self._read_fullscreen_result(AS, welem)
                axid_res = self._copy_attr_result(AS, welem, "AXIdentifier")
                title_str = title_res.value if title_res.ok and isinstance(title_res.value, str) else ""
                role_str = role_res.value.strip() if role_res.ok and isinstance(role_res.value, str) else ""
                subrole_str = subrole_res.value.strip() if subrole_res.ok and isinstance(subrole_res.value, str) else ""
                axid_str = axid_res.value.strip() if axid_res.ok and isinstance(axid_res.value, str) else ""
                fullscreen_val: bool | None = fs_res.value if fs_res.ok else None

                for attr_name, attr_res in (("AXRole", role_res), ("AXSubrole", subrole_res), ("AXFullScreen", fs_res)):
                    if not attr_res.ok and attr_res.ax_error_code not in (None, 0):
                        metadata_errors.append(
                            {
                                "window_id": wid,
                                "bundle_id": app.bundle_id,
                                "pid": valid_pid,
                                "attribute": attr_name,
                                "error_code": attr_res.error_code,
                                "ax_error_code": attr_res.ax_error_code,
                                "error_name": attr_res.error_name,
                            }
                        )

                if not pos_res.ok or not size_res.ok:
                    bad = pos_res if not pos_res.ok else size_res
                    if bad.ax_error_code == -25211:
                        saw_api_disabled = True
                    if first_geom_err is None:
                        first_geom_err = bad
                    app_windows.append(
                        (
                            idx,
                            _unavailable_window(
                                app,
                                suffix=str(idx),
                                error_code=bad.error_code or "ax_geometry_unavailable",
                                error_reason=bad.reason,
                                ax_error_code=bad.ax_error_code,
                                title=title_str,
                                ax_role=role_str,
                                ax_subrole=subrole_str,
                            ),
                        )
                    )
                    app_candidates.append(
                        AXWindowCandidate(
                            enumeration_index=idx,
                            x=0,
                            y=0,
                            width=0,
                            height=0,
                            title=title_str,
                            ax_identifier=axid_str,
                            ax_available=False,
                        )
                    )
                    continue
                pos = pos_res.value
                size = size_res.value
                cls = classify_window_surface_detail(
                    ax_role=role_str,
                    ax_subrole=subrole_str,
                    bundle_id=app.bundle_id,
                    activation_policy=app.activation_policy,
                    ax_available=True,
                )
                info = WindowInfo(
                    window_id=wid,
                    bundle_id=app.bundle_id,
                    app_name=app.display_name,
                    title=title_str,
                    x=pos[0],
                    y=pos[1],
                    width=size[0],
                    height=size[1],
                    ax_available=True,
                    focused=bool(self._copy_attr(AS, welem, "AXMain") or self._copy_attr(AS, welem, "AXFocused")),
                    minimized=bool(self._copy_attr(AS, welem, "AXMinimized")),
                    fullscreen=fullscreen_val,
                    movable=self._is_settable(AS, welem, "AXPosition"),
                    resizable=self._is_settable(AS, welem, "AXSize"),
                    pid=valid_pid,
                    ax_role=role_str,
                    ax_subrole=subrole_str,
                    surface_category=cls.category,
                    surface_subtype=cls.subtype,
                    classification_rule=cls.rule,
                    classification_ambiguous=cls.ambiguous,
                    activation_policy=app.activation_policy,
                    discovery_source=disc_src,
                )
                app_windows.append((idx, info))
                app_welems[idx] = welem
                app_candidates.append(
                    AXWindowCandidate(
                        enumeration_index=idx,
                        x=pos[0],
                        y=pos[1],
                        width=size[0],
                        height=size[1],
                        title=title_str,
                        ax_identifier=axid_str,
                        surface_category=cls.category,
                        ax_available=True,
                    )
                )
                app_has_accessible = True

            # M2.8.3: Correlate this process's AX windows against public CGWindowIDs or unique AXIdentifiers.
            cg_records: tuple[Any, ...] = (
                _probe_cg_layer0(app.bundle_id, valid_pid) if (app_has_accessible or used_fallback_for_app) else ()
            )
            cg_by_num = {
                r.window_number: r
                for r in cg_records
                if getattr(r, "owner_pid", None) == valid_pid and getattr(r, "window_number", None) is not None
            }
            id_map = correlate_ax_windows_with_cg(
                bundle_id=app.bundle_id,
                pid=valid_pid,
                ax_items=app_candidates,
                cg_records=cg_records,
                bounds_tolerance_px=self._bounds_tolerance_px,
            )
            for idx, info in app_windows:
                ident = id_map.get(idx)
                onscreen_state = "unknown"
                space_vis = "unknown"
                if ident is not None:
                    if ident.correlation_error:
                        self._identity_errors[info.window_id] = ident.correlation_error
                        if info.ax_available:
                            metadata_errors.append(
                                {
                                    "window_id": info.window_id,
                                    "bundle_id": app.bundle_id,
                                    "pid": valid_pid,
                                    "attribute": "WindowIdentity",
                                    "error_code": ident.correlation_error,
                                    "ax_error_code": None,
                                    "error_name": ident.correlation_error,
                                }
                            )
                    if (
                        ident.identity_source == "cg_window_id_correlated"
                        and not ident.identity_ambiguous
                        and ident.cg_window_id is not None
                        and ident.cg_window_id in cg_by_num
                    ):
                        cg_rec = cg_by_num[ident.cg_window_id]
                        raw_state = str(getattr(cg_rec, "onscreen_state", "unknown") or "unknown")
                        if raw_state in ("onscreen", "offscreen"):
                            onscreen_state = raw_state
                        if onscreen_state == "onscreen" and not info.minimized:
                            space_vis = "active_space"
                        elif onscreen_state == "offscreen":
                            space_vis = "inactive_space"
                        else:
                            space_vis = "unknown"
                    info = replace(
                        info,
                        enumeration_index=ident.enumeration_index,
                        native_window_id=ident.native_window_id,
                        cg_window_id=ident.cg_window_id,
                        ax_identifier=ident.ax_identifier,
                        identity_source=ident.identity_source,
                        identity_confidence=ident.identity_confidence,
                        identity_ambiguous=ident.identity_ambiguous,
                        runtime_identity_key=ident.runtime_key,
                        onscreen_state=onscreen_state,
                        space_visibility=space_vis,
                    )
                if info.ax_available and info.space_visibility == "inactive_space":
                    inactive_space_windows.append(
                        {
                            "bundle_id": info.bundle_id,
                            "pid": info.pid,
                            "window_id": info.window_id,
                            "native_window_id": info.native_window_id,
                            "cg_window_id": info.cg_window_id,
                            "ax_role": info.ax_role,
                            "ax_subrole": info.ax_subrole,
                            "discovery_source": info.discovery_source,
                            "onscreen_state": info.onscreen_state,
                            "space_visibility": info.space_visibility,
                            "minimized": info.minimized,
                            "fullscreen": info.fullscreen,
                        }
                    )
                if info.ax_available:
                    self._element_refs[info.window_id] = (app.bundle_id, valid_pid, app_welems[idx])
                out.append(info)

            if app_has_accessible:
                apps_accessible += 1
            else:
                apps_unavailable += 1
                if first_geom_err is not None:
                    app_errors.append(
                        {
                            "bundle_id": app.bundle_id,
                            "pid": valid_pid,
                            "process_key": app.identity_key,
                            "error_code": first_geom_err.error_code or "ax_geometry_unavailable",
                            "ax_error_code": first_geom_err.ax_error_code,
                            "error_name": first_geom_err.error_name,
                            "reason": first_geom_err.reason,
                        }
                    )

        sorted_windows = tuple(sorted(out, key=_window_sort_key))
        acc_count = sum(1 for w in sorted_windows if w.ax_available)
        unav_count = len(sorted_windows) - acc_count
        correlated_count = sum(
            1
            for w in sorted_windows
            if w.ax_available and w.has_stable_runtime_id and w.identity_source == "cg_window_id_correlated"
        )
        onscreen_window_count = sum(1 for w in sorted_windows if w.ax_available and w.onscreen_state == "onscreen")
        inactive_count = len(inactive_space_windows)
        if apps_accessible == 0 and apps_zero_windows > 0 and apps_unavailable == 0:
            report_space_vis = "ax_exposed_empty"
        elif inactive_count > 0 and onscreen_window_count == 0:
            report_space_vis = "inactive_space"
        elif inactive_count > 0 and onscreen_window_count > 0:
            report_space_vis = "mixed_spaces"
        elif ax_fallback_candidates > 0 and onscreen_window_count > 0:
            report_space_vis = "active_space"
        elif ax_fallback_candidates > 0 and apps_accessible > 0:
            report_space_vis = "unknown"
        else:
            report_space_vis = "active_space_or_ax_exposed"
        elapsed_ms = max(0, int(round((time.monotonic() - t0) * 1000)))
        partial = apps_unavailable > 0 and (apps_accessible > 0 or apps_zero_windows > 0)
        all_unavailable = (
            apps_checked > 0 and apps_accessible == 0 and apps_zero_windows == 0 and apps_unavailable == apps_checked
        )
        permission_blocked = all_unavailable and saw_api_disabled
        error_code = ""
        error_reason = ""
        if permission_blocked:
            error_code = "ax_api_disabled"
            error_reason = "Accessibility API reported kAXErrorAPIDisabled (-25211)"
        elif all_unavailable:
            err_codes = {e.get("error_code", "") for e in app_errors}
            if err_codes and err_codes.issubset({"ax_exception", "ax_collection_error"}):
                error_code = "ax_discovery_failed"
            else:
                error_code = "ax_windows_unavailable"
            error_reason = f"Accessibility window discovery failed for all {apps_checked} checked application(s)"

        return WindowDiscoveryReport(
            windows=sorted_windows,
            apps_checked=apps_checked,
            apps_accessible=apps_accessible,
            apps_zero_windows=apps_zero_windows,
            apps_unavailable=apps_unavailable,
            accessible_window_count=acc_count,
            unavailable_window_count=unav_count,
            zero_window_apps=tuple(zero_window_apps),
            app_errors=tuple(app_errors),
            metadata_errors=tuple(metadata_errors),
            partial=partial,
            permission_blocked=permission_blocked,
            error_code=error_code,
            error_reason=error_reason,
            regular_only=regular_only,
            filtered_apps_count=filtered_apps_count,
            filtered_by_policy=tuple(sorted(filtered_by_policy.items())),
            discovered_by_policy=tuple(sorted(discovered_by_policy.items())),
            window_scope="ax_exposed_only",
            space_visibility=report_space_vis,
            global_window_presence=("present" if cg_window_count > 0 else "unknown"),
            discovery_limitation=DEFAULT_DISCOVERY_LIMITATION,
            cg_window_count=cg_window_count,
            correlated_window_count=correlated_count,
            ax_windows_count=ax_windows_count,
            ax_fallback_used=ax_fallback_used,
            ax_fallback_candidates=ax_fallback_candidates,
            onscreen_window_count=onscreen_window_count,
            inactive_space_window_count=inactive_count,
            inactive_space_windows=tuple(inactive_space_windows),
            ax_trusted=True,
            elapsed_ms=elapsed_ms,
            thread_name=thread_name,
            is_main_thread=is_main_thread,
        )

    async def list_windows(self, *, bundle_id: str | None = None) -> list[WindowInfo]:
        report = await self.list_windows_report(bundle_id=bundle_id)
        return list(report.windows)

    async def get_window(self, window_id: str) -> WindowInfo | None:
        wins = await self.list_windows()
        return next((w for w in wins if w.window_id == window_id), None)

    async def resolve_current_window_by_identity(
        self,
        expected: WindowIdentity,
        *,
        expected_role: str = "",
        expected_subrole: str = "",
        expected_category: str = "",
    ) -> tuple[WindowInfo | None, str]:
        """Re-resolve an exact runtime window across `AXWindows` index shifts (M2.8.3).

        Never falls back to `enumeration_index` alone and fails closed on duplicates,
        ambiguity, stale PIDs, replaced native window IDs, or changed role/subrole/category.
        """
        if not expected.has_stable_runtime_id:
            if expected.identity_ambiguous:
                return None, expected.correlation_error or "ambiguous_window_identity"
            return None, "enumeration_index_only_rejected"
        if expected.pid is None or expected.pid <= 0:
            return None, "stale_process_id"

        bid_filter = expected.bundle_id.strip() or None
        report = await self.list_windows_report(bundle_id=bid_filter)
        exp_bid_low = (expected.bundle_id or "").strip().lower()

        same_bundle = [w for w in report.windows if not exp_bid_low or w.bundle_id.strip().lower() == exp_bid_low]
        same_proc = [w for w in same_bundle if w.pid == expected.pid]
        other_pid = [w for w in same_bundle if w.pid is not None and w.pid != expected.pid]

        matches: list[WindowInfo] = []
        for w in same_proc:
            if not w.ax_available or w.identity_ambiguous:
                continue
            if expected.identity_source == "cg_window_id_correlated":
                if (
                    expected.cg_window_id is not None
                    and w.cg_window_id == expected.cg_window_id
                    and w.native_window_id == expected.native_window_id
                    and w.identity_source == "cg_window_id_correlated"
                ):
                    matches.append(w)
            elif (
                expected.identity_source == "ax_identifier"
                and w.native_window_id == expected.native_window_id
                and w.identity_source == "ax_identifier"
            ):
                matches.append(w)

        if len(matches) > 1:
            return None, "duplicate_native_window_id"
        if len(matches) == 1:
            win = matches[0]
            ok, reason = validate_mutation_identity(
                expected,
                win,
                expected_role=expected_role,
                expected_subrole=expected_subrole,
                expected_category=expected_category,
            )
            return (win, "ok") if ok else (None, reason)

        # No unique match found: distinguish stale PID, ambiguity, replacement, and closure honestly.
        if not same_proc:
            if other_pid:
                return None, "stale_process_id"
            if exp_bid_low and self._running_apps_fn is not None:
                running_matches = [
                    a for a in self._running_apps_fn() if a.running and a.bundle_id.strip().lower() == exp_bid_low
                ]
                if running_matches and all(a.pid != expected.pid for a in running_matches):
                    return None, "stale_process_id"
            return None, "window_disappeared"

        if expected.ax_identifier:
            for w in same_proc:
                if w.ax_available and w.ax_identifier == expected.ax_identifier and w.identity_ambiguous:
                    return None, self._identity_errors.get(w.window_id) or "duplicate_native_window_id"
        for w in same_proc:
            if w.ax_available and w.identity_ambiguous:
                if not expected_category or w.surface_category == expected_category:
                    return None, self._identity_errors.get(w.window_id) or "ambiguous_window_identity"
        if expected.enumeration_index is not None:
            for w in same_proc:
                if w.ax_available and w.enumeration_index == expected.enumeration_index:
                    if (
                        (expected_role and w.ax_role != expected_role)
                        or (expected_subrole and w.ax_subrole != expected_subrole)
                        or (expected_category and w.surface_category != expected_category)
                    ):
                        return None, "identity_mismatch"
                    if w.native_window_id and w.native_window_id != expected.native_window_id:
                        return None, "native_window_id_mismatch"
                    return None, "missing_native_window_identity"
        return None, "window_disappeared"

    def _require_ref(self, window_id: str) -> Any:
        entry = self._element_refs.get(window_id)
        if entry is None:
            raise LookupError(f"window disappeared: {window_id}")
        return entry[2]

    def _require_ref_checked(self, window_id: str, fresh: WindowInfo) -> Any:
        entry = self._element_refs.get(window_id)
        if entry is None:
            raise LookupError(f"window disappeared: {window_id}")
        ref_bid, ref_pid, welem = entry
        if ref_bid.strip().lower() != fresh.bundle_id.strip().lower():
            raise AXOperationError(
                operation="identity_check",
                error_code="stale_target",
                reason="window bundle_id drifted before execution",
            )
        if fresh.pid is not None and ref_pid != fresh.pid:
            raise AXOperationError(
                operation="identity_check",
                error_code="stale_process_id",
                reason="window PID drifted before execution",
            )
        return welem

    def _raise_if_ax_failed(self, res: AXAttrResult, *, operation: str) -> None:
        if res.ok:
            return
        raise AXOperationError(
            operation=operation,
            error_code=res.error_code or "ax_error",
            ax_error_code=res.ax_error_code,
            error_name=res.error_name,
            reason=res.reason,
        )

    async def _set_minimized(
        self,
        window_id: str,
        *,
        minimized: bool,
        expected_bundle_id: str = "",
        expected_pid: int | None = None,
        live_gate: Any = None,
        token_id: str = "",
        cancellation_token: Any = None,
    ) -> WindowInfo:
        op_id = "window.minimize" if minimized else "window.restore"
        self._require_mutations_allowed()
        if cancellation_token is not None:
            cancellation_token.check()
        if not self._trusted():
            raise AXOperationError(
                operation=op_id,
                error_code="ax_api_disabled",
                ax_error_code=-25211,
                error_name="kAXErrorAPIDisabled",
                reason="accessibility permission unavailable",
            )
        AS = self._as()
        win = await self.get_window(window_id)
        if win is None:
            raise LookupError(f"window disappeared: {window_id}")
        if not win.ax_available:
            raise AXOperationError(
                operation=op_id,
                error_code=win.error_code or "ax_unavailable",
                ax_error_code=win.ax_error_code,
                reason="window accessibility unavailable",
            )
        if expected_bundle_id and win.bundle_id.strip().lower() != expected_bundle_id.strip().lower():
            raise AXOperationError(
                operation=op_id,
                error_code="stale_target",
                reason="application bundle_id does not match approved target",
            )
        if expected_pid is not None and win.pid != expected_pid:
            raise AXOperationError(
                operation=op_id,
                error_code="stale_process_id",
                reason="process PID does not match approved target",
            )
        welem = self._require_ref_checked(window_id, win)
        # M2.8.1: re-read AXFullScreen immediately before minimize (never before restore unless evidenced).
        # Runs BEFORE consuming the one-use LiveInteractionGate token so refused ops preserve tokens.
        if minimized:
            fs_res = self._read_fullscreen_result(AS, welem)
            if not fs_res.ok:
                raise AXOperationError(
                    operation=op_id,
                    error_code="fullscreen_state_unavailable",
                    ax_error_code=fs_res.ax_error_code,
                    error_name=fs_res.error_name,
                    reason=(
                        f"refusing {op_id}: AXFullScreen unavailable for {window_id} "
                        f"(bundle_id={win.bundle_id}, pid={win.pid}): {fs_res.reason}"
                    ),
                )
            if fs_res.value is True:
                raise AXOperationError(
                    operation=op_id,
                    error_code="window_is_fullscreen",
                    ax_error_code=0,
                    error_name="kAXErrorSuccess",
                    reason=(
                        f"refusing {op_id}: window {window_id} (bundle_id={win.bundle_id}, pid={win.pid}) "
                        "is in macOS full-screen mode"
                    ),
                )
        settable_res = self._is_settable_result(AS, welem, "AXMinimized")
        self._raise_if_ax_failed(settable_res, operation=op_id)
        if not settable_res.value:
            raise AXOperationError(
                operation=op_id,
                error_code="ax_attribute_not_settable",
                reason="AXMinimized is not settable on target window",
            )
        # If a LiveInteractionGate is supplied, atomically consume its single-use token right before mutation.
        if live_gate is not None:
            allowed, gate_reason = live_gate.consume_and_authorize(
                token_id=token_id,
                window=win,
                operation=op_id,
                cancellation_token=cancellation_token,
            )
            if not allowed:
                raise AXOperationError(
                    operation=op_id,
                    error_code=gate_reason,
                    reason=f"live interaction gate refused {op_id}: {gate_reason}",
                )
        set_res = self._set_attr_result(AS, welem, "AXMinimized", bool(minimized))
        self._raise_if_ax_failed(set_res, operation=op_id)
        refreshed = await self.get_window(window_id)
        if refreshed is None:
            raise LookupError(f"window disappeared: {window_id}")
        return refreshed

    async def execute_supervised_minimize(
        self,
        window_id: str,
        *,
        live_gate: Any,
        token_id: str,
        expected_bundle_id: str = "",
        expected_pid: int | None = None,
        cancellation_token: Any = None,
    ) -> dict[str, Any]:
        """Execute one gated, verified `window.minimize` with zero mouse/keyboard fallback."""
        return await self._execute_supervised_minimized(
            window_id,
            minimized=True,
            live_gate=live_gate,
            token_id=token_id,
            expected_bundle_id=expected_bundle_id,
            expected_pid=expected_pid,
            cancellation_token=cancellation_token,
        )

    async def execute_supervised_restore(
        self,
        window_id: str,
        *,
        live_gate: Any,
        token_id: str,
        expected_bundle_id: str = "",
        expected_pid: int | None = None,
        cancellation_token: Any = None,
    ) -> dict[str, Any]:
        """Execute one gated, verified `window.restore` with zero mouse/keyboard fallback."""
        return await self._execute_supervised_minimized(
            window_id,
            minimized=False,
            live_gate=live_gate,
            token_id=token_id,
            expected_bundle_id=expected_bundle_id,
            expected_pid=expected_pid,
            cancellation_token=cancellation_token,
        )

    async def execute_supervised_minimize_by_identity(
        self,
        expected: WindowIdentity,
        *,
        live_gate: Any,
        token_id: str,
        expected_role: str = "",
        expected_subrole: str = "",
        expected_category: str = "",
        cancellation_token: Any = None,
    ) -> dict[str, Any]:
        """Execute one gated, verified `window.minimize` resolved by stable runtime identity."""
        return await self._execute_supervised_minimized_by_identity(
            expected,
            minimized=True,
            live_gate=live_gate,
            token_id=token_id,
            expected_role=expected_role,
            expected_subrole=expected_subrole,
            expected_category=expected_category,
            cancellation_token=cancellation_token,
        )

    async def execute_supervised_restore_by_identity(
        self,
        expected: WindowIdentity,
        *,
        live_gate: Any,
        token_id: str,
        expected_role: str = "",
        expected_subrole: str = "",
        expected_category: str = "",
        cancellation_token: Any = None,
    ) -> dict[str, Any]:
        """Execute one gated, verified `window.restore` resolved by stable runtime identity."""
        return await self._execute_supervised_minimized_by_identity(
            expected,
            minimized=False,
            live_gate=live_gate,
            token_id=token_id,
            expected_role=expected_role,
            expected_subrole=expected_subrole,
            expected_category=expected_category,
            cancellation_token=cancellation_token,
        )

    async def _execute_supervised_minimized_by_identity(
        self,
        expected: WindowIdentity,
        *,
        minimized: bool,
        live_gate: Any,
        token_id: str,
        expected_role: str = "",
        expected_subrole: str = "",
        expected_category: str = "",
        cancellation_token: Any = None,
    ) -> dict[str, Any]:
        op_id = "window.minimize" if minimized else "window.restore"
        refused_prefixes = (
            "token_",
            "bundle_",
            "window_",
            "fullscreen_",
            "operation_",
            "disallowed_",
            "live_gate_",
            "stale_",
            "ambiguous_",
            "cg_correlation_",
            "duplicate_native_",
            "missing_native_",
            "native_window_id_",
            "enumeration_index_",
            "identity_mismatch",
            "cancelled",
            "unknown_token",
        )
        try:
            self._require_mutations_allowed()
            if cancellation_token is not None:
                cancellation_token.check()
            if not self._trusted():
                raise AXOperationError(
                    operation=op_id,
                    error_code="ax_api_disabled",
                    ax_error_code=-25211,
                    error_name="kAXErrorAPIDisabled",
                    reason="accessibility permission unavailable",
                )
            AS = self._as()
            # Steps 1-6: Re-resolve current process + native window identity + role/subrole/category.
            win, resolve_err = await self.resolve_current_window_by_identity(
                expected,
                expected_role=expected_role,
                expected_subrole=expected_subrole,
                expected_category=expected_category,
            )
            if win is None:
                raise AXOperationError(
                    operation=op_id,
                    error_code=resolve_err,
                    reason=f"refusing {op_id}: identity revalidation failed ({resolve_err})",
                )
            welem = self._require_ref_checked(win.window_id, win)
            # Step 7: Re-read AXFullScreen immediately before minimize (preserves M2.8.1; runs before token consume).
            if minimized:
                fs_res = self._read_fullscreen_result(AS, welem)
                if not fs_res.ok:
                    raise AXOperationError(
                        operation=op_id,
                        error_code="fullscreen_state_unavailable",
                        ax_error_code=fs_res.ax_error_code,
                        error_name=fs_res.error_name,
                        reason=(
                            f"refusing {op_id}: AXFullScreen unavailable for native_window_id={win.native_window_id} "
                            f"(bundle_id={win.bundle_id}, pid={win.pid}): {fs_res.reason}"
                        ),
                    )
                if fs_res.value is True:
                    raise AXOperationError(
                        operation=op_id,
                        error_code="window_is_fullscreen",
                        ax_error_code=0,
                        error_name="kAXErrorSuccess",
                        reason=(
                            f"refusing {op_id}: window native_window_id={win.native_window_id} "
                            f"(bundle_id={win.bundle_id}, pid={win.pid}) is in macOS full-screen mode"
                        ),
                    )
            settable_res = self._is_settable_result(AS, welem, "AXMinimized")
            self._raise_if_ax_failed(settable_res, operation=op_id)
            if not settable_res.value:
                raise AXOperationError(
                    operation=op_id,
                    error_code="ax_attribute_not_settable",
                    reason="AXMinimized is not settable on target window",
                )
            # Step 8: Atomically validate and consume single-use token bound to resolved native target.
            allowed, gate_reason = live_gate.consume_and_authorize(
                token_id=token_id,
                window=win,
                operation=op_id,
                cancellation_token=cancellation_token,
            )
            if not allowed:
                raise AXOperationError(
                    operation=op_id,
                    error_code=gate_reason,
                    reason=f"live interaction gate refused {op_id}: {gate_reason}",
                )
            # Step 9: Execute single AX write and verify postcondition by stable runtime identity.
            set_res = self._set_attr_result(AS, welem, "AXMinimized", bool(minimized))
            self._raise_if_ax_failed(set_res, operation=op_id)
            after, post_err = await self.resolve_current_window_by_identity(
                expected,
                expected_role=expected_role,
                expected_subrole=expected_subrole,
                expected_category=expected_category,
            )
            if after is None:
                return {
                    "ok": False,
                    "status": "verification_failed",
                    "operation": op_id,
                    "native_window_id": expected.native_window_id,
                    "bundle_id": expected.bundle_id,
                    "pid": expected.pid,
                    "error_code": post_err or "window_disappeared",
                    "ax_error_code": 0,
                    "error_name": "kAXErrorSuccess",
                    "reason": f"post-action re-resolution failed ({post_err})",
                    "verified": False,
                }
            ok = (after.minimized is True and not after.focused) if minimized else (after.minimized is False)
            return {
                "ok": ok,
                "status": "succeeded" if ok else "verification_failed",
                "operation": op_id,
                "verified": ok,
                "error_code": "" if ok else ("minimize_state_mismatch" if minimized else "restore_state_mismatch"),
                "ax_error_code": 0,
                "error_name": "kAXErrorSuccess",
                "window": after.to_dict(),
            }
        except AXOperationError as exc:
            is_disappeared = exc.error_code == "window_disappeared"
            return {
                "ok": False,
                "status": "not_available"
                if is_disappeared
                else ("refused" if exc.error_code.startswith(refused_prefixes) else "not_available"),
                "operation": op_id,
                "native_window_id": expected.native_window_id,
                "bundle_id": expected.bundle_id,
                "pid": expected.pid,
                "error_code": exc.error_code,
                "ax_error_code": exc.ax_error_code,
                "error_name": exc.error_name,
                "reason": exc.reason,
                "verified": False,
            }
        except BackendDisabledError as exc:
            return {
                "ok": False,
                "status": "not_available",
                "operation": op_id,
                "error_code": "native_disabled",
                "ax_error_code": None,
                "error_name": "",
                "reason": str(exc),
                "verified": False,
            }
        except LookupError:
            return {
                "ok": False,
                "status": "not_available",
                "operation": op_id,
                "error_code": "window_disappeared",
                "ax_error_code": None,
                "error_name": "",
                "reason": "window disappeared",
                "verified": False,
            }
        except Exception as exc:
            if type(exc).__name__ == "CancellationError":
                return {
                    "ok": False,
                    "status": "cancelled",
                    "operation": op_id,
                    "error_code": "cancelled",
                    "ax_error_code": None,
                    "error_name": "",
                    "reason": str(exc),
                    "verified": False,
                }
            raise

    async def _execute_supervised_minimized(
        self,
        window_id: str,
        *,
        minimized: bool,
        live_gate: Any,
        token_id: str,
        expected_bundle_id: str = "",
        expected_pid: int | None = None,
        cancellation_token: Any = None,
    ) -> dict[str, Any]:
        op_id = "window.minimize" if minimized else "window.restore"
        try:
            after = await self._set_minimized(
                window_id,
                minimized=minimized,
                expected_bundle_id=expected_bundle_id,
                expected_pid=expected_pid,
                live_gate=live_gate,
                token_id=token_id,
                cancellation_token=cancellation_token,
            )
        except AXOperationError as exc:
            return {
                "ok": False,
                "status": "refused"
                if exc.error_code.startswith(
                    (
                        "token_",
                        "bundle_",
                        "window_",
                        "fullscreen_",
                        "operation_",
                        "disallowed_",
                        "live_gate_",
                        "stale_",
                        "ambiguous_",
                        "cg_correlation_",
                        "duplicate_native_",
                        "missing_native_",
                        "native_window_id_",
                        "enumeration_index_",
                        "identity_mismatch",
                        "cancelled",
                        "unknown_token",
                    )
                )
                else "not_available",
                "operation": op_id,
                "window_id": window_id,
                "bundle_id": expected_bundle_id,
                "pid": expected_pid,
                "error_code": exc.error_code,
                "ax_error_code": exc.ax_error_code,
                "error_name": exc.error_name,
                "reason": exc.reason,
                "verified": False,
            }
        except BackendDisabledError as exc:
            return {
                "ok": False,
                "status": "not_available",
                "operation": op_id,
                "error_code": "native_disabled",
                "ax_error_code": None,
                "error_name": "",
                "reason": str(exc),
                "verified": False,
            }
        except LookupError:
            return {
                "ok": False,
                "status": "not_available",
                "operation": op_id,
                "error_code": "window_disappeared",
                "ax_error_code": None,
                "error_name": "",
                "reason": "window disappeared",
                "verified": False,
            }
        except Exception as exc:
            if type(exc).__name__ == "CancellationError":
                return {
                    "ok": False,
                    "status": "cancelled",
                    "operation": op_id,
                    "error_code": "cancelled",
                    "ax_error_code": None,
                    "error_name": "",
                    "reason": str(exc),
                    "verified": False,
                }
            raise
        ok = (after.minimized is True and not after.focused) if minimized else (after.minimized is False)
        return {
            "ok": ok,
            "status": "succeeded" if ok else "verification_failed",
            "operation": op_id,
            "verified": ok,
            "error_code": "" if ok else ("minimize_state_mismatch" if minimized else "restore_state_mismatch"),
            "ax_error_code": 0,
            "error_name": "kAXErrorSuccess",
            "window": after.to_dict(),
        }

    async def focus(self, window_id: str) -> WindowInfo:
        self._require_mutations_allowed()
        if not self._trusted():
            raise PermissionError("accessibility permission unavailable")
        AS = self._as()
        win = await self.get_window(window_id)
        if win is None:
            raise LookupError(f"window disappeared: {window_id}")
        if not win.ax_available:
            raise PermissionError(f"window accessibility unavailable: {window_id}")
        welem = self._require_ref_checked(window_id, win)
        self._raise_if_ax_failed(self._set_attr_result(AS, welem, "AXMinimized", False), operation="window.focus")
        self._raise_if_ax_failed(self._perform_action_result(AS, welem, "AXRaise"), operation="window.focus")
        self._raise_if_ax_failed(self._set_attr_result(AS, welem, "AXMain", True), operation="window.focus")
        refreshed = await self.get_window(window_id)
        if refreshed is None:
            raise LookupError(f"window disappeared: {window_id}")
        return refreshed

    async def minimize(self, window_id: str) -> WindowInfo:
        return await self._set_minimized(window_id, minimized=True)

    async def restore(self, window_id: str) -> WindowInfo:
        return await self._set_minimized(window_id, minimized=False)

    async def move(self, window_id: str, x: int, y: int) -> WindowInfo:
        self._require_mutations_allowed()
        if not self._trusted():
            raise PermissionError("accessibility permission unavailable")
        AS = self._as()
        win = await self.get_window(window_id)
        if win is None:
            raise LookupError(f"window disappeared: {window_id}")
        if not win.ax_available:
            raise PermissionError(f"window accessibility unavailable: {window_id}")
        welem = self._require_ref_checked(window_id, win)
        fs_res = self._read_fullscreen_result(AS, welem)
        if not fs_res.ok:
            raise AXOperationError(
                operation="window.move",
                error_code="fullscreen_state_unavailable",
                ax_error_code=fs_res.ax_error_code,
                error_name=fs_res.error_name,
                reason=(
                    f"refusing window.move: AXFullScreen unavailable for {window_id} "
                    f"(bundle_id={win.bundle_id}, pid={win.pid}): {fs_res.reason}"
                ),
            )
        if fs_res.value is True:
            raise AXOperationError(
                operation="window.move",
                error_code="window_is_fullscreen",
                ax_error_code=0,
                error_name="kAXErrorSuccess",
                reason=(
                    f"refusing window.move: window {window_id} (bundle_id={win.bundle_id}, pid={win.pid}) "
                    "is in macOS full-screen mode"
                ),
            )
        pt = AS.AXValueCreate(AS.kAXValueCGPointType, (float(x), float(y)))
        self._raise_if_ax_failed(self._set_attr_result(AS, welem, "AXPosition", pt), operation="window.move")
        refreshed = await self.get_window(window_id)
        if refreshed is None:
            raise LookupError(f"window disappeared: {window_id}")
        return refreshed

    async def resize(self, window_id: str, width: int, height: int) -> WindowInfo:
        self._require_mutations_allowed()
        if not self._trusted():
            raise PermissionError("accessibility permission unavailable")
        AS = self._as()
        win = await self.get_window(window_id)
        if win is None:
            raise LookupError(f"window disappeared: {window_id}")
        if not win.ax_available:
            raise PermissionError(f"window accessibility unavailable: {window_id}")
        welem = self._require_ref_checked(window_id, win)
        sz = AS.AXValueCreate(AS.kAXValueCGSizeType, (float(width), float(height)))
        self._raise_if_ax_failed(self._set_attr_result(AS, welem, "AXSize", sz), operation="window.resize")
        refreshed = await self.get_window(window_id)
        if refreshed is None:
            raise LookupError(f"window disappeared: {window_id}")
        return refreshed


class NativeMacFinderBackend:
    """`FinderBackend` using `NSWorkspace.activateFileViewerSelectingURLs_` (opt-in)."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        approved_roots: tuple[Path, ...] = DEFAULT_APPROVED_ROOTS,
        reveal_fn: Callable[[str], bool] | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self._roots = tuple(Path(r) for r in approved_roots)
        self._reveal_fn = reveal_fn
        self._revealed: set[str] = set()

    def _require_enabled(self) -> None:
        if not self.enabled:
            raise BackendDisabledError("native macOS Finder backend is disabled")

    async def reveal(self, path: str) -> dict[str, Any]:
        self._require_enabled()
        err = validate_safe_path(path, approved_roots=self._roots)
        if err is not None:
            return {"revealed": False, "error_code": "unsafe_path", "message": err}
        if self._reveal_fn is not None:
            ok = bool(self._reveal_fn(path))
        else:
            from AppKit import NSWorkspace
            from Foundation import NSURL

            ws = NSWorkspace.sharedWorkspace()
            url = NSURL.fileURLWithPath_(path)
            ws.activateFileViewerSelectingURLs_([url])
            ok = True
        if ok:
            self._revealed.add(path)
        return {"revealed": ok, "path": path}

    async def was_revealed(self, path: str) -> bool:
        return path in self._revealed


def build_m25_registry(
    *,
    enable_native: bool = False,
    allow_window_mutations: bool = False,
    approved_roots: tuple[Path, ...] = DEFAULT_APPROVED_ROOTS,
    authorizer: AuthorizationAdapter | None = None,
) -> ToolRegistry:
    """Build a ToolRegistry with native adapters and window mutations DISABLED by default."""
    from . import build_m2_registry

    app_b = NativeMacAppBackend(enabled=enable_native)
    win_b = NativeMacWindowAXBackend(enabled=enable_native, allow_mutations=allow_window_mutations)
    finder_b = NativeMacFinderBackend(enabled=enable_native, approved_roots=approved_roots)
    return build_m2_registry(
        app_backend=app_b,
        window_backend=win_b,
        finder_backend=finder_b,
        approved_roots=approved_roots,
        authorizer=authorizer,
    )


__all__ = [
    "AXAttrResult",
    "AXOperationError",
    "BackendDisabledError",
    "NativeMacAppBackend",
    "NativeMacFinderBackend",
    "NativeMacWindowAXBackend",
    "build_m25_registry",
]
