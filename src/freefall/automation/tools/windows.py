"""Typed semantic window management tools via Accessibility API abstraction.

Tools: `window.list`, `window.focus`, `window.minimize`, `window.restore`,
`window.move`, `window.resize`. Mission Control and Spaces remain deferred.
Never assumes window titles are unique and never guesses screen coordinates.
"""

from __future__ import annotations

import unicodedata
from typing import Any

from ..contracts import (
    ALL_MODES,
    ActionRequest,
    CancellationToken,
    ParamSpec,
    ToolSpec,
    VerificationResult,
)
from ..registry import ToolRegistry
from .apps import normalize_app_name
from .backends import (
    DEFAULT_DISCOVERY_LIMITATION,
    WINDOW_CATEGORIES,
    WindowAXBackend,
    WindowInfo,
    group_windows_by_category,
)
from .window_classify import select_window

_ACTING_MODES = frozenset({"dry-run", "background", "drive"})


def _norm(value: str) -> str:
    return unicodedata.normalize("NFC", value).strip().lower()


def _fresh_identity_matches(orig: WindowInfo, fresh: WindowInfo) -> bool:
    """Revalidate process/app identity and surface classification before acting."""
    if _norm(fresh.bundle_id) != _norm(orig.bundle_id):
        return False
    if orig.pid is not None and fresh.pid is not None and fresh.pid != orig.pid:
        return False
    if orig.process_key != fresh.process_key:
        return False
    if fresh.surface_category != orig.surface_category or fresh.surface_subtype != orig.surface_subtype:
        return False
    return True


async def _resolve_window(
    backend: WindowAXBackend,
    *,
    window_id: str = "",
    bundle_id: str = "",
    display_name: str = "",
    title: str = "",
    role: str = "",
    subrole: str = "",
    category: str = "",
    subtype: str = "",
    prefer_focused: bool = False,
) -> tuple[WindowInfo | None, str, list[WindowInfo]]:
    if not await backend.is_ax_available():
        return None, "ax_unavailable", []
    wid = (window_id or "").strip()
    bid = (bundle_id or "").strip()
    name = (display_name or "").strip()
    ttl = (title or "").strip()
    if not any((wid, ttl, role, subrole, category, subtype)):
        return None, "missing_window_identifier", []
    if wid:
        # Direct ID fetch first, then run exact `select_window()` checks for consistency.
        win = await backend.get_window(wid)
        if win is None:
            return None, "window_not_found", []
        if bid and _norm(win.bundle_id) != _norm(bid):
            return None, "window_app_mismatch", [win]
        if ttl and normalize_app_name(win.title) != normalize_app_name(ttl):
            return None, "window_title_mismatch", [win]
        candidates = [win]
    else:
        candidates = await backend.list_windows(bundle_id=bid or None)
    sel = select_window(
        candidates,
        window_id=wid,
        bundle_id=bid,
        display_name=name,
        title=ttl,
        role=role,
        subrole=subrole,
        category=category,
        subtype=subtype,
        prefer_focused=prefer_focused,
    )
    if sel.status == "selected" and sel.window is not None:
        return sel.window, "", []
    if sel.status == "incomplete_ax":
        return None, "ax_unavailable", list(sel.candidates)
    if sel.status == "not_found":
        code = "non_document_surface_excluded" if sel.reason == "non_document_surface_excluded" else "window_not_found"
        return None, code, list(sel.candidates)
    if sel.reason == "missing_selection_criteria":
        return None, "missing_window_identifier", []
    return None, sel.reason or "clarification_required", list(sel.candidates)


def _win_err(code: str, matches: list[WindowInfo]) -> dict[str, Any]:
    return {
        "ok": False,
        "error_code": code,
        "candidates": [{"window_id": w.window_id, "bundle_id": w.bundle_id, "title": w.title} for w in matches],
    }


def _win_preview(spec: ToolSpec, args: dict[str, Any]) -> str:
    ref = args.get("window_id") or args.get("title") or "<unspecified>"
    return f"[dry-run] {spec.tool_id} window={ref!r} bundle_id={args.get('bundle_id', '')!r}"


class WindowStateVerifier:
    """Re-reads the AX window after execution to confirm the intended state."""

    def __init__(self, backend: WindowAXBackend, op: str, *, tolerance_px: int = 0) -> None:
        self._backend = backend
        self._op = op
        self._tolerance_px = max(0, int(tolerance_px))

    async def verify(
        self,
        request: ActionRequest,
        raw_output: dict[str, Any],
        token: CancellationToken,
    ) -> VerificationResult:
        token.check()
        if not raw_output.get("ok"):
            return VerificationResult(
                ok=False,
                code=str(raw_output.get("error_code") or "window_operation_failed"),
                message=str(raw_output.get("error_code") or "window operation failed"),
                observed=raw_output,
            )
        wid = str((raw_output.get("window") or {}).get("window_id") or "")
        if not wid:
            return VerificationResult(ok=False, code="missing_window_id", message="missing window_id in result")
        current = await self._backend.get_window(wid)
        if current is None:
            return VerificationResult(ok=False, code="window_disappeared", message=f"window {wid} disappeared")
        if self._op == "focus":
            ok = current.focused and not current.minimized
        elif self._op == "minimize":
            ok = current.minimized and not current.focused
        elif self._op == "restore":
            ok = not current.minimized
        elif self._op == "move":
            tol = (
                int(request.expected_state.get("tolerance_px", self._tolerance_px))
                if request.expected_state
                else self._tolerance_px
            )
            ok = abs(current.x - request.arguments["x"]) <= tol and abs(current.y - request.arguments["y"]) <= tol
        elif self._op == "resize":
            tol = (
                int(request.expected_state.get("tolerance_px", self._tolerance_px))
                if request.expected_state
                else self._tolerance_px
            )
            ok = (
                abs(current.width - request.arguments["width"]) <= tol
                and abs(current.height - request.arguments["height"]) <= tol
            )
        else:
            ok = False
        return VerificationResult(
            ok=ok,
            code="verified" if ok else f"{self._op}_state_mismatch",
            message=f"window {self._op} verified" if ok else f"window state did not reflect {self._op}",
            observed=current.to_dict(),
        )


def register_window_tools(registry: ToolRegistry, backend: WindowAXBackend) -> None:
    """Register all 6 semantic AX window tools on `registry`."""
    ref_params = (
        ParamSpec("window_id", "str", "Stable window identifier (preferred)", required=False, default="", max_len=128),
        ParamSpec("bundle_id", "str", "Optional owning app bundle_id filter", required=False, default="", max_len=256),
        ParamSpec("display_name", "str", "Optional exact normalized app name", required=False, default="", max_len=128),
        ParamSpec("title", "str", "Exact window title (fails if ambiguous)", required=False, default="", max_len=256),
        ParamSpec("role", "str", "Optional exact AXRole filter", required=False, default="", max_len=64),
        ParamSpec("subrole", "str", "Optional exact AXSubrole filter", required=False, default="", max_len=64),
        ParamSpec("category", "str", "Optional surface category filter", required=False, default="", max_len=64),
        ParamSpec("subtype", "str", "Optional surface subtype filter", required=False, default="", max_len=64),
        ParamSpec(
            "prefer_focused",
            "bool",
            "Break ambiguity only if exactly one match is focused",
            required=False,
            default=False,
        ),
    )

    async def handle_list(req: ActionRequest, token: CancellationToken) -> dict[str, Any]:
        token.check()
        category = str(req.arguments["category"] or "").strip()
        if category and category not in WINDOW_CATEGORIES:
            return {"ok": False, "error_code": "invalid_category", "windows": []}
        display_name = str(req.arguments["display_name"] or "").strip()
        regular_only = bool(req.arguments["regular_only"])
        if not await backend.is_ax_available():
            empty_cats, empty_counts = group_windows_by_category([])
            return {
                "ok": False,
                "error_code": "ax_unavailable",
                "discovery_status": "permission_required",
                "windows": [],
                "all_windows": [],
                "categories": empty_cats,
                "category_counts": empty_counts,
                "count": 0,
                "windows_exposed": 0,
                "accessible_count": 0,
                "unavailable_count": 0,
                "filtered_out_count": 0,
                "partial": False,
                "permission_blocked": True,
                "regular_only": regular_only,
                "filtered_apps_count": 0,
                "filtered_by_policy": {},
                "discovered_by_policy": {},
                "window_scope": "ax_exposed_only",
                "space_visibility": "unavailable",
                "global_window_presence": "unknown",
                "discovery_limitation": DEFAULT_DISCOVERY_LIMITATION,
            }
        bid = req.arguments["bundle_id"] or None
        if hasattr(backend, "list_windows_report"):
            if regular_only:
                report = await backend.list_windows_report(bundle_id=bid, regular_only=True)
            else:
                report = await backend.list_windows_report(bundle_id=bid)
            token.check()
            payload = report.to_output_dict()
        else:
            wins = await backend.list_windows(bundle_id=bid)
            token.check()
            filtered_apps_count = 0
            filtered_by_policy: dict[str, int] = {}
            discovered_by_policy: dict[str, int] = {}
            if wins:
                seen_apps: dict[str, str] = {}
                for w in wins:
                    pk = w.process_key
                    if pk not in seen_apps:
                        pol = (w.activation_policy or "").strip().lower() or "unknown"
                        seen_apps[pk] = pol
                        discovered_by_policy[pol] = discovered_by_policy.get(pol, 0) + 1
                if regular_only:
                    kept_wins: list[WindowInfo] = []
                    excluded_apps: set[str] = set()
                    for w in wins:
                        pol = seen_apps[w.process_key]
                        if pol == "regular":
                            kept_wins.append(w)
                        else:
                            excluded_apps.add(w.process_key)
                    for pk in excluded_apps:
                        pol = seen_apps[pk]
                        filtered_by_policy[pol] = filtered_by_policy.get(pol, 0) + 1
                    filtered_apps_count = len(excluded_apps)
                    wins = kept_wins
            serialized = [w.to_dict() for w in wins]
            categories, category_counts = group_windows_by_category(serialized)
            acc = sum(1 for w in wins if w.ax_available)
            unav = len(wins) - acc
            partial = acc > 0 and unav > 0
            ok = not (wins and acc == 0)
            payload = {
                "ok": ok,
                "discovery_status": (
                    "unavailable" if not ok else ("partial" if partial else ("ok" if acc > 0 else "no_windows"))
                ),
                "windows": serialized,
                "all_windows": list(serialized),
                "categories": categories,
                "category_counts": category_counts,
                "count": len(serialized),
                "windows_exposed": acc,
                "accessible_count": acc,
                "unavailable_count": unav,
                "filtered_out_count": 0,
                "partial": partial,
                "permission_blocked": False,
                "regular_only": regular_only,
                "filtered_apps_count": filtered_apps_count,
                "filtered_by_policy": filtered_by_policy,
                "discovered_by_policy": discovered_by_policy,
                "window_scope": "ax_exposed_only",
                "space_visibility": "active_space_or_ax_exposed",
                "global_window_presence": "unknown",
                "discovery_limitation": DEFAULT_DISCOVERY_LIMITATION,
            }
            if not ok:
                payload["error_code"] = "ax_windows_unavailable"

        # Optional semantic filtering never discards `all_windows` or `categories`.
        if category or display_name:
            want_name = normalize_app_name(display_name) if display_name else ""
            base_all = payload["all_windows"]
            filtered = [
                w
                for w in base_all
                if (not category or w.get("surface_category") == category)
                and (not want_name or normalize_app_name(str(w.get("app_name") or "")) == want_name)
            ]
            payload["windows"] = filtered
            payload["count"] = len(filtered)
            payload["filtered_out_count"] = len(base_all) - len(filtered)
            if payload.get("ok") and not filtered:
                payload["discovery_status"] = "no_windows"
        return payload

    registry.register(
        ToolSpec(
            tool_id="window.list",
            description="List windows exposed through macOS Accessibility with classification, geometry, and state.",
            params=(
                ParamSpec("bundle_id", "str", "Filter to one app bundle_id", required=False, default="", max_len=256),
                ParamSpec(
                    "display_name",
                    "str",
                    "Filter to exact normalized app name",
                    required=False,
                    default="",
                    max_len=128,
                ),
                ParamSpec(
                    "regular_only",
                    "bool",
                    "Filter to regular user-facing apps (NSApplicationActivationPolicyRegular)",
                    required=False,
                    default=False,
                ),
                ParamSpec(
                    "category",
                    "str",
                    "Optional surface category filter (all_windows preserved)",
                    required=False,
                    default="",
                    max_len=64,
                ),
            ),
            safety="read_only",
            allowed_modes=ALL_MODES,
            requires_permissions=("accessibility",),
            default_timeout_s=5.0,
        ),
        handle_list,
        preview_fn=_win_preview,
    )

    async def _run_simple(req: ActionRequest, token: CancellationToken, op: str) -> dict[str, Any]:
        token.check()
        win, err, matches = await _resolve_window(
            backend,
            window_id=req.arguments["window_id"],
            bundle_id=req.arguments["bundle_id"],
            display_name=req.arguments["display_name"],
            title=req.arguments["title"],
            role=req.arguments["role"],
            subrole=req.arguments["subrole"],
            category=req.arguments["category"],
            subtype=req.arguments["subtype"],
            prefer_focused=bool(req.arguments["prefer_focused"]),
        )
        if win is None:
            return _win_err(err, matches)
        # Re-check existence, identity, classification, and availability immediately prior to acting.
        fresh = await backend.get_window(win.window_id)
        if fresh is None:
            return {"ok": False, "error_code": "window_disappeared", "window_id": win.window_id}
        if not fresh.ax_available:
            return {"ok": False, "error_code": "ax_unavailable", "window_id": win.window_id}
        if not _fresh_identity_matches(win, fresh):
            return {"ok": False, "error_code": "stale_target", "window_id": win.window_id}
        if op == "minimize" and fresh.fullscreen is True:
            return {
                "ok": False,
                "error_code": "window_is_fullscreen",
                "window_id": fresh.window_id,
                "bundle_id": fresh.bundle_id,
                "pid": fresh.pid,
                "fullscreen": True,
                "message": f"Cannot minimize full-screen window {fresh.window_id}",
            }
        token.check()
        try:
            if op == "focus":
                if fresh.focused and not fresh.minimized:
                    return {"ok": True, "idempotent": True, "window": fresh.to_dict()}
                updated = await backend.focus(fresh.window_id)
            elif op == "minimize":
                if fresh.minimized and not fresh.focused:
                    return {"ok": True, "idempotent": True, "window": fresh.to_dict()}
                updated = await backend.minimize(fresh.window_id)
            else:
                if not fresh.minimized:
                    return {"ok": True, "idempotent": True, "window": fresh.to_dict()}
                updated = await backend.restore(fresh.window_id)
        except Exception as exc:
            if hasattr(exc, "ax_error_code") and hasattr(exc, "error_code"):
                return {
                    "ok": False,
                    "error_code": exc.error_code,
                    "ax_error_code": exc.ax_error_code,
                    "error_name": getattr(exc, "error_name", ""),
                    "message": getattr(exc, "reason", str(exc)),
                }
            raise
        token.check()
        return {"ok": True, "idempotent": False, "window": updated.to_dict()}

    for op, desc in (
        ("focus", "Focus a specific window identified by window_id or unique exact title."),
        ("minimize", "Minimize a specific window without closing it."),
        ("restore", "Restore a minimized window."),
    ):
        registry.register(
            ToolSpec(
                tool_id=f"window.{op}",
                description=desc,
                params=ref_params,
                safety="reversible",
                allowed_modes=_ACTING_MODES,
                requires_permissions=("accessibility",),
                default_timeout_s=5.0,
                requires_verification=True,
            ),
            (lambda _op: lambda req, tok: _run_simple(req, tok, _op))(op),
            verifier=WindowStateVerifier(backend, op),
            preview_fn=_win_preview,
        )

    async def handle_move(req: ActionRequest, token: CancellationToken) -> dict[str, Any]:
        token.check()
        win, err, matches = await _resolve_window(
            backend,
            window_id=req.arguments["window_id"],
            bundle_id=req.arguments["bundle_id"],
            display_name=req.arguments["display_name"],
            title=req.arguments["title"],
            role=req.arguments["role"],
            subrole=req.arguments["subrole"],
            category=req.arguments["category"],
            subtype=req.arguments["subtype"],
            prefer_focused=bool(req.arguments["prefer_focused"]),
        )
        if win is None:
            return _win_err(err, matches)
        fresh = await backend.get_window(win.window_id)
        if fresh is None:
            return {"ok": False, "error_code": "window_disappeared", "window_id": win.window_id}
        if not fresh.ax_available:
            return {"ok": False, "error_code": "ax_unavailable", "window_id": win.window_id}
        if not _fresh_identity_matches(win, fresh):
            return {"ok": False, "error_code": "stale_target", "window_id": win.window_id}
        if fresh.fullscreen is True:
            return {
                "ok": False,
                "error_code": "window_is_fullscreen",
                "window_id": fresh.window_id,
                "bundle_id": fresh.bundle_id,
                "pid": fresh.pid,
                "fullscreen": True,
                "message": f"Cannot move full-screen window {fresh.window_id}",
            }
        if not fresh.movable:
            return {"ok": False, "error_code": "window_not_movable", "window": fresh.to_dict()}
        token.check()
        try:
            updated = await backend.move(fresh.window_id, req.arguments["x"], req.arguments["y"])
        except Exception as exc:
            if hasattr(exc, "ax_error_code") and hasattr(exc, "error_code"):
                return {
                    "ok": False,
                    "error_code": exc.error_code,
                    "ax_error_code": exc.ax_error_code,
                    "error_name": getattr(exc, "error_name", ""),
                    "message": getattr(exc, "reason", str(exc)),
                }
            raise
        token.check()
        return {"ok": True, "window": updated.to_dict()}

    registry.register(
        ToolSpec(
            tool_id="window.move",
            description="Move an Accessibility window to explicit target coordinates (verified).",
            params=(
                *ref_params,
                ParamSpec("x", "int", "Target X coordinate (pt)", min_value=-16384, max_value=16384),
                ParamSpec("y", "int", "Target Y coordinate (pt)", min_value=-16384, max_value=16384),
            ),
            safety="reversible",
            allowed_modes=_ACTING_MODES,
            requires_permissions=("accessibility",),
            default_timeout_s=5.0,
            requires_verification=True,
        ),
        handle_move,
        verifier=WindowStateVerifier(backend, "move"),
        preview_fn=_win_preview,
    )

    async def handle_resize(req: ActionRequest, token: CancellationToken) -> dict[str, Any]:
        token.check()
        win, err, matches = await _resolve_window(
            backend,
            window_id=req.arguments["window_id"],
            bundle_id=req.arguments["bundle_id"],
            display_name=req.arguments["display_name"],
            title=req.arguments["title"],
            role=req.arguments["role"],
            subrole=req.arguments["subrole"],
            category=req.arguments["category"],
            subtype=req.arguments["subtype"],
            prefer_focused=bool(req.arguments["prefer_focused"]),
        )
        if win is None:
            return _win_err(err, matches)
        fresh = await backend.get_window(win.window_id)
        if fresh is None:
            return {"ok": False, "error_code": "window_disappeared", "window_id": win.window_id}
        if not fresh.ax_available:
            return {"ok": False, "error_code": "ax_unavailable", "window_id": win.window_id}
        if not _fresh_identity_matches(win, fresh):
            return {"ok": False, "error_code": "stale_target", "window_id": win.window_id}
        if not fresh.resizable:
            return {"ok": False, "error_code": "window_not_resizable", "window": fresh.to_dict()}
        token.check()
        try:
            updated = await backend.resize(fresh.window_id, req.arguments["width"], req.arguments["height"])
        except Exception as exc:
            if hasattr(exc, "ax_error_code") and hasattr(exc, "error_code"):
                return {
                    "ok": False,
                    "error_code": exc.error_code,
                    "ax_error_code": exc.ax_error_code,
                    "error_name": getattr(exc, "error_name", ""),
                    "message": getattr(exc, "reason", str(exc)),
                }
            raise
        token.check()
        return {"ok": True, "window": updated.to_dict()}

    registry.register(
        ToolSpec(
            tool_id="window.resize",
            description="Resize an Accessibility window to explicit dimensions (verified).",
            params=(
                *ref_params,
                ParamSpec("width", "int", "Target width (pt)", min_value=50, max_value=16384),
                ParamSpec("height", "int", "Target height (pt)", min_value=50, max_value=16384),
            ),
            safety="reversible",
            allowed_modes=_ACTING_MODES,
            requires_permissions=("accessibility",),
            default_timeout_s=5.0,
            requires_verification=True,
        ),
        handle_resize,
        verifier=WindowStateVerifier(backend, "resize"),
        preview_fn=_win_preview,
    )
