"""Structured semantic targeting, safe geometry planning, and window action plans (M2.7).

Strictly offline / non-mutating:
- Reuses `window_classify.select_window()`, `apps.normalize_app_name()`, and M2 backends.
- Never stores raw AXUIElement references or invokes native macOS APIs.
- Never invents screen dimensions, window coordinates, or inactive-Space window counts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from .tools.apps import normalize_app_name
from .tools.backends import (
    DEFAULT_DISCOVERY_LIMITATION,
    AppBackend,
    AppIdentity,
    WindowAXBackend,
    WindowInfo,
)
from .tools.window_classify import WindowSelectionResult, select_window

TargetKind = Literal["app", "window", "dialog", "sheet", "panel", "ax_element"]
AppTargetState = Literal[
    "not_found",
    "not_running",
    "no_ax_windows",
    "ax_exposed",
    "global_unknown",
    "inaccessible",
    "ambiguous",
    "stale",
    "resolved",
]
GeometryOp = Literal["move_left", "move_right", "center", "maximize", "restore_geometry", "resize"]
PlanStage = Literal["proposal", "clarification_required", "blocked"]

_MIN_WINDOW_DIM = 50
_MAX_WINDOW_COORD = 16384


@dataclass(frozen=True)
class AppTarget:
    """Structured macOS application target identity (no raw handles)."""

    bundle_id: str = ""
    display_name: str = ""
    pid: int | None = None
    process_key: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_id": self.bundle_id,
            "display_name": self.display_name,
            "pid": self.pid,
            "process_key": self.process_key,
        }


@dataclass(frozen=True)
class WindowTarget:
    """Structured target description for window, dialog, sheet, panel, or future AX element."""

    target_kind: TargetKind = "window"
    window_id: str = ""
    app: AppTarget = field(default_factory=AppTarget)
    title: str = ""
    ax_role: str = ""
    ax_subrole: str = ""
    surface_category: str = ""
    surface_subtype: str = ""
    fullscreen: bool | None = None
    prefer_focused: bool = False
    ax_element_locator: str = ""
    expected_identity: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "target_kind": self.target_kind,
            "window_id": self.window_id,
            "app": self.app.to_dict(),
            "ax_role": self.ax_role,
            "ax_subrole": self.ax_subrole,
            "surface_category": self.surface_category,
            "surface_subtype": self.surface_subtype,
            "fullscreen": self.fullscreen,
            "prefer_focused": self.prefer_focused,
        }
        # Only include title/locator/expected_identity when explicitly supplied as match criteria.
        if self.title:
            out["title"] = self.title
        if self.ax_element_locator:
            out["ax_element_locator"] = self.ax_element_locator
        if self.expected_identity is not None:
            out["expected_identity"] = dict(self.expected_identity)
        return out


@dataclass(frozen=True)
class TargetResolution:
    """Honest resolution result distinguishing Space uncertainty, staleness, and AX errors."""

    app_state: AppTargetState
    app: AppIdentity | None = None
    window: WindowInfo | None = None
    selection: WindowSelectionResult | None = None
    windows_exposed: int = 0
    window_scope: str = "ax_exposed_only"
    space_visibility: str = "active_space_or_ax_exposed"
    global_window_presence: str = "unknown"
    discovery_limitation: str = DEFAULT_DISCOVERY_LIMITATION
    error_code: str = ""
    ax_error_code: int | None = None
    reason: str = ""
    clarification_question: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "app_state": self.app_state,
            "app": self.app.to_dict() if self.app is not None else None,
            "window": self.window.to_dict() if self.window is not None else None,
            "selection": self.selection.to_dict() if self.selection is not None else None,
            "windows_exposed": self.windows_exposed,
            "window_scope": self.window_scope,
            "space_visibility": self.space_visibility,
            "global_window_presence": self.global_window_presence,
            "discovery_limitation": self.discovery_limitation,
            "error_code": self.error_code,
            "ax_error_code": self.ax_error_code,
            "reason": self.reason,
            "clarification_question": self.clarification_question,
        }


async def _match_app(
    app_backend: AppBackend,
    app_target: AppTarget,
) -> tuple[AppIdentity | None, list[AppIdentity], str]:
    apps = await app_backend.list_apps(running_only=False)
    bid = app_target.bundle_id.strip().lower()
    name = normalize_app_name(app_target.display_name)
    if bid:
        matches = [a for a in apps if a.bundle_id.strip().lower() == bid]
        if not matches:
            return None, [], "app_not_found"
        if len(matches) > 1:
            return None, matches, "ambiguous_application"
        return matches[0], matches, ""
    if name:
        matches = [a for a in apps if normalize_app_name(a.display_name) == name]
        if not matches:
            return None, [], "app_not_found"
        if len(matches) > 1:
            return None, matches, "ambiguous_application"
        return matches[0], matches, ""
    return None, [], "missing_app_identifier"


async def resolve_app_and_window_target(
    target: WindowTarget,
    *,
    window_backend: WindowAXBackend,
    app_backend: AppBackend | None = None,
) -> TargetResolution:
    """Resolve an application or window target with honest Space and staleness semantics."""
    resolved_app: AppIdentity | None = None
    if app_backend is not None and (target.app.bundle_id or target.app.display_name):
        resolved_app, matches, app_err = await _match_app(app_backend, target.app)
        if app_err == "ambiguous_application":
            return TargetResolution(
                app_state="ambiguous",
                error_code="ambiguous_application",
                reason=f"{len(matches)} applications match the requested name",
                clarification_question="Multiple applications match your request. Which one do you mean?",
            )
        if app_err == "app_not_found":
            return TargetResolution(
                app_state="not_found",
                error_code="app_not_found",
                reason="requested application was not found",
            )
        if resolved_app is not None and not resolved_app.running:
            return TargetResolution(
                app_state="not_running",
                app=resolved_app,
                error_code="app_not_running",
                reason="application exists but is not running",
                space_visibility="not_running",
                global_window_presence="unknown",
            )
        if (
            resolved_app is not None
            and target.app.pid is not None
            and resolved_app.pid is not None
            and target.app.pid != resolved_app.pid
        ):
            return TargetResolution(
                app_state="stale",
                app=resolved_app,
                error_code="stale_process_id",
                reason="stored PID no longer matches the running application",
            )

    if not await window_backend.is_ax_available():
        return TargetResolution(
            app_state="inaccessible",
            app=resolved_app,
            error_code="ax_unavailable",
            reason="Accessibility permission unavailable",
            space_visibility="unavailable",
        )

    bid_filter = (resolved_app.bundle_id if resolved_app is not None else target.app.bundle_id) or None
    if hasattr(window_backend, "list_windows_report"):
        report = await window_backend.list_windows_report(bundle_id=bid_filter)
        wins = list(report.windows)
        if report.error_code and not any(w.ax_available for w in wins):
            first_err = report.app_errors[0] if report.app_errors else {}
            return TargetResolution(
                app_state="inaccessible",
                app=resolved_app,
                windows_exposed=0,
                error_code=report.error_code,
                ax_error_code=first_err.get("ax_error_code"),
                reason=report.error_reason or report.error_code,
            )
    else:
        wins = await window_backend.list_windows(bundle_id=bid_filter)

    # M2.8.3: Validate optional expected runtime native identity before semantic/index fallback.
    if target.expected_identity is not None:
        exp_id = target.expected_identity
        exp_src = str(exp_id.get("identity_source") or "").strip()
        exp_native = str(exp_id.get("native_window_id") or "").strip()
        exp_pid = exp_id.get("pid")
        exp_cg = exp_id.get("cg_window_id")
        if exp_src == "enumeration_index":
            return TargetResolution(
                app_state="stale",
                app=resolved_app,
                windows_exposed=sum(1 for w in wins if w.ax_available),
                error_code="enumeration_index_only_rejected",
                reason="enumeration index alone cannot identify a durable target window",
            )
        if not exp_native:
            return TargetResolution(
                app_state="stale",
                app=resolved_app,
                windows_exposed=sum(1 for w in wins if w.ax_available),
                error_code="missing_native_window_identity",
                reason="expected_identity lacked a stable native_window_id",
            )
        native_matches = [
            w
            for w in wins
            if w.ax_available
            and not w.identity_ambiguous
            and w.native_window_id == exp_native
            and (not exp_src or w.identity_source == exp_src)
            and (exp_cg is None or w.cg_window_id == exp_cg)
            and (exp_pid is None or w.pid == exp_pid)
        ]
        if len(native_matches) > 1:
            return TargetResolution(
                app_state="ambiguous",
                app=resolved_app,
                windows_exposed=sum(1 for w in wins if w.ax_available),
                error_code="duplicate_native_window_id",
                reason="multiple exposed windows share the expected native_window_id",
                clarification_question="Multiple windows matched that native identifier. Which one do you mean?",
            )
        if len(native_matches) == 1:
            matched_win = native_matches[0]
            if (
                (target.ax_role and matched_win.ax_role != target.ax_role)
                or (target.ax_subrole and matched_win.ax_subrole != target.ax_subrole)
                or (target.surface_category and matched_win.surface_category != target.surface_category)
            ):
                return TargetResolution(
                    app_state="stale",
                    app=resolved_app,
                    windows_exposed=sum(1 for w in wins if w.ax_available),
                    error_code="identity_mismatch",
                    reason="resolved window role, subrole, or category no longer matches target",
                )
            return TargetResolution(
                app_state="resolved",
                app=resolved_app,
                window=matched_win,
                windows_exposed=sum(1 for w in wins if w.ax_available),
                reason="native_identity_match",
            )
        if any(w.ax_available and w.identity_ambiguous for w in wins):
            return TargetResolution(
                app_state="ambiguous",
                app=resolved_app,
                windows_exposed=sum(1 for w in wins if w.ax_available),
                error_code="ambiguous_window_identity",
                reason="accessible windows could not be uniquely correlated to expected_identity",
                clarification_question="Window identity is ambiguous. Which window do you mean?",
            )
        if exp_pid is not None and wins and all(w.pid != exp_pid for w in wins if w.pid is not None):
            return TargetResolution(
                app_state="stale",
                app=resolved_app,
                windows_exposed=sum(1 for w in wins if w.ax_available),
                error_code="stale_process_id",
                reason="stored PID no longer matches any exposed window",
            )
        return TargetResolution(
            app_state="stale",
            app=resolved_app,
            windows_exposed=sum(1 for w in wins if w.ax_available),
            error_code="native_window_id_mismatch",
            reason="expected native_window_id is no longer exposed by Accessibility",
        )

    # Check explicit stale window_id or PID before semantic matching.
    if target.window_id:
        exact_id = [w for w in wins if w.window_id == target.window_id]
        if not exact_id:
            return TargetResolution(
                app_state="stale",
                app=resolved_app,
                windows_exposed=sum(1 for w in wins if w.ax_available),
                error_code="stale_target",
                reason="stored window identifier is no longer exposed by Accessibility",
            )
        w0 = exact_id[0]
        if target.app.pid is not None and w0.pid is not None and w0.pid != target.app.pid:
            return TargetResolution(
                app_state="stale",
                app=resolved_app,
                error_code="stale_process_id",
                reason="window PID does not match expected process identity",
            )

    accessible_wins = [w for w in wins if w.ax_available]
    if not wins:
        return TargetResolution(
            app_state="no_ax_windows",
            app=resolved_app,
            windows_exposed=0,
            space_visibility="ax_exposed_empty",
            global_window_presence="unknown",
            error_code="no_ax_windows_exposed",
            reason="zero windows were exposed by Accessibility (other Spaces unknown)",
        )

    sel = select_window(
        wins,
        window_id=target.window_id,
        bundle_id=resolved_app.bundle_id if resolved_app is not None else target.app.bundle_id,
        display_name="" if resolved_app is not None else target.app.display_name,
        title=target.title,
        role=target.ax_role,
        subrole=target.ax_subrole,
        category=target.surface_category,
        subtype=target.surface_subtype,
        prefer_focused=target.prefer_focused,
    )
    if sel.status == "selected" and sel.window is not None:
        return TargetResolution(
            app_state="resolved",
            app=resolved_app,
            window=sel.window,
            selection=sel,
            windows_exposed=len(accessible_wins),
            reason="exact_match",
        )
    if sel.status == "incomplete_ax":
        first = sel.candidates[0] if sel.candidates else None
        return TargetResolution(
            app_state="inaccessible",
            app=resolved_app,
            selection=sel,
            windows_exposed=len(accessible_wins),
            error_code=first.error_code if first and first.error_code else "ax_unavailable",
            ax_error_code=first.ax_error_code if first else None,
            reason="Accessibility information is incomplete for the matching window",
        )
    if sel.status in ("clarification_required", "ambiguous"):
        return TargetResolution(
            app_state="ambiguous",
            app=resolved_app,
            selection=sel,
            windows_exposed=len(accessible_wins),
            error_code=sel.reason or "clarification_required",
            reason=sel.reason or "multiple windows matched",
            clarification_question=sel.clarification_question
            or "Multiple windows match your request. Which one do you mean?",
        )
    return TargetResolution(
        app_state="no_ax_windows" if not accessible_wins else "not_found",
        app=resolved_app,
        selection=sel,
        windows_exposed=len(accessible_wins),
        error_code=sel.reason or "window_not_found",
        reason=sel.reason or "no matching accessible window was found",
    )


# ============================================================ Display & Geometry Planning


@dataclass(frozen=True)
class DisplayGeometry:
    """Explicit display bounds with optional menu-bar and Dock safe-area insets (points)."""

    x: int
    y: int
    width: int
    height: int
    menu_bar_height: int = 0
    dock_left: int = 0
    dock_right: int = 0
    dock_bottom: int = 0

    def is_valid(self) -> bool:
        nums = (
            self.x,
            self.y,
            self.width,
            self.height,
            self.menu_bar_height,
            self.dock_left,
            self.dock_right,
            self.dock_bottom,
        )
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in nums):
            return False
        if self.width <= 0 or self.height <= 0:
            return False
        if min(self.menu_bar_height, self.dock_left, self.dock_right, self.dock_bottom) < 0:
            return False
        ux, uy, uw, uh = self.usable_rect()
        return uw >= _MIN_WINDOW_DIM and uh >= _MIN_WINDOW_DIM

    def usable_rect(self) -> tuple[int, int, int, int]:
        ux = int(self.x + self.dock_left)
        uy = int(self.y + self.menu_bar_height)
        uw = int(self.width - self.dock_left - self.dock_right)
        uh = int(self.height - self.menu_bar_height - self.dock_bottom)
        return ux, uy, uw, uh


@runtime_checkable
class DisplayGeometryProvider(Protocol):
    def get_primary_display(self) -> DisplayGeometry | None: ...


class StaticDisplayGeometryProvider:
    """Offline injectable display geometry provider (never queries real displays)."""

    def __init__(self, display: DisplayGeometry | None) -> None:
        self._display = display

    def get_primary_display(self) -> DisplayGeometry | None:
        return self._display


@dataclass(frozen=True)
class GeometryPlan:
    """Validated window move/resize plan preserving original geometry."""

    ok: bool
    op: str
    window_id: str
    original_rect: dict[str, int]
    target_rect: dict[str, int] | None = None
    no_op: bool = False
    error_code: str = ""
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "op": self.op,
            "window_id": self.window_id,
            "original_rect": dict(self.original_rect),
            "target_rect": dict(self.target_rect) if self.target_rect is not None else None,
            "no_op": self.no_op,
            "error_code": self.error_code,
            "reason": self.reason,
        }


def _finite_int(val: Any) -> int | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        return None
    return int(round(val))


def plan_window_geometry(
    win: WindowInfo,
    op: GeometryOp,
    *,
    display: DisplayGeometry | None = None,
    explicit_size: tuple[int | float, int | float] | None = None,
    previous_rect: dict[str, int] | None = None,
) -> GeometryPlan:
    """Compute a validated geometry plan without mutating the window or inventing bounds."""
    orig = {"x": int(win.x), "y": int(win.y), "width": int(win.width), "height": int(win.height)}
    if not win.ax_available:
        return GeometryPlan(False, op, win.window_id, orig, error_code="ax_unavailable", reason="window AX unavailable")

    if op in ("move_left", "move_right", "center", "maximize"):
        if win.fullscreen is True:
            return GeometryPlan(
                False,
                op,
                win.window_id,
                orig,
                error_code="window_is_fullscreen",
                reason="window is in macOS full-screen mode and cannot be moved",
            )
        if not win.movable:
            return GeometryPlan(
                False, op, win.window_id, orig, error_code="window_not_movable", reason="window is not movable"
            )
        if display is None or not display.is_valid():
            return GeometryPlan(
                False,
                op,
                win.window_id,
                orig,
                error_code="missing_display_geometry",
                reason="explicit valid display geometry is required",
            )
        ux, uy, uw, uh = display.usable_rect()
        cur_w = min(orig["width"], uw) if orig["width"] > 0 else uw // 2
        cur_h = min(orig["height"], uh) if orig["height"] > 0 else uh
        if op == "move_left":
            if win.resizable:
                tx, ty, tw, th = ux, uy, max(_MIN_WINDOW_DIM, uw // 2), uh
            else:
                tx, ty, tw, th = ux, uy, orig["width"], orig["height"]
        elif op == "move_right":
            if win.resizable:
                half = max(_MIN_WINDOW_DIM, uw // 2)
                tx, ty, tw, th = ux + (uw - half), uy, half, uh
            else:
                tx, ty, tw, th = ux + max(0, uw - orig["width"]), uy, orig["width"], orig["height"]
        elif op == "center":
            tx = ux + max(0, (uw - cur_w) // 2)
            ty = uy + max(0, (uh - cur_h) // 2)
            tw, th = orig["width"], orig["height"]
        else:  # maximize
            if not win.resizable:
                return GeometryPlan(
                    False,
                    op,
                    win.window_id,
                    orig,
                    error_code="window_not_resizable",
                    reason="window cannot be resized to maximize",
                )
            tx, ty, tw, th = ux, uy, uw, uh
    elif op == "restore_geometry":
        if previous_rect is None:
            return GeometryPlan(
                False,
                op,
                win.window_id,
                orig,
                error_code="missing_previous_geometry",
                reason="no saved previous geometry",
            )
        px = _finite_int(previous_rect.get("x"))
        py = _finite_int(previous_rect.get("y"))
        pw = _finite_int(previous_rect.get("width"))
        ph = _finite_int(previous_rect.get("height"))
        if None in (px, py, pw, ph) or pw < _MIN_WINDOW_DIM or ph < _MIN_WINDOW_DIM:
            return GeometryPlan(
                False, op, win.window_id, orig, error_code="invalid_geometry", reason="previous geometry is invalid"
            )
        assert px is not None and py is not None and pw is not None and ph is not None
        if (px != orig["x"] or py != orig["y"]) and not win.movable:
            return GeometryPlan(
                False, op, win.window_id, orig, error_code="window_not_movable", reason="window is not movable"
            )
        if (pw != orig["width"] or ph != orig["height"]) and not win.resizable:
            return GeometryPlan(
                False, op, win.window_id, orig, error_code="window_not_resizable", reason="window is not resizable"
            )
        tx, ty, tw, th = px, py, pw, ph
    elif op == "resize":
        if not win.resizable:
            return GeometryPlan(
                False, op, win.window_id, orig, error_code="window_not_resizable", reason="window is not resizable"
            )
        if explicit_size is None or len(explicit_size) != 2:
            return GeometryPlan(
                False,
                op,
                win.window_id,
                orig,
                error_code="missing_dimensions",
                reason="explicit width and height are required",
            )
        rw = _finite_int(explicit_size[0])
        rh = _finite_int(explicit_size[1])
        if rw is None or rh is None or rw < _MIN_WINDOW_DIM or rh < _MIN_WINDOW_DIM:
            return GeometryPlan(
                False,
                op,
                win.window_id,
                orig,
                error_code="invalid_geometry",
                reason="dimensions must be finite and >= 50pt",
            )
        if rw > _MAX_WINDOW_COORD or rh > _MAX_WINDOW_COORD:
            return GeometryPlan(
                False, op, win.window_id, orig, error_code="invalid_geometry", reason="dimensions out of bounds"
            )
        if display is not None and display.is_valid():
            _, _, uw, uh = display.usable_rect()
            if rw > uw or rh > uh:
                return GeometryPlan(
                    False,
                    op,
                    win.window_id,
                    orig,
                    error_code="invalid_geometry",
                    reason="requested dimensions exceed usable display bounds",
                )
        tx, ty, tw, th = orig["x"], orig["y"], rw, rh
    else:
        return GeometryPlan(
            False,
            str(op),
            win.window_id,
            orig,
            error_code="unsupported_geometry_op",
            reason=f"unknown geometry op: {op}",
        )

    target_rect = {"x": tx, "y": ty, "width": tw, "height": th}
    return GeometryPlan(
        ok=True,
        op=op,
        window_id=win.window_id,
        original_rect=orig,
        target_rect=target_rect,
        no_op=(target_rect == orig),
    )


# ============================================================ Structured Action Planning


_POSTCONDITIONS: dict[str, str] = {
    "focus": "target window reports focused=true and minimized=false",
    "minimize": "target window reports minimized=true and focused=false",
    "restore": "target window reports minimized=false",
    "move": "target window position matches accepted geometry within tolerance",
    "resize": "target window dimensions match accepted geometry within tolerance",
}


@dataclass(frozen=True)
class WindowActionPlan:
    """Dry-run structured window-operation proposal before authorization and execution."""

    stage: PlanStage
    operation: str
    tool_id: str
    target: WindowTarget
    resolution: TargetResolution
    safety_tier: str = "reversible"
    required_permissions: tuple[str, ...] = ("accessibility",)
    preconditions: tuple[str, ...] = ()
    verification_postcondition: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    expected_state: dict[str, Any] = field(default_factory=dict)
    geometry_plan: GeometryPlan | None = None
    fullscreen_state: Literal["fullscreen", "windowed", "unknown"] = "unknown"
    dry_run: bool = True
    error_code: str = ""
    clarification_question: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "operation": self.operation,
            "tool_id": self.tool_id,
            "target": self.target.to_dict(),
            "resolution": self.resolution.to_dict(),
            "safety_tier": self.safety_tier,
            "required_permissions": list(self.required_permissions),
            "preconditions": list(self.preconditions),
            "verification_postcondition": self.verification_postcondition,
            "arguments": dict(self.arguments),
            "expected_state": dict(self.expected_state),
            "geometry_plan": self.geometry_plan.to_dict() if self.geometry_plan is not None else None,
            "fullscreen_state": self.fullscreen_state,
            "dry_run": self.dry_run,
            "error_code": self.error_code,
            "clarification_question": self.clarification_question,
        }


async def build_window_action_plan(
    operation: Literal["focus", "minimize", "restore", "move", "resize"],
    target: WindowTarget,
    *,
    window_backend: WindowAXBackend,
    app_backend: AppBackend | None = None,
    geometry_op: GeometryOp | None = None,
    geometry_provider: DisplayGeometryProvider | None = None,
    explicit_size: tuple[int | float, int | float] | None = None,
    previous_rect: dict[str, int] | None = None,
    tolerance_px: int = 2,
) -> WindowActionPlan:
    """Resolve target + validate preconditions + build a dry-run `WindowActionPlan`."""
    tool_id = f"window.{operation}"
    res = await resolve_app_and_window_target(target, window_backend=window_backend, app_backend=app_backend)
    post = _POSTCONDITIONS[operation]

    if res.app_state == "ambiguous":
        return WindowActionPlan(
            stage="clarification_required",
            operation=operation,
            tool_id=tool_id,
            target=target,
            resolution=res,
            verification_postcondition=post,
            error_code=res.error_code or "clarification_required",
            clarification_question=res.clarification_question,
        )
    if res.app_state != "resolved" or res.window is None:
        return WindowActionPlan(
            stage="blocked",
            operation=operation,
            tool_id=tool_id,
            target=target,
            resolution=res,
            verification_postcondition=post,
            error_code=res.error_code or "window_not_found",
        )

    win = res.window
    fs_state: Literal["fullscreen", "windowed", "unknown"] = (
        "fullscreen" if win.fullscreen is True else ("windowed" if win.fullscreen is False else "unknown")
    )
    preconds = [
        "application and process identity validated",
        f"AX availability confirmed ({win.surface_category})",
        f"full-screen state: {fs_state}",
    ]
    args: dict[str, Any] = {"window_id": win.window_id}
    if win.bundle_id:
        args["bundle_id"] = win.bundle_id
    expected: dict[str, Any] = {"window_id": win.window_id, "process_key": win.process_key}
    gplan: GeometryPlan | None = None

    if operation in ("minimize", "move") and win.fullscreen is True:
        return WindowActionPlan(
            stage="blocked",
            operation=operation,
            tool_id=tool_id,
            target=target,
            resolution=res,
            preconditions=tuple(preconds),
            verification_postcondition=post,
            fullscreen_state=fs_state,
            error_code="window_is_fullscreen",
        )

    if operation == "focus":
        expected.update({"focused": True, "minimized": False})
    elif operation == "minimize":
        expected.update({"minimized": True, "focused": False})
    elif operation == "restore":
        expected.update({"minimized": False})
    elif operation in ("move", "resize"):
        display: DisplayGeometry | None = None
        if geometry_provider is not None:
            if hasattr(geometry_provider, "resolve_display_for_window"):
                display, d_err = geometry_provider.resolve_display_for_window(win)
                if display is None and d_err == "ambiguous_display":
                    return WindowActionPlan(
                        stage="clarification_required",
                        operation=operation,
                        tool_id=tool_id,
                        target=target,
                        resolution=res,
                        preconditions=tuple(preconds),
                        verification_postcondition=post,
                        error_code="ambiguous_display",
                        clarification_question="Multiple displays match that window. Which display should I use?",
                    )
            else:
                display = geometry_provider.get_primary_display()
        eff_op: GeometryOp = geometry_op or ("resize" if operation == "resize" else "center")
        gplan = plan_window_geometry(
            win, eff_op, display=display, explicit_size=explicit_size, previous_rect=previous_rect
        )
        if not gplan.ok or gplan.target_rect is None:
            stage: PlanStage = (
                "clarification_required"
                if gplan.error_code in ("missing_display_geometry", "missing_dimensions")
                else "blocked"
            )
            clar = (
                "I need explicit display geometry before moving that window."
                if gplan.error_code == "missing_display_geometry"
                else "What width and height would you like for that window?"
                if gplan.error_code == "missing_dimensions"
                else ""
            )
            return WindowActionPlan(
                stage=stage,
                operation=operation,
                tool_id=tool_id,
                target=target,
                resolution=res,
                preconditions=tuple(preconds),
                verification_postcondition=post,
                geometry_plan=gplan,
                fullscreen_state=fs_state,
                error_code=gplan.error_code,
                clarification_question=clar,
            )
        if operation == "move":
            args["x"] = gplan.target_rect["x"]
            args["y"] = gplan.target_rect["y"]
            expected.update({"x": args["x"], "y": args["y"], "tolerance_px": tolerance_px})
            preconds.append("movable window and explicit display geometry validated")
        else:
            args["width"] = gplan.target_rect["width"]
            args["height"] = gplan.target_rect["height"]
            expected.update({"width": args["width"], "height": args["height"], "tolerance_px": tolerance_px})
            preconds.append("resizable window and target dimensions validated")

    return WindowActionPlan(
        stage="proposal",
        operation=operation,
        tool_id=tool_id,
        target=target,
        resolution=res,
        preconditions=tuple(preconds),
        verification_postcondition=post,
        arguments=args,
        expected_state=expected,
        geometry_plan=gplan,
        fullscreen_state=fs_state,
        dry_run=True,
    )


__all__ = [
    "AppTarget",
    "AppTargetState",
    "DisplayGeometry",
    "DisplayGeometryProvider",
    "GeometryOp",
    "GeometryPlan",
    "PlanStage",
    "StaticDisplayGeometryProvider",
    "TargetKind",
    "TargetResolution",
    "WindowActionPlan",
    "WindowTarget",
    "build_window_action_plan",
    "plan_window_geometry",
    "resolve_app_and_window_target",
]
