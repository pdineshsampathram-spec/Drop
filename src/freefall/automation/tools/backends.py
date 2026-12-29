"""Structured records, backend protocols, and offline mock backends for M2.

All real macOS OS backends are intentionally omitted in M2. Tests and dry-run
flows inject the deterministic mock backends defined here.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal, Protocol, runtime_checkable

WINDOW_CATEGORIES: tuple[str, ...] = (
    "standard_window",
    "dialog",
    "sheet",
    "utility_panel",
    "menu",
    "desktop_surface",
    "helper_system",
    "unknown",
)
WindowCategory = Literal[
    "standard_window",
    "dialog",
    "sheet",
    "utility_panel",
    "menu",
    "desktop_surface",
    "helper_system",
    "unknown",
]


def format_process_key(bundle_id: str, pid: int | None) -> str:
    """Stable, non-fabricated process identity key (never invents a bundle ID)."""
    bid = (bundle_id or "").strip()
    if bid:
        return f"bundle:{bid}"
    if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0:
        return f"pid:{pid}"
    return "pid:unknown"


def format_window_id(bundle_id: str, pid: int | None, suffix: str) -> str:
    """Build collision-resistant window ID preserving PID when bundle_id is empty."""
    bid = (bundle_id or "").strip()
    pid_part = str(pid) if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0 else "unknown"
    if bid:
        return f"{bid}:{pid_part}:{suffix}"
    return f"pid:{pid_part}:{suffix}"


def group_windows_by_category(windows: list[dict] | tuple[dict, ...]) -> tuple[dict[str, list[dict]], dict[str, int]]:
    """Group serialized window dicts into semantic discovery buckets + counts."""
    buckets: dict[str, list[dict]] = {
        "standard_windows": [],
        "dialogs_and_sheets": [],
        "utility_panels": [],
        "desktop_and_menus": [],
        "helper_system": [],
        "unknown": [],
        "unavailable": [],
    }
    for w in windows:
        if not w.get("ax_available"):
            buckets["unavailable"].append(w)
            continue
        cat = str(w.get("surface_category") or "unknown")
        if cat == "standard_window":
            buckets["standard_windows"].append(w)
        elif cat in ("dialog", "sheet"):
            buckets["dialogs_and_sheets"].append(w)
        elif cat == "utility_panel":
            buckets["utility_panels"].append(w)
        elif cat in ("desktop_surface", "menu"):
            buckets["desktop_and_menus"].append(w)
        elif cat == "helper_system":
            buckets["helper_system"].append(w)
        else:
            buckets["unknown"].append(w)
    counts = {k: len(v) for k, v in buckets.items()}
    return buckets, counts


@dataclass(frozen=True)
class AppIdentity:
    """Verified identity and live state snapshot of one macOS application."""

    bundle_id: str
    display_name: str
    pid: int | None = None
    running: bool = False
    active: bool = False
    hidden: bool = False
    protected: bool = False
    executable_path: str = ""
    activation_policy: str = ""

    @property
    def identity_key(self) -> str:
        return format_process_key(self.bundle_id, self.pid)

    def to_dict(self) -> dict:
        return {
            "bundle_id": self.bundle_id,
            "display_name": self.display_name,
            "pid": self.pid,
            "running": self.running,
            "active": self.active,
            "hidden": self.hidden,
            "protected": self.protected,
            "executable_path": self.executable_path,
            "activation_policy": self.activation_policy,
            "identity_key": self.identity_key,
        }


@dataclass(frozen=True)
class WindowInfo:
    """Structured Accessibility window representation (never relies on title uniqueness)."""

    window_id: str
    bundle_id: str
    app_name: str
    title: str
    x: int
    y: int
    width: int
    height: int
    ax_available: bool = True
    focused: bool = False
    minimized: bool = False
    fullscreen: bool | None = None
    resizable: bool = True
    movable: bool = True
    error_code: str = ""
    error_reason: str = ""
    ax_error_code: int | None = None
    pid: int | None = None
    ax_role: str = ""
    ax_subrole: str = ""
    surface_category: WindowCategory = "unknown"
    surface_subtype: str = ""
    classification_rule: str = ""
    classification_ambiguous: bool = False
    activation_policy: str = ""
    enumeration_index: int | None = None
    native_window_id: str = ""
    cg_window_id: int | None = None
    ax_identifier: str = ""
    identity_source: str = ""
    identity_confidence: str = ""
    identity_ambiguous: bool = False
    runtime_identity_key: str = ""
    discovery_source: str = "ax_windows"
    onscreen_state: str = "unknown"
    space_visibility: str = "unknown"

    @property
    def has_stable_runtime_id(self) -> bool:
        return (
            bool(self.native_window_id)
            and not self.identity_ambiguous
            and self.identity_source in ("cg_window_id_correlated", "ax_identifier")
            and self.pid is not None
            and self.pid > 0
        )

    @property
    def process_key(self) -> str:
        return format_process_key(self.bundle_id, self.pid)

    def to_dict(self) -> dict:
        return {
            "window_id": self.window_id,
            "bundle_id": self.bundle_id,
            "app_name": self.app_name,
            "title": self.title,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "ax_available": self.ax_available,
            "focused": self.focused,
            "minimized": self.minimized,
            "fullscreen": self.fullscreen,
            "resizable": self.resizable,
            "movable": self.movable,
            "error_code": self.error_code,
            "error_reason": self.error_reason,
            "ax_error_code": self.ax_error_code,
            "pid": self.pid,
            "process_key": self.process_key,
            "ax_role": self.ax_role,
            "ax_subrole": self.ax_subrole,
            "surface_category": self.surface_category,
            "surface_subtype": self.surface_subtype,
            "classification_rule": self.classification_rule,
            "classification_ambiguous": self.classification_ambiguous,
            "activation_policy": self.activation_policy,
            "enumeration_index": self.enumeration_index,
            "native_window_id": self.native_window_id,
            "cg_window_id": self.cg_window_id,
            "ax_identifier": self.ax_identifier,
            "identity_source": self.identity_source,
            "identity_confidence": self.identity_confidence,
            "identity_ambiguous": self.identity_ambiguous,
            "runtime_identity_key": self.runtime_identity_key,
            "has_stable_runtime_id": self.has_stable_runtime_id,
            "discovery_source": self.discovery_source,
            "onscreen_state": self.onscreen_state,
            "space_visibility": self.space_visibility,
        }


DEFAULT_DISCOVERY_LIMITATION = (
    "macOS Accessibility AXWindows may omit windows on inactive Spaces; "
    "an empty AXWindows array means zero windows were exposed by AX, not necessarily zero windows globally."
)


@dataclass(frozen=True)
class WindowDiscoveryReport:
    """Structured window-discovery outcome distinguishing zero exposed AX windows from failures."""

    windows: tuple[WindowInfo, ...]
    apps_checked: int = 0
    apps_accessible: int = 0
    apps_zero_windows: int = 0
    apps_unavailable: int = 0
    accessible_window_count: int = 0
    unavailable_window_count: int = 0
    zero_window_apps: tuple[dict, ...] = ()
    app_errors: tuple[dict, ...] = ()
    metadata_errors: tuple[dict, ...] = ()
    partial: bool = False
    permission_blocked: bool = False
    error_code: str = ""
    error_reason: str = ""
    regular_only: bool = False
    filtered_apps_count: int = 0
    filtered_by_policy: tuple[tuple[str, int], ...] = ()
    discovered_by_policy: tuple[tuple[str, int], ...] = ()
    window_scope: str = "ax_exposed_only"
    space_visibility: str = "active_space_or_ax_exposed"
    global_window_presence: str = "unknown"
    discovery_limitation: str = DEFAULT_DISCOVERY_LIMITATION
    cg_window_count: int = 0
    correlated_window_count: int = 0
    ax_windows_count: int = 0
    ax_fallback_used: bool = False
    ax_fallback_candidates: int = 0
    onscreen_window_count: int = 0
    inactive_space_window_count: int = 0
    inactive_space_windows: tuple[dict, ...] = ()
    ax_trusted: bool | None = None
    elapsed_ms: int = 0
    thread_name: str = ""
    is_main_thread: bool | None = None

    def to_output_dict(self) -> dict:
        ok = not self.error_code
        if not ok:
            status = (
                "permission_required"
                if self.permission_blocked
                else ("failed" if self.error_code == "ax_discovery_failed" else "unavailable")
            )
        elif self.partial:
            status = "partial"
        elif self.accessible_window_count > 0:
            status = "ok"
        else:
            status = "no_windows"
        serialized = [w.to_dict() for w in self.windows]
        categories, category_counts = group_windows_by_category(serialized)
        out = {
            "ok": ok,
            "discovery_status": status,
            "windows": serialized,
            "all_windows": list(serialized),
            "categories": categories,
            "category_counts": category_counts,
            "count": len(serialized),
            "windows_exposed": self.accessible_window_count,
            "accessible_count": self.accessible_window_count,
            "unavailable_count": self.unavailable_window_count,
            "filtered_out_count": 0,
            "apps_checked": self.apps_checked,
            "apps_accessible": self.apps_accessible,
            "apps_zero_windows": self.apps_zero_windows,
            "apps_unavailable": self.apps_unavailable,
            "zero_window_apps": list(self.zero_window_apps),
            "app_errors": list(self.app_errors),
            "metadata_errors": list(self.metadata_errors),
            "partial": self.partial,
            "permission_blocked": self.permission_blocked,
            "regular_only": self.regular_only,
            "filtered_apps_count": self.filtered_apps_count,
            "filtered_by_policy": dict(self.filtered_by_policy),
            "discovered_by_policy": dict(self.discovered_by_policy),
            "window_scope": self.window_scope,
            "space_visibility": self.space_visibility,
            "global_window_presence": self.global_window_presence,
            "discovery_limitation": self.discovery_limitation,
            "cg_window_count": self.cg_window_count,
            "correlated_window_count": self.correlated_window_count,
            "ax_trusted": self.ax_trusted,
            "elapsed_ms": self.elapsed_ms,
            "thread_name": self.thread_name,
            "is_main_thread": self.is_main_thread,
        }
        if not ok:
            out["error_code"] = self.error_code
            if self.error_reason:
                out["message"] = self.error_reason
        return out


@runtime_checkable
class AppBackend(Protocol):
    async def list_apps(self, *, running_only: bool = False, regular_only: bool = False) -> list[AppIdentity]: ...
    async def launch(self, bundle_id: str, *, activate: bool = False) -> AppIdentity: ...
    async def activate(self, bundle_id: str) -> AppIdentity: ...
    async def hide(self, bundle_id: str) -> AppIdentity: ...
    async def quit(self, bundle_id: str) -> AppIdentity: ...


@runtime_checkable
class WindowAXBackend(Protocol):
    async def is_ax_available(self) -> bool: ...
    async def list_windows(self, *, bundle_id: str | None = None) -> list[WindowInfo]: ...
    async def get_window(self, window_id: str) -> WindowInfo | None: ...
    async def focus(self, window_id: str) -> WindowInfo: ...
    async def minimize(self, window_id: str) -> WindowInfo: ...
    async def restore(self, window_id: str) -> WindowInfo: ...
    async def move(self, window_id: str, x: int, y: int) -> WindowInfo: ...
    async def resize(self, window_id: str, width: int, height: int) -> WindowInfo: ...


@runtime_checkable
class FinderBackend(Protocol):
    async def reveal(self, path: str) -> dict: ...
    async def was_revealed(self, path: str) -> bool: ...


class MockAppBackend:
    """In-memory deterministic macOS application backend for offline tests."""

    def __init__(self, apps: list[AppIdentity] | None = None) -> None:
        self._apps: dict[str, AppIdentity] = {a.bundle_id: a for a in (apps or [])}
        self._next_pid = 1000
        self.calls: list[tuple[str, str]] = []

    def add(self, app: AppIdentity) -> None:
        self._apps[app.bundle_id] = app

    def remove(self, bundle_id: str) -> None:
        self._apps.pop(bundle_id, None)

    async def list_apps(self, *, running_only: bool = False, regular_only: bool = False) -> list[AppIdentity]:
        items = list(self._apps.values())
        if running_only:
            items = [a for a in items if a.running]
        if regular_only:
            items = [a for a in items if a.activation_policy == "regular"]
        return sorted(items, key=lambda a: a.bundle_id.lower())

    async def launch(self, bundle_id: str, *, activate: bool = False) -> AppIdentity:
        self.calls.append(("launch", bundle_id))
        app = self._apps.get(bundle_id)
        if app is None:
            raise LookupError(f"application not found: {bundle_id}")
        pid = app.pid if app.running and app.pid is not None else self._next_pid
        if not app.running:
            self._next_pid += 1
        if activate:
            self._deactivate_all()
        updated = replace(
            app,
            pid=pid,
            running=True,
            hidden=False if activate else app.hidden,
            active=True if activate else app.active,
        )
        self._apps[bundle_id] = updated
        return updated

    async def activate(self, bundle_id: str) -> AppIdentity:
        self.calls.append(("activate", bundle_id))
        app = self._apps.get(bundle_id)
        if app is None:
            raise LookupError(f"application not found: {bundle_id}")
        if not app.running:
            raise RuntimeError(f"application not running: {bundle_id}")
        self._deactivate_all()
        updated = replace(app, active=True, hidden=False)
        self._apps[bundle_id] = updated
        return updated

    async def hide(self, bundle_id: str) -> AppIdentity:
        self.calls.append(("hide", bundle_id))
        app = self._apps.get(bundle_id)
        if app is None:
            raise LookupError(f"application not found: {bundle_id}")
        if not app.running:
            raise RuntimeError(f"application not running: {bundle_id}")
        updated = replace(app, hidden=True, active=False)
        self._apps[bundle_id] = updated
        return updated

    async def quit(self, bundle_id: str) -> AppIdentity:
        self.calls.append(("quit", bundle_id))
        app = self._apps.get(bundle_id)
        if app is None:
            raise LookupError(f"application not found: {bundle_id}")
        updated = replace(app, running=False, active=False, hidden=False, pid=None)
        self._apps[bundle_id] = updated
        return updated

    def _deactivate_all(self) -> None:
        for bid, app in list(self._apps.items()):
            if app.active:
                self._apps[bid] = replace(app, active=False)


class MockWindowAXBackend:
    """In-memory synthetic Accessibility window tree for offline tests."""

    def __init__(self, windows: list[WindowInfo] | None = None, *, ax_available: bool = True) -> None:
        self._windows: dict[str, WindowInfo] = {w.window_id: w for w in (windows or [])}
        self.ax_available = ax_available
        self.calls: list[tuple[str, str]] = []

    def add(self, win: WindowInfo) -> None:
        self._windows[win.window_id] = win

    def remove(self, window_id: str) -> None:
        self._windows.pop(window_id, None)

    async def is_ax_available(self) -> bool:
        return self.ax_available

    async def list_windows(self, *, bundle_id: str | None = None) -> list[WindowInfo]:
        if not self.ax_available:
            raise PermissionError("accessibility unavailable")
        wins = list(self._windows.values())
        if bundle_id:
            target = bundle_id.lower()
            wins = [w for w in wins if w.bundle_id.lower() == target]
        return sorted(wins, key=lambda w: w.window_id)

    async def get_window(self, window_id: str) -> WindowInfo | None:
        if not self.ax_available:
            raise PermissionError("accessibility unavailable")
        return self._windows.get(window_id)

    async def focus(self, window_id: str) -> WindowInfo:
        self.calls.append(("focus", window_id))
        win = self._require(window_id)
        for wid, item in list(self._windows.items()):
            if item.focused:
                self._windows[wid] = replace(item, focused=False)
        updated = replace(win, focused=True, minimized=False)
        self._windows[window_id] = updated
        return updated

    async def minimize(self, window_id: str) -> WindowInfo:
        self.calls.append(("minimize", window_id))
        win = self._require(window_id)
        updated = replace(win, minimized=True, focused=False)
        self._windows[window_id] = updated
        return updated

    async def restore(self, window_id: str) -> WindowInfo:
        self.calls.append(("restore", window_id))
        win = self._require(window_id)
        updated = replace(win, minimized=False)
        self._windows[window_id] = updated
        return updated

    async def move(self, window_id: str, x: int, y: int) -> WindowInfo:
        self.calls.append(("move", window_id))
        win = self._require(window_id)
        updated = replace(win, x=x, y=y)
        self._windows[window_id] = updated
        return updated

    async def resize(self, window_id: str, width: int, height: int) -> WindowInfo:
        self.calls.append(("resize", window_id))
        win = self._require(window_id)
        updated = replace(win, width=width, height=height)
        self._windows[window_id] = updated
        return updated

    def _require(self, window_id: str) -> WindowInfo:
        if not self.ax_available:
            raise PermissionError("accessibility unavailable")
        win = self._windows.get(window_id)
        if win is None:
            raise LookupError(f"window disappeared: {window_id}")
        return win


class MockFinderBackend:
    """In-memory mock Finder reveal backend (never opens real Finder)."""

    def __init__(self) -> None:
        self.revealed: list[str] = []

    async def reveal(self, path: str) -> dict:
        self.revealed.append(path)
        return {"revealed": True, "path": path}

    async def was_revealed(self, path: str) -> bool:
        return path in self.revealed
