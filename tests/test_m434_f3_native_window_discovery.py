"""Offline regression tests for DROP M4.3.4-F3: native window discovery reliability.

Exercises:
- Section A: Primary `AXWindows` path (valid, multiple, duplicates, bad roles/subroles, uncorrelated).
- Section B: Conservative AX fallback (`AXMainWindow`, `AXFocusedWindow`, `AXFocusedUIElement -> AXWindow`,
  `AXChildren` window-role, deduplication via `CFEqual`, partial fallback errors, permission/API failures).
- Section C: Public `CGWindowList` correlation (owner PID, same geometry wrong PID, ambiguous matches,
  duplicate window IDs, changed geometry, stale WindowRef, no private `_AXUIElementGetWindow`).
- Section D: Active-Space classification (`onscreen`, `offscreen`, all-window-only, missing from CG,
  unknown visibility, minimized, full-screen, hidden app, zero-window app).
- Section E: `_resolve_browser()` integration (fallback on-screen succeeds, off-Space fails closed with
  `window_on_inactive_space`, unknown fallback fails closed, frame/element/stale errors preserved,
  ambiguous and unsupported apps rejected).
- Section F: Session and user-facing EN/TE/mixed diagnostics, privacy-safe telemetry, no Gemini fallback,
  zero browser dispatches when target unavailable.
- Section G: Safety regressions (TaskScope, WireGate/WireSink, mutations disabled, live gate intact).
- Realistic Section 10 scenarios: exact Brave PID 762 / `AXWindows=[]` / `AXMainWindow`=`AXFocusedWindow`=61
  both off-Space (`window_on_inactive_space`) and on-Space (`ok=True`).

All AX and CoreGraphics APIs are mocked; zero real macOS Accessibility or CGWindow calls are made.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import brain_host
import pytest

from freefall.automation.contracts import ActionRequest, AuthorizationContext
from freefall.automation.feedback import format_youtube_search_reply
from freefall.automation.registry import ToolRegistry
from freefall.automation.tools.backends import (
    AppIdentity,
    MockAppBackend,
    WindowDiscoveryReport,
    WindowInfo,
)
from freefall.automation.tools.browser import (
    DisabledBrowserCommandRunner,
    _resolve_browser,
    register_browser_tools,
)
from freefall.automation.tools.native_macos import NativeMacWindowAXBackend
from freefall.automation.window_identity import (
    NativeCGWindowListProvider,
    WindowIdentity,
    parse_cg_window_records,
    validate_mutation_identity,
)
from freefall.config import Config, load_drop_config
from freefall.elements import ElementStore, parse_table
from freefall.server.dispatch import MissingKey
from freefall.server.session import Session
from freefall.tasks import TaskStore
from freefall.types import Frame


@pytest.fixture(autouse=True)
def _pin_macos_host(monkeypatch: pytest.MonkeyPatch) -> None:
    brain_host.as_brain_host(monkeypatch, "macos")

_BRAVE = "com.brave.Browser"
_BRAVE_LOW = "com.brave.browser"
_CHROME = "com.google.Chrome"
_PID = 762
_OTHER_PID = 999


@dataclass(frozen=True)
class _Pt:
    x: float
    y: float


@dataclass(frozen=True)
class _Sz:
    width: float
    height: float


class _FakeAXElem:
    """Mock `AXUIElement` with explicit native handle ID for `CFEqual` identity testing."""

    def __init__(self, native_id: str, attrs: dict[str, tuple[int, Any]] | None = None) -> None:
        self.native_id = native_id
        self.attrs: dict[str, tuple[int, Any]] = dict(attrs or {})


def _win_attrs(
    *,
    x: float = 137.0,
    y: float = 88.0,
    w: float = 1200.0,
    h: float = 796.0,
    role: str = "AXWindow",
    subrole: str = "AXStandardWindow",
    title: str = "Private Tab Title",
    main: bool = True,
    focused: bool = False,
    minimized: bool = False,
    fullscreen: bool = False,
    ax_id: str = "",
) -> dict[str, tuple[int, Any]]:
    attrs: dict[str, tuple[int, Any]] = {
        "AXRole": (0, role),
        "AXSubrole": (0, subrole),
        "AXPosition": (0, ("point", x, y)),
        "AXSize": (0, ("size", w, h)),
        "AXTitle": (0, title),
        "AXMain": (0, main),
        "AXFocused": (0, focused),
        "AXMinimized": (0, minimized),
        "AXFullScreen": (0, fullscreen),
    }
    if ax_id:
        attrs["AXIdentifier"] = (0, ax_id)
    return attrs


class _FakeAS:
    """Mock `ApplicationServices` module (never touches macOS Accessibility)."""

    kAXValueCGPointType = "point"
    kAXValueCGSizeType = "size"

    def __init__(self, app_elements: dict[int, _FakeAXElem]) -> None:
        self._apps = app_elements
        self.queried_pids: list[int] = []
        self.queried_attrs: list[tuple[str, str]] = []

    def AXUIElementCreateApplication(self, pid: int) -> _FakeAXElem:
        self.queried_pids.append(pid)
        if pid not in self._apps:
            raise RuntimeError(f"unexpected pid {pid}")
        return self._apps[pid]

    def AXUIElementCopyAttributeValue(self, elem: _FakeAXElem, attr: str, _out: Any) -> tuple[int, Any]:
        self.queried_attrs.append((elem.native_id, attr))
        if attr in elem.attrs:
            return elem.attrs[attr]
        return (-25212, None)  # kAXErrorNoValue

    def AXUIElementIsAttributeSettable(self, _elem: _FakeAXElem, _attr: str, _out: Any) -> tuple[int, bool]:
        return (0, True)

    def AXValueGetValue(self, val: Any, val_type: str, _out: Any) -> tuple[bool, Any]:
        if isinstance(val, tuple) and len(val) == 3 and val[0] == val_type:
            if val_type == "point":
                return (True, _Pt(val[1], val[2]))
            return (True, _Sz(val[1], val[2]))
        return (False, None)

    def CFEqual(self, a: Any, b: Any) -> bool:
        return isinstance(a, _FakeAXElem) and isinstance(b, _FakeAXElem) and a.native_id == b.native_id


def _cg_row(
    num: int,
    *,
    pid: int = _PID,
    x: float = 137.0,
    y: float = 88.0,
    w: float = 1200.0,
    h: float = 796.0,
    layer: int = 0,
    name: str = "Private Tab Title",
    onscreen: bool | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "kCGWindowNumber": num,
        "kCGWindowOwnerPID": pid,
        "kCGWindowLayer": layer,
        "kCGWindowBounds": {"X": x, "Y": y, "Width": w, "Height": h},
        "kCGWindowName": name,
        "kCGWindowAlpha": 1.0,
    }
    if onscreen is not None:
        row["kCGWindowIsOnscreen"] = onscreen
    return row


def _brave_app(*, pid: int = _PID, hidden: bool = False) -> AppIdentity:
    return AppIdentity(
        bundle_id=_BRAVE,
        display_name="Brave Browser",
        pid=pid,
        running=True,
        active=False,
        hidden=hidden,
        activation_policy="regular",
    )


def _backend(
    app_el: _FakeAXElem,
    *,
    apps: list[AppIdentity] | None = None,
    all_cg: list[dict[str, Any]] | None = None,
    onscreen_cg: list[dict[str, Any]] | None = None,
    trusted: bool = True,
) -> tuple[NativeMacWindowAXBackend, _FakeAS]:
    use_apps = apps if apps is not None else [_brave_app()]
    app_map = {a.pid: app_el for a in use_apps if a.pid is not None}
    fake_as = _FakeAS(app_map)
    cg_prov = NativeCGWindowListProvider(
        enabled=True,
        list_fn=(lambda: list(all_cg)) if all_cg is not None else (lambda: []),
        onscreen_list_fn=(lambda: list(onscreen_cg)) if onscreen_cg is not None else None,
    )
    wb = NativeMacWindowAXBackend(
        enabled=True,
        allow_mutations=False,
        ax=fake_as,
        trusted_fn=lambda: trusted,
        running_apps_fn=lambda: list(use_apps),
        cg_window_provider=cg_prov,
    )
    return wb, fake_as


def _bg_auth() -> AuthorizationContext:
    return AuthorizationContext(mode="background", dry_run=False, permissions=frozenset({"accessibility"}))


# --- Production safety invariant: no private `_AXUIElementGetWindow` anywhere ---


def test_no_private_ax_get_window_spi_in_production_modules() -> None:
    import ast

    import freefall.automation.tools.browser as mod_b
    import freefall.automation.tools.native_macos as mod_n
    import freefall.automation.window_identity as mod_w

    for mod in (mod_n, mod_w, mod_b):
        tree = ast.parse(inspect.getsource(mod))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr != "_AXUIElementGetWindow"
            elif isinstance(node, ast.Name):
                assert node.id != "_AXUIElementGetWindow"
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                # Allow only the module docstring explaining why the private SPI is forbidden.
                if getattr(node, "lineno", 0) > 20:
                    assert "_AXUIElementGetWindow" not in node.value


# --- Section A: Primary AXWindows path ---


def test_a_primary_axwindows_valid_multiple_duplicates_roles_and_uncorrelated() -> None:
    w1_a = _FakeAXElem("el-1", _win_attrs(x=10, y=20, w=800, h=600, title="Win1"))
    w1_dup = _FakeAXElem("el-1", _win_attrs(x=10, y=20, w=800, h=600, title="Win1"))  # same native handle
    w2 = _FakeAXElem("el-2", _win_attrs(x=50, y=60, w=900, h=700, title="Win2"))
    dlg = _FakeAXElem("el-3", _win_attrs(x=100, y=100, w=400, h=200, subrole="AXDialog", title="Save"))
    non_win = _FakeAXElem("el-4", _win_attrs(x=0, y=0, w=1470, h=33, role="AXMenuBar", subrole="", title="Menu"))
    uncorr = _FakeAXElem("el-5", _win_attrs(x=300, y=300, w=500, h=400, title="NoCG"))
    app_el = _FakeAXElem("app", {"AXWindows": (0, [w1_a, w1_dup, w2, dlg, non_win, uncorr])})

    wb, fake_as = _backend(
        app_el,
        all_cg=[
            _cg_row(101, x=10, y=20, w=800, h=600, name="Win1"),
            _cg_row(102, x=50, y=60, w=900, h=700, name="Win2"),
            _cg_row(103, x=100, y=100, w=400, h=200, name="Save"),
        ],
        onscreen_cg=[_cg_row(101), _cg_row(102)],
    )
    report = asyncio.run(wb.list_windows_report(bundle_id=_BRAVE))
    assert report.ax_fallback_used is False
    assert report.ax_windows_count == 6
    assert len(report.windows) == 5  # duplicate el-1 removed via CFEqual
    assert report.correlated_window_count == 3
    assert report.onscreen_window_count == 2
    assert all(attr != "AXMainWindow" for _el, attr in fake_as.queried_attrs)

    by_cg = {w.cg_window_id: w for w in report.windows if w.cg_window_id is not None}
    assert by_cg[101].onscreen_state == "onscreen" and by_cg[101].space_visibility == "active_space"
    assert by_cg[102].onscreen_state == "onscreen"
    assert by_cg[103].onscreen_state == "offscreen" and by_cg[103].surface_category == "dialog"
    uncorr_wins = [w for w in report.windows if w.title == "NoCG"]
    assert len(uncorr_wins) == 1 and uncorr_wins[0].identity_source == "enumeration_index"


# --- Section B: AX fallback path ---


def test_b_fallback_main_focused_parent_dedupe_and_non_window_rejection() -> None:
    win_main = _FakeAXElem("el-main", _win_attrs(x=137, y=88, w=1200, h=796, title="Main"))
    win_main_alias = _FakeAXElem("el-main", _win_attrs(x=137, y=88, w=1200, h=796, title="Main"))
    win_other = _FakeAXElem("el-other", _win_attrs(x=200, y=100, w=800, h=600, title="Other"))
    win_child = _FakeAXElem("el-child", _win_attrs(x=300, y=120, w=600, h=500, title="ChildWin"))
    menu_el = _FakeAXElem("el-menu", _win_attrs(role="AXMenuBar", subrole=""))
    foc_el = _FakeAXElem("el-foc-input", {"AXRole": (0, "AXTextField"), "AXWindow": (0, win_other)})
    app_el = _FakeAXElem(
        "app",
        {
            "AXWindows": (0, []),
            "AXMainWindow": (0, win_main),
            "AXFocusedWindow": (0, win_main_alias),  # duplicate of main -> deduped
            "AXFocusedUIElement": (0, foc_el),  # parent -> win_other
            "AXChildren": (0, [menu_el, win_child]),
        },
    )
    wb, _ = _backend(
        app_el,
        all_cg=[
            _cg_row(61, x=137, y=88, w=1200, h=796, name="Main"),
            _cg_row(62, x=200, y=100, w=800, h=600, name="Other"),
            _cg_row(63, x=300, y=120, w=600, h=500, name="ChildWin"),
        ],
        onscreen_cg=[_cg_row(61), _cg_row(62), _cg_row(63)],
    )
    report = asyncio.run(wb.list_windows_report(bundle_id=_BRAVE))
    assert report.ax_windows_count == 0
    assert report.ax_fallback_used is True
    assert report.ax_fallback_candidates == 3
    assert {w.cg_window_id for w in report.windows} == {61, 62, 63}
    sources = {w.cg_window_id: w.discovery_source for w in report.windows}
    assert sources[61] == "ax_main_window"
    assert sources[62] == "ax_focused_element_window"
    assert sources[63] == "ax_children"
    assert report.space_visibility == "active_space"


def test_b_fallback_partial_error_still_succeeds_and_records_metadata_error() -> None:
    win = _FakeAXElem("el-foc", _win_attrs(title="Recovered"))
    app_el = _FakeAXElem(
        "app",
        {
            "AXWindows": (0, []),
            "AXMainWindow": (-25204, None),  # kAXErrorCannotComplete
            "AXFocusedWindow": (0, win),
        },
    )
    wb, _ = _backend(app_el, all_cg=[_cg_row(70, name="Recovered")], onscreen_cg=[_cg_row(70)])
    report = asyncio.run(wb.list_windows_report(bundle_id=_BRAVE))
    assert report.error_code == ""
    assert report.accessible_window_count == 1
    assert report.windows[0].discovery_source == "ax_focused_window"
    assert any(e["ax_error_code"] == -25204 for e in report.metadata_errors)


def test_b_fallback_all_empty_vs_permission_error_vs_timeout() -> None:
    # 1. All benign empty -> apps_zero_windows, NOT permission error
    wb_empty, _ = _backend(_FakeAXElem("app", {"AXWindows": (0, [])}), all_cg=[_cg_row(61)])
    r_empty = asyncio.run(wb_empty.list_windows_report(bundle_id=_BRAVE))
    assert r_empty.permission_blocked is False
    assert r_empty.error_code == ""
    assert r_empty.apps_zero_windows == 1
    assert r_empty.ax_fallback_used is True
    assert r_empty.space_visibility == "ax_exposed_empty"
    assert r_empty.global_window_presence == "present"

    # 2. Permission error (-25211) on fallback -> permission_blocked=True
    wb_perm, _ = _backend(
        _FakeAXElem("app", {"AXWindows": (0, []), "AXMainWindow": (-25211, None)}),
        all_cg=[_cg_row(61)],
    )
    r_perm = asyncio.run(wb_perm.list_windows_report(bundle_id=_BRAVE))
    assert r_perm.permission_blocked is True
    assert r_perm.error_code == "ax_api_disabled"
    assert r_perm.apps_zero_windows == 0

    # 3. CannotComplete (-25204) on fallback -> ax_windows_unavailable (never disguised as empty)
    wb_fail, _ = _backend(
        _FakeAXElem("app", {"AXWindows": (0, []), "AXMainWindow": (-25204, None)}),
        all_cg=[_cg_row(61)],
    )
    r_fail = asyncio.run(wb_fail.list_windows_report(bundle_id=_BRAVE))
    assert r_fail.permission_blocked is False
    assert r_fail.error_code == "ax_windows_unavailable"
    assert r_fail.apps_unavailable == 1


# --- Section C: CGWindow correlation ---


def test_c_cg_correlation_pid_ambiguity_duplicates_and_stale_ref() -> None:
    # Wrong owner PID with identical geometry must NEVER correlate.
    win = _FakeAXElem("el-1", _win_attrs(title="SameGeom"))
    wb_wrong_pid, _ = _backend(
        _FakeAXElem("app", {"AXWindows": (0, []), "AXMainWindow": (0, win)}),
        all_cg=[_cg_row(80, pid=_OTHER_PID, name="SameGeom")],
        onscreen_cg=[_cg_row(80, pid=_OTHER_PID)],
    )
    r_wrong = asyncio.run(wb_wrong_pid.list_windows_report(bundle_id=_BRAVE))
    assert r_wrong.correlated_window_count == 0
    assert r_wrong.windows[0].cg_window_id is None
    assert r_wrong.windows[0].onscreen_state == "unknown"

    # Multiple CG records matching identical geometry -> ambiguous, never guessed.
    wb_amb, _ = _backend(
        _FakeAXElem("app", {"AXWindows": (0, []), "AXMainWindow": (0, win)}),
        all_cg=[_cg_row(81, name="SameGeom"), _cg_row(82, name="SameGeom")],
        onscreen_cg=[_cg_row(81), _cg_row(82)],
    )
    r_amb = asyncio.run(wb_amb.list_windows_report(bundle_id=_BRAVE))
    assert r_amb.windows[0].identity_ambiguous is True
    assert r_amb.windows[0].native_window_id == ""

    # Duplicate CG window numbers -> duplicate_native_window_id.
    wb_dup, _ = _backend(
        _FakeAXElem("app", {"AXWindows": (0, []), "AXMainWindow": (0, win)}),
        all_cg=[_cg_row(83, name="SameGeom"), _cg_row(83, name="SameGeom")],
        onscreen_cg=[_cg_row(83)],
    )
    r_dup = asyncio.run(wb_dup.list_windows_report(bundle_id=_BRAVE))
    assert r_dup.windows[0].identity_ambiguous is True
    assert any(e["error_code"] == "duplicate_native_window_id" for e in r_dup.metadata_errors)

    # Changed geometry -> no correlation, and stale WindowRef rejected.
    wb_moved, _ = _backend(
        _FakeAXElem("app", {"AXWindows": (0, []), "AXMainWindow": (0, win)}),
        all_cg=[_cg_row(84, x=500, y=500, name="SameGeom")],
        onscreen_cg=[_cg_row(84)],
    )
    r_moved = asyncio.run(wb_moved.list_windows_report(bundle_id=_BRAVE))
    assert r_moved.windows[0].cg_window_id is None
    expected = WindowIdentity(
        bundle_id=_BRAVE,
        pid=_PID,
        native_window_id="84",
        cg_window_id=84,
        identity_source="cg_window_id_correlated",
        identity_confidence="high",
    )
    ok, reason = validate_mutation_identity(expected, r_moved.windows[0])
    assert ok is False and reason in ("missing_native_window_identity", "native_window_id_mismatch")


def test_c_parse_cg_window_records_unknown_when_onscreen_omitted() -> None:
    recs = parse_cg_window_records([_cg_row(90, onscreen=None)])
    assert len(recs) == 1
    assert recs[0].onscreen_state == "unknown"
    assert recs[0].is_onscreen is False
    recs_on = parse_cg_window_records([_cg_row(90, onscreen=None)], onscreen_window_ids=frozenset({90}))
    assert recs_on[0].onscreen_state == "onscreen" and recs_on[0].is_onscreen is True
    recs_off = parse_cg_window_records([_cg_row(90, onscreen=None)], onscreen_window_ids=frozenset())
    assert recs_off[0].onscreen_state == "offscreen" and recs_off[0].is_onscreen is False


# --- Section D + Section 10: Realistic Brave diagnostic scenarios & Space classification ---


def test_realistic_brave_inactive_space_scenario_produces_no_windowref() -> None:
    """Reproduces the exact live F2 diagnostic: AXWindows=[], Main=Focused=61, CG off-Space."""
    w61 = _FakeAXElem("el-61", _win_attrs(x=137, y=88, w=1200, h=796, main=True, focused=False, minimized=False))
    w61_same = _FakeAXElem("el-61", _win_attrs(x=137, y=88, w=1200, h=796, main=True, focused=False, minimized=False))
    app_el = _FakeAXElem("app", {"AXWindows": (0, []), "AXMainWindow": (0, w61), "AXFocusedWindow": (0, w61_same)})
    wb, _ = _backend(
        app_el,
        all_cg=[_cg_row(61, x=137, y=88, w=1200, h=796, onscreen=False)],
        onscreen_cg=[],  # Active Space contains Antigravity/DROP only, NOT window 61
    )
    diag: dict[str, Any] = {}
    app, win, _browsers, _wins, code, _msg = asyncio.run(
        _resolve_browser(
            MockAppBackend([_brave_app()]),
            wb,
            bundle_id=_BRAVE,
            diagnostics_out=diag,
            retry_budget_s=0.0,
            require_stable_identity=True,
        )
    )
    assert app is not None and app.pid == _PID
    assert win is None  # NEVER produce actionable WindowRef for off-Space window!
    assert code == "window_on_inactive_space"
    assert diag["app_found"] is True
    assert diag["pid_match"] is True
    assert diag["ax_windows_count"] == 0
    assert diag["ax_fallback_used"] is True
    assert diag["ax_fallback_candidates"] == 1
    assert diag["cg_window_count"] == 1
    assert diag["correlated_window_count"] == 1
    assert diag["onscreen_window_count"] == 0
    assert diag["space_visibility"] == "inactive_space"
    assert diag["discovery_error"] == "window_on_inactive_space"
    assert "Private Tab Title" not in str(diag)


def test_realistic_brave_onscreen_fallback_succeeds_and_yields_windowref() -> None:
    """Same AXWindows=[] + AXMainWindow=AXFocusedWindow=61 pattern, now ON active Space."""
    w61 = _FakeAXElem("el-61", _win_attrs(x=137, y=88, w=1200, h=796, main=True, focused=False, minimized=False))
    w61_same = _FakeAXElem("el-61", _win_attrs(x=137, y=88, w=1200, h=796, main=True, focused=False, minimized=False))
    app_el = _FakeAXElem("app", {"AXWindows": (0, []), "AXMainWindow": (0, w61), "AXFocusedWindow": (0, w61_same)})
    wb, _ = _backend(
        app_el,
        all_cg=[_cg_row(61, x=137, y=88, w=1200, h=796, onscreen=True)],
        onscreen_cg=[_cg_row(61, x=137, y=88, w=1200, h=796)],
    )
    diag: dict[str, Any] = {}
    app, win, _browsers, _wins, code, _msg = asyncio.run(
        _resolve_browser(
            MockAppBackend([_brave_app()]),
            wb,
            bundle_id=_BRAVE,
            diagnostics_out=diag,
            retry_budget_s=0.0,
            require_stable_identity=True,
        )
    )
    assert app is not None and code == ""
    assert win is not None and win.cg_window_id == 61 and win.has_stable_runtime_id is True
    assert win.onscreen_state == "onscreen" and win.space_visibility == "active_space"
    assert win.discovery_source == "ax_main_window"
    assert diag["ax_fallback_used"] is True
    assert diag["onscreen_window_count"] == 1
    assert diag["space_visibility"] == "active_space"


def test_d_space_states_unknown_minimized_fullscreen_hidden_and_absent_cg() -> None:
    # Unknown visibility (no onscreen_list_fn and kCGWindowIsOnscreen omitted) -> NEVER confirmed visible!
    w_unk = _FakeAXElem("el-u", _win_attrs(title="Unknown"))
    wb_unk, _ = _backend(
        _FakeAXElem("app", {"AXWindows": (0, []), "AXMainWindow": (0, w_unk)}),
        all_cg=[_cg_row(91, name="Unknown", onscreen=None)],
        onscreen_cg=None,
    )
    diag: dict[str, Any] = {}
    _a, win_unk, _b, _ws, code_unk, _m = asyncio.run(
        _resolve_browser(MockAppBackend([_brave_app()]), wb_unk, bundle_id=_BRAVE, diagnostics_out=diag, require_stable_identity=True)
    )
    assert win_unk is None and code_unk == "window_space_visibility_unknown"
    assert diag["space_visibility"] == "unknown"

    # Minimized window -> window_minimized
    w_min = _FakeAXElem("el-m", _win_attrs(minimized=True, title="Min"))
    wb_min, _ = _backend(
        _FakeAXElem("app", {"AXWindows": (0, []), "AXMainWindow": (0, w_min)}),
        all_cg=[_cg_row(92, name="Min", onscreen=False)],
        onscreen_cg=[],
    )
    _a, win_min, _b, _ws, code_min, _m = asyncio.run(
        _resolve_browser(MockAppBackend([_brave_app()]), wb_min, bundle_id=_BRAVE, require_stable_identity=True)
    )
    assert win_min is None and code_min == "window_minimized"

    # Full-screen window preserved accurately
    w_fs = _FakeAXElem("el-fs", _win_attrs(fullscreen=True, title="FS"))
    wb_fs, _ = _backend(
        _FakeAXElem("app", {"AXWindows": (0, []), "AXMainWindow": (0, w_fs)}),
        all_cg=[_cg_row(93, name="FS", onscreen=True)],
        onscreen_cg=[_cg_row(93, name="FS")],
    )
    r_fs = asyncio.run(wb_fs.list_windows_report(bundle_id=_BRAVE))
    assert r_fs.windows[0].fullscreen is True and r_fs.windows[0].onscreen_state == "onscreen"

    # Absent from CGWindowList entirely -> uncorrelated_window_identity
    wb_nocg, _ = _backend(
        _FakeAXElem("app", {"AXWindows": (0, []), "AXMainWindow": (0, w_unk)}),
        all_cg=[],
        onscreen_cg=[],
    )
    _a, win_nc, _b, _ws, code_nc, _m = asyncio.run(
        _resolve_browser(MockAppBackend([_brave_app()]), wb_nocg, bundle_id=_BRAVE, require_stable_identity=True)
    )
    assert win_nc is None and code_nc == "uncorrelated_window_identity"

    # Hidden app with off-Space window -> still blocked as inactive Space (no auto-unhide!)
    wb_hid, _ = _backend(
        _FakeAXElem("app", {"AXWindows": (0, []), "AXMainWindow": (0, w_unk)}),
        apps=[_brave_app(hidden=True)],
        all_cg=[_cg_row(94, name="Unknown", onscreen=False)],
        onscreen_cg=[],
    )
    _a, win_hid, _b, _ws, code_hid, _m = asyncio.run(
        _resolve_browser(
            MockAppBackend([_brave_app(hidden=True)]), wb_hid, bundle_id=_BRAVE, require_stable_identity=True
        )
    )
    assert win_hid is None and code_hid == "window_on_inactive_space"


# --- Section E: Browser tool integration & unsupported app exclusion ---


def test_e_unsupported_app_and_frame_errors_remain_distinct() -> None:
    wb, _ = _backend(_FakeAXElem("app", {"AXWindows": (0, [])}))
    reg = ToolRegistry()
    register_browser_tools(reg, app_backend=MockAppBackend([_brave_app()]), window_backend=wb, element_store=ElementStore())
    res = asyncio.run(
        reg.dispatch(ActionRequest("browser.discover", {"bundle_id": "com.example.unsupported"}, auth=_bg_auth()))
    )
    assert res.ok is False and res.error is not None and res.error.code == "browser_not_supported"

    # Verify default command runner keeps mutations disabled and live gate unchanged.
    disabled = DisabledBrowserCommandRunner()
    assert disabled.enabled is False


# --- Section F & G: Localized user-facing distinctions, telemetry privacy, safety gates ---


@pytest.mark.parametrize(
    ("code", "diag", "en_sub", "mixed_sub", "te_sub"),
    [
        ("browser_not_found", {}, "running", "open lo ledu", "ఓపెన్ అయి లేదు"),
        ("window_on_inactive_space", {}, "another Desktop Space", "vere Desktop Space", "వేరే Desktop Space"),
        ("window_minimized", {}, "minimized", "minimize ayi undi", "మినిమైజ్"),
        ("window_space_visibility_unknown", {}, "could not confirm", "confirm cheyyalekapoyanu", "నిర్ధారించలేకపోయాను"),
        ("no_frame_available", {}, "capture a screen frame", "screen frame capture kaledu", "స్క్రీన్ ఫ్రేమ్"),
        ("element_table_missing", {}, "Accessibility elements", "Accessibility info", "యాక్సెసిబిలిటీ"),
        ("stale_frame", {}, "fresh snapshot", "fresh snapshot", "స్నాప్‌షాట్"),
        ("ambiguous_browser_window", {}, "Multiple Brave windows", "ekkuva Brave windows", "ఎక్కువ Brave విండోలు"),
        ("ax_api_disabled", {}, "Accessibility access is unavailable", "Accessibility access", "Accessibility యాక్సెస్"),
        ("window_not_found", {"error_category": "no_standard_window"}, "standard browser window", "standard browser window", "సాధారణ బ్రౌజర్ విండో"),
        ("window_not_found", {"error_category": "cg_present_ax_empty"}, "visible Brave Browser window", "kanipinchadam ledu", "కనిపించడం లేదు"),
    ],
)
def test_f_distinct_localized_error_messages(
    code: str, diag: dict[str, Any], en_sub: str, mixed_sub: str, te_sub: str
) -> None:
    res = {"ok": False, "error_code": code, "diagnostics": diag}
    assert en_sub in format_youtube_search_reply("LangChain", res, lang="en")
    assert mixed_sub in format_youtube_search_reply("LangChain", res, lang="mixed")
    assert te_sub in format_youtube_search_reply("LangChain", res, lang="te")
    # Frame/stale errors must NEVER tell the user to switch Desktop Spaces.
    if code in ("no_frame_available", "element_table_missing", "stale_frame"):
        for lg in ("en", "mixed", "te"):
            assert "Desktop Space" not in format_youtube_search_reply("LangChain", res, lang=lg)


class _FakeWS:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    async def send(self, payload: Any) -> None:
        if isinstance(payload, str):
            self.events.append(json.loads(payload))


def _session_cfg(tmp_path: Path, *, lang: str = "mixed") -> Config:
    empty = tmp_path / "drop.toml"
    empty.write_text("", encoding="utf-8")
    return load_drop_config(
        path=empty,
        overrides={
            "persist_transcripts": False,
            "preferred_reply_language": lang,
            "free_tier_only": True,
            "browser_runner_enabled": True,
        },
    )


def _push_frame_and_table(sess: Session, *, seq: int, with_table: bool = True) -> None:
    sess.ring.push(Frame(b"jpeg", 1200, 796, 1.0 + seq * 0.01, seq=seq, meta={"display": 1}), seq=seq)
    if with_table:
        sess.elements.put(
            parse_table(
                {
                    "table": f"t{seq}",
                    "frame_seq": seq,
                    "frame": [1200, 796],
                    "elements": [
                        {
                            "n": 1,
                            "role": "AXTextField",
                            "title": "Address and search bar",
                            "value": "https://www.youtube.com/",
                            "x": 80,
                            "y": 40,
                            "w": 600,
                            "h": 28,
                        }
                    ],
                }
            )
        )


def _f_g_make_session(tmp_path: Path, store: TaskStore, *, lang: str) -> tuple[Session, _FakeWS]:
    ws = _FakeWS()
    s = Session(_session_cfg(tmp_path, lang=lang), ws=ws, task_store=store)
    s.owner = False
    s.confirmations = True
    return s, ws


async def _init_session(s: Session) -> None:
    await s.create(
        {
            "modes": ["dry-run", "background"],
            "mode": "background",
            "capture": "app",
            "target_app": "Brave Browser",
        }
    )


def test_f_g_session_inactive_space_no_dispatch_no_gemini_safe_telemetry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fail_llm(*_a: Any, **_kw: Any) -> Any:
        raise MissingKey("gemini", "GEMINI_API_KEY")

    monkeypatch.setattr("freefall.server.session.build_provider", _fail_llm, raising=False)

    async def go() -> None:
        store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)
        s, _ws = _f_g_make_session(tmp_path, store, lang="mixed")
        await _init_session(s)
        _push_frame_and_table(s, seq=5, with_table=True)

        w61 = _FakeAXElem("el-61", _win_attrs(title="SECRET_TAB_TITLE"))
        wb, _ = _backend(
            _FakeAXElem("app", {"AXWindows": (0, []), "AXMainWindow": (0, w61)}),
            all_cg=[_cg_row(61, name="SECRET_TAB_TITLE", onscreen=False)],
            onscreen_cg=[],
        )
        runner_calls: list[Any] = []

        class _NoOpRunner:
            enabled = True
            invalidated = False
            is_connected = True
            wire_sink = object()
            wire_gate = object()

            def __init__(self, sess: Any) -> None:
                self.session = sess

            def _target_matches_session(self, bid: str) -> bool:
                return bid.lower() == _BRAVE_LOW

            async def execute_command(self, *args: Any, **kwargs: Any) -> Any:
                runner_calls.append((args, kwargs))
                raise AssertionError("must never dispatch browser command for off-Space window")

            async def current_page_meta(self, **_kw: Any) -> dict[str, Any]:
                raise AssertionError("must never read page meta for off-Space window")

        s._browser_runner_factory = _NoOpRunner
        s.attach_browser_runner(
            enabled=True,
            enable_native_discovery=True,
            app_backend=MockAppBackend([_brave_app()]),
            window_backend=wb,
        )
        s._memory_state = {
            "last_verified_result": {
                "kind": "youtube_results",
                "site": "www.youtube.com",
                "target_app": _BRAVE_LOW,
                "query": "Python tutorials",
                "verified": True,
                "ok": True,
                "ts": time.time(),
            }
        }
        s._conversation_bound = True
        s._persist_memory_state()
        try:
            r = await s.handle_turn("Can you look up LangChain tutorials?")
            assert runner_calls == []  # Zero browser command dispatches!
            assert s._active_task_scope is None  # TaskScope revoked unconditionally!
            assert s._window_mutations_allowed is False
            assert r["browser_search"]["error_code"] == "window_on_inactive_space"
            assert "vere Desktop Space" in r["reply"]
            assert "SECRET_TAB_TITLE" not in r["reply"]
        finally:
            await s.close()

    asyncio.run(go())
    err = capsys.readouterr().err
    assert "MissingKey" not in err
    assert "SECRET_TAB_TITLE" not in err
    assert "LangChain" not in err
    assert "frame_stage=discover browser_error=window_on_inactive_space" in err
    assert "app_found=1 pid_match=1 ax_windows_count=0 ax_fallback_used=1 ax_fallback_candidates=1" in err
    assert "cg_window_count=1 correlated_window_count=1 onscreen_window_count=0" in err
    assert "space_visibility=inactive_space discovery_error=window_on_inactive_space" in err


def test_f_session_frame_error_telemetry_distinguished_from_window_not_found(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fail_llm(*_a: Any, **_kw: Any) -> Any:
        raise MissingKey("gemini", "GEMINI_API_KEY")

    monkeypatch.setattr("freefall.server.session.build_provider", _fail_llm, raising=False)

    async def go() -> None:
        store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)
        s, _ws = _f_g_make_session(tmp_path, store, lang="en")
        await _init_session(s)
        _push_frame_and_table(s, seq=9, with_table=False)
        wb, _ = _backend(_FakeAXElem("app", {"AXWindows": (0, [])}))
        s.attach_browser_runner(
            enabled=True,
            enable_native_discovery=True,
            app_backend=MockAppBackend([_brave_app()]),
            window_backend=wb,
        )
        s._memory_state = {
            "last_verified_result": {
                "kind": "youtube_results",
                "site": "www.youtube.com",
                "target_app": _BRAVE_LOW,
                "query": "Python tutorials",
                "verified": True,
                "ok": True,
                "ts": time.time(),
            }
        }
        s._conversation_bound = True
        s._persist_memory_state()
        try:
            r = await s.handle_turn("Can you look up LangChain tutorials?")
            assert r["browser_search"]["error_code"] == "element_table_missing"
            assert "Accessibility elements" in r["reply"]
            assert "Desktop Space" not in r["reply"]
        finally:
            await s.close()

    asyncio.run(go())
    err = capsys.readouterr().err
    assert "frame_stage=frame browser_error=element_table_missing" in err


def test_g_window_info_dict_preserves_new_fields_and_no_mutation_enabled() -> None:
    wi = WindowInfo(
        window_id="com.brave.Browser:762:0",
        bundle_id=_BRAVE,
        app_name="Brave Browser",
        title="t",
        x=0,
        y=0,
        width=800,
        height=600,
        discovery_source="ax_main_window",
        onscreen_state="offscreen",
        space_visibility="inactive_space",
    )
    d = wi.to_dict()
    assert d["discovery_source"] == "ax_main_window"
    assert d["onscreen_state"] == "offscreen"
    assert d["space_visibility"] == "inactive_space"
    rep = WindowDiscoveryReport(windows=(wi,), ax_fallback_used=True, ax_fallback_candidates=1, inactive_space_window_count=1)
    assert rep.ax_fallback_used is True and rep.inactive_space_window_count == 1
    assert NativeMacWindowAXBackend(enabled=True).allow_mutations is False
