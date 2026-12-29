"""Offline P0.1.16 regression tests: long-lived browser discovery reliability & diagnostics.

Covers all 11 required scenarios:
1. Transient empty AX result followed by a valid correlated window.
2. Permanently empty Accessibility result stops after bounded budget.
3. CG window exists while AX returns zero windows (`cg_present_ax_empty`).
4. AX window exists without correlated native identity (`uncorrelated_window_identity`).
5. Wrong bundle ID or changed PID fails immediately without retry.
6. Dialog-only results are excluded (`no_standard_window`).
7. Ambiguous standard windows fail closed without retry.
8. Stale window ID and minimized windows are rejected without retry.
9. Cancellation, bounded timeout, and disconnect stop discovery immediately.
10. Long-lived reused `NativeMacWindowAXBackend` matches fresh-instance discovery and never retains stale refs.
11. Thread identity diagnostics (`thread_name`, `is_main_thread`) recorded on main and worker threads.
"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass
from typing import Any

from freefall.automation import ToolRegistry
from freefall.automation.contracts import ActionRequest, AuthorizationContext, CancellationError, CancellationToken
from freefall.automation.tools import AppIdentity, MockAppBackend, WindowDiscoveryReport, WindowInfo
from freefall.automation.tools.browser import _resolve_browser, register_browser_tools
from freefall.automation.tools.native_macos import NativeMacWindowAXBackend
from freefall.automation.window_identity import NativeCGWindowListProvider
from freefall.elements import ElementStore

_BRAVE = "com.brave.Browser"
_CHROME = "com.google.chrome"
_PID = 964


def _brave_app(pid: int = _PID) -> AppIdentity:
    return AppIdentity(_BRAVE, "Brave Browser", pid=pid, running=True, active=True, activation_policy="regular")


def _brave_win(
    idx: int = 0,
    *,
    pid: int = _PID,
    cg_id: int | None = 141,
    subrole: str = "AXStandardWindow",
    category: str = "standard_window",
    minimized: bool = False,
    identity_source: str = "cg_window_id_correlated",
    title: str = "Private Tab Title",
) -> WindowInfo:
    return WindowInfo(
        window_id=f"{_BRAVE}:{pid}:{idx}",
        bundle_id=_BRAVE,
        app_name="Brave Browser",
        title=title,
        x=137,
        y=88,
        width=1200,
        height=796,
        ax_available=True,
        minimized=minimized,
        fullscreen=False,
        pid=pid,
        ax_role="AXWindow",
        ax_subrole=subrole,
        surface_category=category,
        native_window_id=str(cg_id) if cg_id is not None else "",
        cg_window_id=cg_id,
        identity_source=identity_source,
        identity_confidence="high" if identity_source == "cg_window_id_correlated" else "low",
    )


class _ScriptedReportBackend:
    def __init__(self, reports: list[WindowDiscoveryReport], *, trusted: bool = True) -> None:
        self._reports = list(reports)
        self._trusted = trusted
        self.calls = 0

    async def is_ax_available(self) -> bool:
        return self._trusted

    async def list_windows_report(self, *, bundle_id: str | None = None) -> WindowDiscoveryReport:
        idx = min(self.calls, len(self._reports) - 1)
        self.calls += 1
        return self._reports[idx]

    async def list_windows(self, *, bundle_id: str | None = None) -> list[WindowInfo]:
        return list((await self.list_windows_report(bundle_id=bundle_id)).windows)


class _DummyRunner:
    def __init__(self, *, connected: bool = True, invalidated: bool = False) -> None:
        self.enabled = True
        self.is_connected = connected
        self.invalidated = invalidated

    async def current_page_meta(self, *, bundle_id: str, window_id: str) -> dict[str, Any]:
        return {"url": "", "title": "", "tabs": []}


def _empty_report(
    *,
    cg_count: int = 0,
    error_code: str = "",
    permission_blocked: bool = False,
    app_errors: tuple[dict[str, Any], ...] = (),
) -> WindowDiscoveryReport:
    return WindowDiscoveryReport(
        windows=(),
        apps_checked=1,
        apps_zero_windows=0 if error_code else 1,
        apps_unavailable=1 if error_code else 0,
        cg_window_count=cg_count,
        correlated_window_count=0,
        ax_trusted=not permission_blocked,
        error_code=error_code,
        permission_blocked=permission_blocked,
        app_errors=app_errors,
        thread_name=threading.current_thread().name,
        is_main_thread=(threading.current_thread() is threading.main_thread()),
    )


def _win_report(wins: list[WindowInfo], *, cg_count: int = 1) -> WindowDiscoveryReport:
    corr = sum(
        1 for w in wins if w.ax_available and w.has_stable_runtime_id and w.identity_source == "cg_window_id_correlated"
    )
    return WindowDiscoveryReport(
        windows=tuple(wins),
        apps_checked=1,
        apps_accessible=sum(1 for w in wins if w.ax_available),
        accessible_window_count=sum(1 for w in wins if w.ax_available),
        cg_window_count=cg_count,
        correlated_window_count=corr,
        ax_trusted=True,
        thread_name=threading.current_thread().name,
        is_main_thread=(threading.current_thread() is threading.main_thread()),
    )


def _discover(
    app_b: Any,
    win_b: Any,
    *,
    runner: Any = None,
    budget_s: float = 0.25,
    interval_s: float = 0.02,
    bundle_id: str = _BRAVE,
    window_id: str = "",
) -> Any:
    reg = ToolRegistry()
    register_browser_tools(
        reg,
        app_backend=app_b,
        window_backend=win_b,
        element_store=ElementStore(),
        command_runner=runner or _DummyRunner(),
        discover_retry_budget_s=budget_s,
        discover_retry_interval_s=interval_s,
    )
    req = ActionRequest(
        tool_id="browser.discover",
        arguments={"bundle_id": bundle_id, **({"window_id": window_id} if window_id else {})},
        auth=AuthorizationContext(mode="background", dry_run=False, permissions=frozenset({"accessibility"})),
    )
    return asyncio.run(reg.dispatch(req, token=CancellationToken()))


# 1. Transient empty AX result followed by a valid correlated window.
def test_1_transient_empty_ax_recovers() -> None:
    wb = _ScriptedReportBackend([_empty_report(cg_count=1), _win_report([_brave_win()])])
    res = _discover(MockAppBackend([_brave_app()]), wb)
    assert res.ok is True
    assert wb.calls == 2
    diag = res.output["diagnostics"]
    assert diag["attempts"] == 2
    assert diag["cg_window_count"] == 1
    assert diag["correlated_window_count"] == 1
    assert diag["selected_native_window_id"] == "141"
    assert "Private Tab Title" not in str(diag)


# 2. Permanently empty Accessibility result stops after bounded budget.
def test_2_permanently_empty_stops_bounded() -> None:
    wb = _ScriptedReportBackend([_empty_report(cg_count=0)])
    res = _discover(MockAppBackend([_brave_app()]), wb, budget_s=0.06, interval_s=0.02)
    assert res.ok is False
    assert res.error is not None and res.error.code == "window_not_found"
    assert 2 <= wb.calls <= 6
    diag = res.output["diagnostics"]
    assert diag["error_category"] == "ax_windows_empty"
    assert diag["cg_window_count"] == 0
    assert diag["attempts"] == wb.calls
    assert diag["elapsed_ms"] >= 0


# 3. CG window exists while AX returns zero windows.
def test_3_cg_present_ax_empty_diagnostic() -> None:
    wb = _ScriptedReportBackend([_empty_report(cg_count=1)])
    res = _discover(MockAppBackend([_brave_app()]), wb, budget_s=0.04, interval_s=0.02)
    assert res.ok is False
    diag = res.output["diagnostics"]
    assert diag["error_category"] == "cg_present_ax_empty"
    assert diag["cg_window_count"] == 1
    assert diag["ax_window_count"] == 0


# 4. AX window exists but correlation failed (enumeration_index only).
def test_4_uncorrelated_identity_rejected_without_retry() -> None:
    win = _brave_win(cg_id=None, identity_source="enumeration_index")
    wb = _ScriptedReportBackend([_win_report([win], cg_count=0)])
    res = _discover(MockAppBackend([_brave_app()]), wb)
    assert res.ok is False
    assert res.error is not None and res.error.code == "uncorrelated_window_identity"
    assert wb.calls == 1
    assert res.output["diagnostics"]["error_category"] == "uncorrelated_window_identity"


# 5. Wrong bundle ID or changed PID fails immediately without retry.
def test_5_wrong_bundle_or_pid_fails_without_retry() -> None:
    wb = _ScriptedReportBackend([_win_report([_brave_win()])])
    res_bundle = _discover(MockAppBackend([_brave_app()]), wb, bundle_id=_CHROME)
    assert res_bundle.ok is False
    assert res_bundle.error is not None and res_bundle.error.code == "browser_not_found"
    assert wb.calls == 0

    diag: dict[str, Any] = {}
    _app, win, _apps, _wins, code, _msg = asyncio.run(
        _resolve_browser(
            MockAppBackend([_brave_app(pid=999)]),
            wb,
            bundle_id=_BRAVE,
            expected_pid=_PID,
            diagnostics_out=diag,
            retry_budget_s=0.2,
        )
    )
    assert win is None and code == "stale_process_id"
    assert wb.calls == 0
    assert diag["error_category"] == "stale_process_id"


# 6. Dialog-only results excluded without retry.
def test_6_dialog_only_excluded() -> None:
    dlg = _brave_win(idx=0, cg_id=3495, subrole="AXDialog", category="dialog")
    wb = _ScriptedReportBackend([_win_report([dlg], cg_count=1)])
    res = _discover(MockAppBackend([_brave_app()]), wb)
    assert res.ok is False
    assert res.error is not None and res.error.code == "window_not_found"
    assert wb.calls == 1
    assert res.output["diagnostics"]["error_category"] == "no_standard_window"


# 7. Ambiguous standard windows fail closed without retry.
def test_7_ambiguous_standard_windows() -> None:
    w1 = _brave_win(idx=0, cg_id=141)
    w2 = _brave_win(idx=1, cg_id=142)
    wb = _ScriptedReportBackend([_win_report([w1, w2], cg_count=2)])
    res = _discover(MockAppBackend([_brave_app()]), wb)
    assert res.ok is False
    assert res.error is not None and res.error.code == "ambiguous_browser_window"
    assert wb.calls == 1
    assert res.output["diagnostics"]["error_category"] == "ambiguous_browser_window"


# 8. Stale window_id and minimized windows rejected without retry.
def test_8_stale_and_minimized_rejected() -> None:
    wb_stale = _ScriptedReportBackend([_win_report([_brave_win(idx=2, cg_id=141)])])
    res_stale = _discover(MockAppBackend([_brave_app()]), wb_stale, window_id=f"{_BRAVE}:{_PID}:0")
    assert res_stale.ok is False
    assert res_stale.error is not None and res_stale.error.code == "stale_target"
    assert wb_stale.calls == 1

    wb_min = _ScriptedReportBackend([_win_report([_brave_win(minimized=True)])])
    res_min = _discover(MockAppBackend([_brave_app()]), wb_min)
    assert res_min.ok is False
    assert res_min.error is not None and res_min.error.code == "window_minimized"
    assert wb_min.calls == 1


# 9. Cancellation, permission_blocked (-25211), and disconnect stop discovery immediately.
def test_9_cancel_permission_blocked_and_disconnect() -> None:
    # Disconnect stops before calling backend.
    wb_disc = _ScriptedReportBackend([_win_report([_brave_win()])])
    res_disc = _discover(MockAppBackend([_brave_app()]), wb_disc, runner=_DummyRunner(connected=False))
    assert res_disc.ok is False
    assert res_disc.error is not None and res_disc.error.code == "wire_disconnected"
    assert wb_disc.calls == 0

    # kAXErrorAPIDisabled (-25211) never retries.
    perm_rep = _empty_report(
        cg_count=1,
        error_code="ax_api_disabled",
        permission_blocked=True,
        app_errors=({"bundle_id": _BRAVE, "pid": _PID, "error_code": "ax_api_disabled", "ax_error_code": -25211},),
    )
    wb_perm = _ScriptedReportBackend([perm_rep])
    res_perm = _discover(MockAppBackend([_brave_app()]), wb_perm, budget_s=0.2, interval_s=0.02)
    assert res_perm.ok is False
    assert res_perm.error is not None and res_perm.error.code == "ax_unavailable"
    assert wb_perm.calls == 1
    assert res_perm.output["diagnostics"]["error_category"] == "ax_api_disabled"
    assert -25211 in res_perm.output["diagnostics"]["ax_error_codes"]

    # Cancelled token raises immediately.
    ct = CancellationToken()
    ct.cancel()
    wb_c = _ScriptedReportBackend([_empty_report()])
    try:
        asyncio.run(
            _resolve_browser(MockAppBackend([_brave_app()]), wb_c, bundle_id=_BRAVE, cancel=ct, retry_budget_s=0.5)
        )
    except CancellationError:
        pass
    else:
        raise AssertionError("expected CancellationError")
    assert wb_c.calls == 0


# 10. Long-lived NativeMacWindowAXBackend matches fresh-instance behavior across empty <-> valid transitions.
@dataclass
class _FakePoint:
    x: float
    y: float


@dataclass
class _FakeSize:
    width: float
    height: float


class _FakeAS:
    kAXValueCGPointType = 1
    kAXValueCGSizeType = 2

    def __init__(self) -> None:
        self.windows: list[dict[str, Any]] = []

    def AXUIElementCreateApplication(self, pid: int) -> dict[str, Any]:
        return {"pid": pid}

    def AXUIElementCopyAttributeValue(self, elem: Any, attr: str, _out: Any) -> tuple[int, Any]:
        if attr == "AXWindows":
            return (0, list(self.windows))
        if attr in elem:
            return (0, elem[attr])
        return (-25212, None)

    def AXUIElementIsAttributeSettable(self, _elem: Any, _attr: str, _out: Any) -> tuple[int, bool]:
        return (0, True)

    def AXValueGetValue(self, val: Any, _kind: int, _out: Any) -> tuple[bool, Any]:
        return (True, val)


def test_10_long_lived_backend_matches_fresh_instance() -> None:
    fake_as = _FakeAS()
    cg_rows = [
        {
            "kCGWindowNumber": 141,
            "kCGWindowOwnerPID": _PID,
            "kCGWindowLayer": 0,
            "kCGWindowBounds": {"X": 137, "Y": 88, "Width": 1200, "Height": 796},
            "kCGWindowName": "YouTube",
        }
    ]
    cg_prov = NativeCGWindowListProvider(enabled=True, list_fn=lambda: cg_rows)
    apps = [_brave_app()]
    long_lived = NativeMacWindowAXBackend(
        enabled=True,
        allow_mutations=False,
        ax=fake_as,
        trusted_fn=lambda: True,
        running_apps_fn=lambda: apps,
        cg_window_provider=cg_prov,
    )

    # First call: AX empty while CG has layer-0 window 141.
    fake_as.windows = []
    r1 = asyncio.run(long_lived.list_windows_report(bundle_id=_BRAVE))
    assert r1.accessible_window_count == 0
    assert r1.cg_window_count == 1
    assert r1.correlated_window_count == 0
    assert r1.ax_trusted is True

    # Second call on the SAME long-lived instance: window now exposed!
    win_elem = {
        "AXPosition": _FakePoint(137, 88),
        "AXSize": _FakeSize(1200, 796),
        "AXTitle": "YouTube",
        "AXRole": "AXWindow",
        "AXSubrole": "AXStandardWindow",
        "AXFullScreen": False,
        "AXMinimized": False,
        "AXMain": True,
    }
    fake_as.windows = [win_elem]
    r2 = asyncio.run(long_lived.list_windows_report(bundle_id=_BRAVE))
    fresh = NativeMacWindowAXBackend(
        enabled=True,
        allow_mutations=False,
        ax=fake_as,
        trusted_fn=lambda: True,
        running_apps_fn=lambda: apps,
        cg_window_provider=cg_prov,
    )
    r_fresh = asyncio.run(fresh.list_windows_report(bundle_id=_BRAVE))
    assert r2.windows[0].cg_window_id == 141
    assert r2.windows[0].native_window_id == r_fresh.windows[0].native_window_id
    assert r2.windows[0].identity_source == r_fresh.windows[0].identity_source
    assert r2.cg_window_count == r_fresh.cg_window_count == 1
    assert r2.correlated_window_count == r_fresh.correlated_window_count == 1

    # Third call: AX goes empty again -> stale element refs cleared.
    fake_as.windows = []
    r3 = asyncio.run(long_lived.list_windows_report(bundle_id=_BRAVE))
    assert r3.accessible_window_count == 0
    assert long_lived._element_refs == {}


# 11. Thread/context diagnostics captured accurately on main and worker threads.
def test_11_thread_diagnostics_main_and_worker() -> None:
    fake_as = _FakeAS()
    cg_prov = NativeCGWindowListProvider(enabled=True, list_fn=lambda: ())
    wb = NativeMacWindowAXBackend(
        enabled=True,
        allow_mutations=False,
        ax=fake_as,
        trusted_fn=lambda: True,
        running_apps_fn=lambda: [_brave_app()],
        cg_window_provider=cg_prov,
    )

    main_rep = asyncio.run(wb.list_windows_report(bundle_id=_BRAVE))
    assert main_rep.is_main_thread is True
    assert main_rep.thread_name != ""

    async def _worker_call() -> WindowDiscoveryReport:
        return await asyncio.to_thread(lambda: asyncio.run(wb.list_windows_report(bundle_id=_BRAVE)))

    worker_rep = asyncio.run(_worker_call())
    assert worker_rep.is_main_thread is False
    assert worker_rep.thread_name != main_rep.thread_name
