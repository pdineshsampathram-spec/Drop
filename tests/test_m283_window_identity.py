"""Offline regression tests for DROP M2.8.3 stable macOS window identity hardening.

Covers all 16 required scenarios, public CGWindowID correlation edge cases,
unique AXIdentifier fallback, LiveInteractionGate native-window binding,
WindowTarget.expected_identity, registry error classification, and honest feedback.
Zero live macOS/AX/CG calls.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

from freefall.automation import (
    ActionError,
    ActionRequest,
    ActionResult,
    AppTarget,
    AuthorizationContext,
    AXWindowCandidate,
    CancellationToken,
    LiveInteractionGate,
    NativeCGWindowListProvider,
    ToolRegistry,
    ToolSpec,
    WindowIdentity,
    WindowTarget,
    correlate_ax_windows_with_cg,
    parse_cg_window_records,
    resolve_app_and_window_target,
    validate_mutation_identity,
)
from freefall.automation.feedback import format_action_feedback
from freefall.automation.tools.backends import AppIdentity, MockWindowAXBackend, WindowInfo
from freefall.automation.tools.native_macos import NativeMacWindowAXBackend
from freefall.automation.window_identity import CGWindowRecord

_BUNDLE = "com.brave.Browser.app.agimnkijcaahngcdmfeangaknmldooml"
_PID = 22977


@dataclass
class _FakeElem:
    key: str
    attrs: dict[str, Any]
    settable: dict[str, bool]


class _FakeCGProvider:
    def __init__(self, rows: list[CGWindowRecord] | None = None, *, raise_exc: Exception | None = None) -> None:
        self.rows = list(rows or [])
        self.raise_exc = raise_exc

    def list_cg_windows(self, *, owner_pid: int | None = None) -> tuple[CGWindowRecord, ...]:
        if self.raise_exc is not None:
            raise self.raise_exc
        if owner_pid is not None:
            return tuple(r for r in self.rows if r.owner_pid == owner_pid)
        return tuple(self.rows)


class _FakeAX:
    kAXValueCGPointType = 1
    kAXValueCGSizeType = 2

    def __init__(
        self,
        windows_by_pid: dict[int, list[_FakeElem | None]],
        *,
        on_set_hook: Any = None,
    ) -> None:
        self.windows_by_pid = windows_by_pid
        self.on_set_hook = on_set_hook
        self.set_calls: list[tuple[str, str, Any]] = []
        self.perform_calls: list[tuple[str, str]] = []

    def AXUIElementCreateApplication(self, pid: int) -> tuple[str, int]:
        return ("app", pid)

    def AXUIElementCopyAttributeValue(self, elem: Any, name: str, _out: Any) -> tuple[int, Any]:
        if isinstance(elem, tuple) and elem[0] == "app":
            if name == "AXWindows":
                wins = self.windows_by_pid.get(elem[1])
                if wins is None:
                    return (-25204, None)
                return (0, list(wins))
            return (-25205, None)
        assert isinstance(elem, _FakeElem)
        if name not in elem.attrs:
            return (-25205, None)
        val = elem.attrs[name]
        if isinstance(val, tuple) and val and val[0] == "__ERR__":
            return (val[1], None)
        return (0, val)

    def AXUIElementIsAttributeSettable(self, elem: Any, name: str, _out: Any) -> tuple[int, bool]:
        assert isinstance(elem, _FakeElem)
        return (0, bool(elem.settable.get(name, False)))

    def AXUIElementSetAttributeValue(self, elem: Any, name: str, value: Any) -> int:
        assert isinstance(elem, _FakeElem)
        self.set_calls.append((elem.key, name, value))
        elem.attrs[name] = value
        if name == "AXMinimized" and value is True:
            elem.attrs["AXMain"] = False
            elem.attrs["AXFocused"] = False
        if self.on_set_hook is not None:
            self.on_set_hook(elem, name, value)
        return 0

    def AXUIElementPerformAction(self, elem: Any, action: str) -> int:
        assert isinstance(elem, _FakeElem)
        self.perform_calls.append((elem.key, action))
        return 0

    def AXValueGetValue(self, val: Any, val_type: int, _out: Any) -> tuple[bool, Any]:
        if val_type == self.kAXValueCGPointType and isinstance(val, tuple) and len(val) == 2:
            return (True, SimpleNamespace(x=val[0], y=val[1]))
        if val_type == self.kAXValueCGSizeType and isinstance(val, tuple) and len(val) == 2:
            return (True, SimpleNamespace(width=val[0], height=val[1]))
        return (False, None)


def _std_elem(
    key: str,
    *,
    title: str = "YouTube",
    pos: tuple[int, int] = (141, 74),
    size: tuple[int, int] = (1200, 840),
    fullscreen: Any = False,
    minimized: bool = False,
    focused: bool = True,
    ax_identifier: str | None = None,
    role: str = "AXWindow",
    subrole: str = "AXStandardWindow",
    minimized_settable: bool = True,
) -> _FakeElem:
    attrs: dict[str, Any] = {
        "AXPosition": pos,
        "AXSize": size,
        "AXTitle": title,
        "AXRole": role,
        "AXSubrole": subrole,
        "AXMain": focused,
        "AXFocused": focused,
        "AXMinimized": minimized,
        "AXFullScreen": fullscreen,
    }
    if ax_identifier is not None:
        attrs["AXIdentifier"] = ax_identifier
    return _FakeElem(
        key=key,
        attrs=attrs,
        settable={"AXPosition": True, "AXSize": True, "AXMinimized": minimized_settable},
    )


def _toolbar_elem(key: str = "toolbar", *, pos: tuple[int, int] = (0, 0)) -> _FakeElem:
    return _FakeElem(
        key=key,
        attrs={
            "AXPosition": pos,
            "AXSize": (1470, 38),
            "AXTitle": "",
            "AXRole": "AXUnknown",
            "AXSubrole": "",
            "AXMain": False,
            "AXFocused": False,
            "AXMinimized": False,
            "AXFullScreen": False,
        },
        settable={"AXPosition": False, "AXSize": False, "AXMinimized": False},
    )


def _helptag_elem(key: str = "helptag") -> _FakeElem:
    return _FakeElem(
        key=key,
        attrs={
            "AXPosition": (100, 100),
            "AXSize": (120, 24),
            "AXTitle": "Tooltip",
            "AXRole": "AXHelpTag",
            "AXSubrole": "",
            "AXMain": False,
            "AXFocused": False,
            "AXMinimized": False,
        },
        settable={},
    )


def _app(pid: int = _PID, bundle_id: str = _BUNDLE) -> AppIdentity:
    return AppIdentity(
        bundle_id=bundle_id,
        display_name="YouTube",
        pid=pid,
        running=True,
        activation_policy="regular",
    )


def _identity_from_info(win: WindowInfo) -> WindowIdentity:
    return WindowIdentity(
        bundle_id=win.bundle_id,
        pid=win.pid,
        native_window_id=win.native_window_id,
        cg_window_id=win.cg_window_id,
        ax_identifier=win.ax_identifier,
        enumeration_index=win.enumeration_index,
        identity_source=win.identity_source,  # type: ignore[arg-type]
        identity_confidence=win.identity_confidence,  # type: ignore[arg-type]
        identity_ambiguous=win.identity_ambiguous,
    )


def _make_gate(
    allowed_window_ids: frozenset[str],
    *,
    ops: frozenset[str] = frozenset({"window.minimize", "window.restore"}),
    bundle_id: str = _BUNDLE,
    clock: Any = None,
) -> LiveInteractionGate:
    kwargs: dict[str, Any] = {
        "enabled": True,
        "allowed_bundle_ids": frozenset({bundle_id}),
        "allowed_window_ids": allowed_window_ids,
        "allowed_operations": ops,
    }
    if clock is not None:
        kwargs["clock"] = clock
    return LiveInteractionGate(**kwargs)


# ------------------------------------------------------------------ Scenarios 1-4 & 15


def test_default_cg_provider_is_disabled_and_parser_filters_invalid_rows() -> None:
    prov = NativeCGWindowListProvider()
    assert prov.enabled is False
    assert prov.list_cg_windows(owner_pid=_PID) == ()

    # Malformed, non-positive, zero-area, or non-dict rows are ignored safely.
    records = parse_cg_window_records(
        [
            "not-a-dict",
            {
                "kCGWindowNumber": 0,
                "kCGWindowOwnerPID": _PID,
                "kCGWindowLayer": 0,
                "kCGWindowBounds": {"X": 0, "Y": 0, "Width": 100, "Height": 100},
            },
            {
                "kCGWindowNumber": 4001,
                "kCGWindowOwnerPID": _PID,
                "kCGWindowLayer": 0,
                "kCGWindowBounds": {"X": 141, "Y": 74, "Width": 1200, "Height": 840},
                "kCGWindowName": "YouTube",
                "kCGWindowIsOnscreen": True,
                "kCGWindowAlpha": 1.0,
            },
            {
                "kCGWindowNumber": 4002,
                "kCGWindowOwnerPID": _PID,
                "kCGWindowLayer": 0,
                "kCGWindowBounds": {"X": 0, "Y": 0, "Width": 0, "Height": 10},
            },
            {
                "kCGWindowNumber": True,
                "kCGWindowOwnerPID": _PID,
                "kCGWindowLayer": 0,
                "kCGWindowBounds": {"X": 0, "Y": 0, "Width": 10, "Height": 10},
            },
        ]
    )
    assert len(records) == 1
    assert records[0].window_number == 4001
    assert records[0].name == "YouTube"

    enabled_prov = NativeCGWindowListProvider(
        enabled=True,
        list_fn=lambda: [
            {
                "kCGWindowNumber": 10,
                "kCGWindowOwnerPID": 111,
                "kCGWindowLayer": 0,
                "kCGWindowBounds": {"X": 0, "Y": 0, "Width": 400, "Height": 300},
            },
            {
                "kCGWindowNumber": 20,
                "kCGWindowOwnerPID": 222,
                "kCGWindowLayer": 0,
                "kCGWindowBounds": {"X": 0, "Y": 0, "Width": 400, "Height": 300},
            },
        ],
    )
    assert [r.window_number for r in enabled_prov.list_cg_windows(owner_pid=222)] == [20]


def test_scenarios_1_2_3_4_15_ordering_toolbar_helptag_index_shift_minimize_restore() -> None:
    """Standard window shifts :1 -> :2 -> :0 across toolbar & AXHelpTag churn; CGWindowID stays 4001."""
    yt = _std_elem("yt_std", title="YouTube", pos=(141, 74), size=(1200, 840))
    tb = _toolbar_elem("tb_strip")
    ht = _helptag_elem("help_tag")
    cg_rec = CGWindowRecord(
        window_number=4001, owner_pid=_PID, x=141, y=74, width=1200, height=840, layer=0, name="YouTube"
    )

    # Initial discovery: [toolbar, yt] -> yt is at index 1.
    ax = _FakeAX({_PID: [tb, yt]})
    cg = _FakeCGProvider([cg_rec])
    backend = NativeMacWindowAXBackend(
        enabled=True,
        allow_mutations=True,
        ax=ax,
        trusted_fn=lambda: True,
        running_apps_fn=lambda: [_app()],
        cg_window_provider=cg,
    )

    rep1 = asyncio.run(backend.list_windows_report())
    yt_win1 = next(w for w in rep1.windows if w.surface_category == "standard_window")
    assert yt_win1.enumeration_index == 1
    assert yt_win1.cg_window_id == 4001
    assert yt_win1.native_window_id == "4001"
    assert yt_win1.identity_source == "cg_window_id_correlated"
    assert yt_win1.identity_confidence == "high"
    assert yt_win1.has_stable_runtime_id is True
    assert yt_win1.runtime_identity_key == f"{_BUNDLE}:{_PID}:cg:4001"
    expected = _identity_from_info(yt_win1)

    # Insert AXHelpTag before toolbar -> yt shifts to index 2.
    ax.windows_by_pid[_PID] = [ht, tb, yt]
    resolved2, err2 = asyncio.run(
        backend.resolve_current_window_by_identity(
            expected, expected_role="AXWindow", expected_subrole="AXStandardWindow", expected_category="standard_window"
        )
    )
    assert err2 == "ok" and resolved2 is not None and resolved2.enumeration_index == 2

    # Remove toolbar & AXHelpTag -> yt shifts to index 0; during minimize write, shift it back to index 1!
    ax.windows_by_pid[_PID] = [yt]

    def shift_during_transition(_elem: _FakeElem, name: str, _val: Any) -> None:
        if name == "AXMinimized":
            ax.windows_by_pid[_PID] = [tb, yt] if _val else [ht, tb, yt]

    ax.on_set_hook = shift_during_transition

    gate = _make_gate(frozenset({"4001"}))
    tok_min, st_min = gate.issue_token(
        bundle_id=_BUNDLE,
        window_id=yt_win1.window_id,
        pid=_PID,
        operation="window.minimize",
        native_window_id="4001",
        identity_source="cg_window_id_correlated",
    )
    assert st_min == "issued" and tok_min is not None
    res_min = asyncio.run(
        backend.execute_supervised_minimize_by_identity(
            expected,
            live_gate=gate,
            token_id=tok_min.token_id,
            expected_role="AXWindow",
            expected_subrole="AXStandardWindow",
            expected_category="standard_window",
        )
    )
    assert res_min["ok"] is True
    assert res_min["status"] == "succeeded"
    assert res_min["verified"] is True
    assert res_min["window"]["enumeration_index"] == 1
    assert res_min["window"]["minimized"] is True
    assert ax.set_calls == [("yt_std", "AXMinimized", True)]

    # Restore with its own token while index shifts 1 -> 2 during transition.
    tok_res, st_res = gate.issue_token(
        bundle_id=_BUNDLE,
        window_id=yt_win1.window_id,
        pid=_PID,
        operation="window.restore",
        native_window_id="4001",
        identity_source="cg_window_id_correlated",
    )
    assert st_res == "issued" and tok_res is not None
    res_restore = asyncio.run(
        backend.execute_supervised_restore_by_identity(
            expected,
            live_gate=gate,
            token_id=tok_res.token_id,
            expected_role="AXWindow",
            expected_subrole="AXStandardWindow",
            expected_category="standard_window",
        )
    )
    assert res_restore["ok"] is True
    assert res_restore["status"] == "succeeded"
    assert res_restore["verified"] is True
    assert res_restore["window"]["enumeration_index"] == 2
    assert res_restore["window"]["minimized"] is False


# ------------------------------------------------------------------ Scenarios 5, 6, 10, 11


def test_scenario_5_multiple_windows_same_app() -> None:
    w1 = _std_elem("win_a", title="Doc A", pos=(10, 40), size=(600, 400))
    w2 = _std_elem("win_b", title="Doc B", pos=(650, 40), size=(600, 400))
    cgs = [
        CGWindowRecord(5001, _PID, 10, 40, 600, 400, layer=0, name="Doc A"),
        CGWindowRecord(5002, _PID, 650, 40, 600, 400, layer=0, name="Doc B"),
    ]
    ax = _FakeAX({_PID: [w2, w1]})
    backend = NativeMacWindowAXBackend(
        enabled=True,
        allow_mutations=True,
        ax=ax,
        trusted_fn=lambda: True,
        running_apps_fn=lambda: [_app()],
        cg_window_provider=_FakeCGProvider(cgs),
    )
    rep = asyncio.run(backend.list_windows_report())
    by_title = {w.title: w for w in rep.windows}
    assert by_title["Doc A"].cg_window_id == 5001
    assert by_title["Doc B"].cg_window_id == 5002
    assert by_title["Doc A"].runtime_identity_key != by_title["Doc B"].runtime_identity_key


def test_scenario_6_duplicate_titles_and_identical_geometry_fail_closed() -> None:
    w1 = _std_elem("dup1", title="Untitled", pos=(100, 100), size=(800, 600))
    w2 = _std_elem("dup2", title="Untitled", pos=(100, 100), size=(800, 600))
    cgs = [
        CGWindowRecord(6001, _PID, 100, 100, 800, 600, layer=0, name="Untitled"),
        CGWindowRecord(6002, _PID, 100, 100, 800, 600, layer=0, name="Untitled"),
    ]
    ax = _FakeAX({_PID: [w1, w2]})
    backend = NativeMacWindowAXBackend(
        enabled=True,
        allow_mutations=True,
        ax=ax,
        trusted_fn=lambda: True,
        running_apps_fn=lambda: [_app()],
        cg_window_provider=_FakeCGProvider(cgs),
    )
    rep = asyncio.run(backend.list_windows_report())
    assert all(w.identity_ambiguous is True for w in rep.windows)
    assert all(w.native_window_id == "" for w in rep.windows)
    assert all(w.identity_confidence == "none" for w in rep.windows)

    expected = WindowIdentity(
        bundle_id=_BUNDLE,
        pid=_PID,
        native_window_id="6001",
        cg_window_id=6001,
        identity_source="cg_window_id_correlated",
        identity_confidence="high",
    )
    gate = _make_gate(frozenset({"6001"}))
    tok, _ = gate.issue_token(
        bundle_id=_BUNDLE,
        window_id=f"{_BUNDLE}:{_PID}:0",
        pid=_PID,
        operation="window.minimize",
        native_window_id="6001",
        identity_source="cg_window_id_correlated",
    )
    assert tok is not None
    res = asyncio.run(backend.execute_supervised_minimize_by_identity(expected, live_gate=gate, token_id=tok.token_id))
    assert res["ok"] is False
    assert res["error_code"] == "cg_correlation_ambiguous"
    assert gate.active_token_count() == 1
    assert ax.set_calls == []


def test_scenario_10_missing_native_identity_and_ax_identifier_fallback() -> None:
    # Missing CG and AXIdentifier -> enumeration_index only (rejected for live mutation and token issuance).
    id_map = correlate_ax_windows_with_cg(
        bundle_id=_BUNDLE,
        pid=_PID,
        ax_items=[AXWindowCandidate(0, 10, 20, 800, 600, title="NoID", surface_category="standard_window")],
        cg_records=[],
    )
    assert id_map[0].identity_source == "enumeration_index"
    assert id_map[0].has_stable_runtime_id is False
    gate = _make_gate(frozenset({f"{_BUNDLE}:{_PID}:0"}))
    tok_bad, err_bad = gate.issue_token(
        bundle_id=_BUNDLE,
        window_id=f"{_BUNDLE}:{_PID}:0",
        pid=_PID,
        operation="window.minimize",
        identity_source="enumeration_index",
    )
    assert tok_bad is None and err_bad == "enumeration_index_only_rejected"

    # Unique AXIdentifier fallback -> medium confidence, stable within PID.
    id_map_unique = correlate_ax_windows_with_cg(
        bundle_id=_BUNDLE,
        pid=_PID,
        ax_items=[
            AXWindowCandidate(
                0, 10, 20, 800, 600, title="A", ax_identifier="win-alpha", surface_category="standard_window"
            ),
            AXWindowCandidate(
                1, 50, 60, 800, 600, title="B", ax_identifier="win-beta", surface_category="standard_window"
            ),
        ],
        cg_records=[],
    )
    assert id_map_unique[0].identity_source == "ax_identifier"
    assert id_map_unique[0].identity_confidence == "medium"
    assert id_map_unique[0].native_window_id == "win-alpha"
    assert id_map_unique[0].has_stable_runtime_id is True

    # Duplicate AXIdentifier -> ambiguous, no native_window_id.
    id_map_dup = correlate_ax_windows_with_cg(
        bundle_id=_BUNDLE,
        pid=_PID,
        ax_items=[
            AXWindowCandidate(
                0, 10, 20, 800, 600, title="A", ax_identifier="dup-id", surface_category="standard_window"
            ),
            AXWindowCandidate(
                1, 50, 60, 800, 600, title="B", ax_identifier="dup-id", surface_category="standard_window"
            ),
        ],
        cg_records=[],
    )
    assert id_map_dup[0].identity_ambiguous is True
    assert id_map_dup[0].correlation_error == "duplicate_native_window_id"
    assert id_map_dup[1].identity_ambiguous is True


def test_scenario_11_cg_correlation_ambiguity_many_to_one_and_dup_cg() -> None:
    # 2 AX windows match 1 CG record (many-to-1).
    m1 = correlate_ax_windows_with_cg(
        bundle_id=_BUNDLE,
        pid=_PID,
        ax_items=[
            AXWindowCandidate(0, 10, 20, 800, 600, title="", surface_category="standard_window"),
            AXWindowCandidate(1, 11, 21, 800, 600, title="", surface_category="standard_window"),
        ],
        cg_records=[CGWindowRecord(7001, _PID, 10, 20, 800, 600, layer=0, name="")],
    )
    assert m1[0].identity_ambiguous is True and m1[0].correlation_error == "cg_correlation_ambiguous"
    assert m1[1].identity_ambiguous is True and m1[1].correlation_error == "cg_correlation_ambiguous"

    # Duplicate kCGWindowNumber in CG list.
    m2 = correlate_ax_windows_with_cg(
        bundle_id=_BUNDLE,
        pid=_PID,
        ax_items=[AXWindowCandidate(0, 10, 20, 800, 600, title="Main", surface_category="standard_window")],
        cg_records=[
            CGWindowRecord(7002, _PID, 10, 20, 800, 600, layer=0, name="Main"),
            CGWindowRecord(7002, _PID, 10, 20, 800, 600, layer=0, name="Main"),
        ],
    )
    assert m2[0].identity_ambiguous is True
    assert m2[0].correlation_error == "duplicate_native_window_id"


# ------------------------------------------------------------------ Scenarios 7, 8, 9, 12, 13, 14


def test_scenarios_7_8_9_12_closed_restart_replacement_role_drift_preserve_token() -> None:
    expected = WindowIdentity(
        bundle_id=_BUNDLE,
        pid=_PID,
        native_window_id="8001",
        cg_window_id=8001,
        enumeration_index=0,
        identity_source="cg_window_id_correlated",
        identity_confidence="high",
    )
    gate = _make_gate(frozenset({"8001"}))
    tok, _ = gate.issue_token(
        bundle_id=_BUNDLE,
        window_id=f"{_BUNDLE}:{_PID}:0",
        pid=_PID,
        operation="window.minimize",
        native_window_id="8001",
        identity_source="cg_window_id_correlated",
    )
    assert tok is not None

    # Scenario 7: Window closed between discovery and execution.
    ax_closed = _FakeAX({_PID: []})
    b_closed = NativeMacWindowAXBackend(
        enabled=True, allow_mutations=True, ax=ax_closed, trusted_fn=lambda: True, running_apps_fn=lambda: [_app()]
    )
    r_closed = asyncio.run(
        b_closed.execute_supervised_minimize_by_identity(expected, live_gate=gate, token_id=tok.token_id)
    )
    assert (
        r_closed["ok"] is False
        and r_closed["status"] == "not_available"
        and r_closed["error_code"] == "window_disappeared"
    )
    assert gate.active_token_count() == 1 and ax_closed.set_calls == []

    # Scenario 8: App restarted with new PID even if CGWindowID reused.
    new_pid = 99999
    yt_new_pid = _std_elem("new_pid_yt")
    ax_restart = _FakeAX({new_pid: [yt_new_pid]})
    b_restart = NativeMacWindowAXBackend(
        enabled=True,
        allow_mutations=True,
        ax=ax_restart,
        trusted_fn=lambda: True,
        running_apps_fn=lambda: [_app(pid=new_pid)],
        cg_window_provider=_FakeCGProvider(
            [CGWindowRecord(8001, new_pid, 141, 74, 1200, 840, layer=0, name="YouTube")]
        ),
    )
    r_restart = asyncio.run(
        b_restart.execute_supervised_minimize_by_identity(expected, live_gate=gate, token_id=tok.token_id)
    )
    assert (
        r_restart["ok"] is False and r_restart["status"] == "refused" and r_restart["error_code"] == "stale_process_id"
    )
    assert gate.active_token_count() == 1 and ax_restart.set_calls == []

    # Scenario 8b: PID reused by an unrelated app (same PID and CGWindowID, different bundle ID).
    other_bid = "com.other.unrelated"
    other_win_elem = _std_elem("other_app_win")
    ax_reuse = _FakeAX({_PID: [other_win_elem]})
    b_reuse = NativeMacWindowAXBackend(
        enabled=True,
        allow_mutations=True,
        ax=ax_reuse,
        trusted_fn=lambda: True,
        running_apps_fn=lambda: [_app(pid=_PID, bundle_id=other_bid)],
        cg_window_provider=_FakeCGProvider([CGWindowRecord(8001, _PID, 141, 74, 1200, 840, layer=0, name="YouTube")]),
    )
    r_reuse = asyncio.run(
        b_reuse.execute_supervised_minimize_by_identity(expected, live_gate=gate, token_id=tok.token_id)
    )
    assert r_reuse["ok"] is False and r_reuse["error_code"] == "window_disappeared"
    assert gate.active_token_count() == 1 and ax_reuse.set_calls == []
    other_info = WindowInfo(
        window_id=f"{other_bid}:{_PID}:0",
        bundle_id=other_bid,
        app_name="Other",
        title="Other",
        x=141,
        y=74,
        width=1200,
        height=840,
        pid=_PID,
        fullscreen=False,
        surface_category="standard_window",
        native_window_id="8001",
        cg_window_id=8001,
        identity_source="cg_window_id_correlated",
    )
    ok_other, err_other = gate.consume_and_authorize(
        token_id=tok.token_id, window=other_info, operation="window.minimize"
    )
    assert ok_other is False and err_other == "bundle_not_allowlisted"
    assert gate.active_token_count() == 1

    # Scenario 9: Native window ID replaced at same index 0.
    yt_replaced = _std_elem("replaced_yt")
    ax_rep = _FakeAX({_PID: [yt_replaced]})
    b_rep = NativeMacWindowAXBackend(
        enabled=True,
        allow_mutations=True,
        ax=ax_rep,
        trusted_fn=lambda: True,
        running_apps_fn=lambda: [_app()],
        cg_window_provider=_FakeCGProvider([CGWindowRecord(8999, _PID, 141, 74, 1200, 840, layer=0, name="YouTube")]),
    )
    r_rep = asyncio.run(b_rep.execute_supervised_minimize_by_identity(expected, live_gate=gate, token_id=tok.token_id))
    assert r_rep["ok"] is False and r_rep["status"] == "refused" and r_rep["error_code"] == "native_window_id_mismatch"
    assert gate.active_token_count() == 1 and ax_rep.set_calls == []

    # Scenario 12: Role/subrole drifted before token consumption.
    drifted = _std_elem("drifted_strip", role="AXUnknown", subrole="")
    ax_drift = _FakeAX({_PID: [drifted]})
    b_drift = NativeMacWindowAXBackend(
        enabled=True,
        allow_mutations=True,
        ax=ax_drift,
        trusted_fn=lambda: True,
        running_apps_fn=lambda: [_app()],
        cg_window_provider=_FakeCGProvider([CGWindowRecord(8001, _PID, 141, 74, 1200, 840, layer=0, name="YouTube")]),
    )
    r_drift = asyncio.run(
        b_drift.execute_supervised_minimize_by_identity(
            expected,
            live_gate=gate,
            token_id=tok.token_id,
            expected_role="AXWindow",
            expected_subrole="AXStandardWindow",
            expected_category="standard_window",
        )
    )
    assert r_drift["ok"] is False and r_drift["status"] == "refused" and r_drift["error_code"] == "identity_mismatch"
    assert gate.active_token_count() == 1 and ax_drift.set_calls == []

    # validate_mutation_identity rejects index-only expected directly.
    win_idx = WindowInfo(
        window_id=f"{_BUNDLE}:{_PID}:0",
        bundle_id=_BUNDLE,
        app_name="YouTube",
        title="YouTube",
        x=0,
        y=0,
        width=800,
        height=600,
        pid=_PID,
        identity_source="enumeration_index",
        enumeration_index=0,
    )
    ok_idx, err_idx = validate_mutation_identity(
        WindowIdentity(bundle_id=_BUNDLE, pid=_PID, enumeration_index=0, identity_source="enumeration_index"),
        win_idx,
    )
    assert ok_idx is False and err_idx == "enumeration_index_only_rejected"


def test_scenario_13_token_binding_rejects_wrong_native_window_id() -> None:
    gate = _make_gate(frozenset({"9001", "9002"}))
    tok, st = gate.issue_token(
        bundle_id=_BUNDLE,
        window_id=f"{_BUNDLE}:{_PID}:0",
        pid=_PID,
        operation="window.minimize",
        native_window_id="9001",
        identity_source="cg_window_id_correlated",
    )
    assert st == "issued" and tok is not None

    wrong_win = WindowInfo(
        window_id=f"{_BUNDLE}:{_PID}:0",
        bundle_id=_BUNDLE,
        app_name="YouTube",
        title="Other",
        x=0,
        y=0,
        width=800,
        height=600,
        pid=_PID,
        fullscreen=False,
        surface_category="standard_window",
        native_window_id="9002",
        cg_window_id=9002,
        identity_source="cg_window_id_correlated",
    )
    ok_w, err_w = gate.consume_and_authorize(token_id=tok.token_id, window=wrong_win, operation="window.minimize")
    assert ok_w is False and err_w == "native_window_id_mismatch"
    assert gate.active_token_count() == 1

    right_win = WindowInfo(
        window_id=f"{_BUNDLE}:{_PID}:5",  # shifted enumeration index still succeeds!
        bundle_id=_BUNDLE,
        app_name="YouTube",
        title="YouTube",
        x=0,
        y=0,
        width=800,
        height=600,
        pid=_PID,
        fullscreen=False,
        surface_category="standard_window",
        native_window_id="9001",
        cg_window_id=9001,
        identity_source="cg_window_id_correlated",
    )
    ok_r, err_r = gate.consume_and_authorize(token_id=tok.token_id, window=right_win, operation="window.minimize")
    assert ok_r is True and err_r == "authorized"
    assert gate.active_token_count() == 0


def test_scenario_14_fullscreen_transition_and_unavailable_preserve_token() -> None:
    expected = WindowIdentity(
        bundle_id=_BUNDLE,
        pid=_PID,
        native_window_id="9101",
        cg_window_id=9101,
        identity_source="cg_window_id_correlated",
        identity_confidence="high",
    )
    gate = _make_gate(frozenset({"9101"}))
    tok, _ = gate.issue_token(
        bundle_id=_BUNDLE,
        window_id=f"{_BUNDLE}:{_PID}:0",
        pid=_PID,
        operation="window.minimize",
        native_window_id="9101",
        identity_source="cg_window_id_correlated",
    )
    assert tok is not None

    # Full-screen flipped False -> True before mutation.
    yt_fs = _std_elem("yt_fs", fullscreen=True)
    ax_fs = _FakeAX({_PID: [yt_fs]})
    b_fs = NativeMacWindowAXBackend(
        enabled=True,
        allow_mutations=True,
        ax=ax_fs,
        trusted_fn=lambda: True,
        running_apps_fn=lambda: [_app()],
        cg_window_provider=_FakeCGProvider([CGWindowRecord(9101, _PID, 141, 74, 1200, 840, layer=0, name="YouTube")]),
    )
    r_fs = asyncio.run(b_fs.execute_supervised_minimize_by_identity(expected, live_gate=gate, token_id=tok.token_id))
    assert r_fs["ok"] is False and r_fs["status"] == "refused" and r_fs["error_code"] == "window_is_fullscreen"
    assert gate.active_token_count() == 1 and ax_fs.set_calls == []

    # AXFullScreen unavailable (kAXErrorAttributeUnsupported) -> conservative refusal.
    yt_un = _std_elem("yt_un", fullscreen=("__ERR__", -25205))
    ax_un = _FakeAX({_PID: [yt_un]})
    b_un = NativeMacWindowAXBackend(
        enabled=True,
        allow_mutations=True,
        ax=ax_un,
        trusted_fn=lambda: True,
        running_apps_fn=lambda: [_app()],
        cg_window_provider=_FakeCGProvider([CGWindowRecord(9101, _PID, 141, 74, 1200, 840, layer=0, name="YouTube")]),
    )
    r_un = asyncio.run(b_un.execute_supervised_minimize_by_identity(expected, live_gate=gate, token_id=tok.token_id))
    assert r_un["ok"] is False and r_un["status"] == "refused" and r_un["error_code"] == "fullscreen_state_unavailable"
    assert gate.active_token_count() == 1 and ax_un.set_calls == []


# ------------------------------------------------------------------ Scenario 16 + Feedback + Targeting


def test_scenario_16_cancellation_timeout_mode_policy_and_cg_error_resilience() -> None:
    expected = WindowIdentity(
        bundle_id=_BUNDLE,
        pid=_PID,
        native_window_id="9201",
        cg_window_id=9201,
        identity_source="cg_window_id_correlated",
        identity_confidence="high",
    )
    gate = _make_gate(frozenset({"9201"}))
    tok, _ = gate.issue_token(
        bundle_id=_BUNDLE,
        window_id=f"{_BUNDLE}:{_PID}:0",
        pid=_PID,
        operation="window.minimize",
        native_window_id="9201",
        identity_source="cg_window_id_correlated",
    )
    assert tok is not None

    yt = _std_elem("yt_c")
    ax = _FakeAX({_PID: [yt]})
    backend = NativeMacWindowAXBackend(
        enabled=True,
        allow_mutations=True,
        ax=ax,
        trusted_fn=lambda: True,
        running_apps_fn=lambda: [_app()],
        cg_window_provider=_FakeCGProvider([CGWindowRecord(9201, _PID, 141, 74, 1200, 840, layer=0, name="YouTube")]),
    )
    ct = CancellationToken()
    ct.cancel("user_stop")
    r_cancel = asyncio.run(
        backend.execute_supervised_minimize_by_identity(
            expected, live_gate=gate, token_id=tok.token_id, cancellation_token=ct
        )
    )
    assert r_cancel["ok"] is False and r_cancel["status"] == "cancelled"
    assert gate.active_token_count() == 1 and ax.set_calls == []

    # CG provider raising degrades safely and logs metadata_errors without crashing discovery.
    b_err = NativeMacWindowAXBackend(
        enabled=True,
        allow_mutations=False,
        ax=ax,
        trusted_fn=lambda: True,
        running_apps_fn=lambda: [_app()],
        cg_window_provider=_FakeCGProvider(raise_exc=RuntimeError("boom")),
    )
    rep_err = asyncio.run(b_err.list_windows_report())
    assert rep_err.accessible_window_count == 1
    assert any(m["error_code"] == "cg_window_list_error" for m in rep_err.metadata_errors)

    # ToolRegistry mode policy blocks mutating tool in guide mode; timeout bounds slow handler.
    reg = ToolRegistry()
    spec = ToolSpec(
        tool_id="window.minimize",
        description="Minimize a window",
        safety="reversible",
        requires_verification=False,
        default_timeout_s=1.0,
    )

    async def slow_handler(_req: ActionRequest, _cancel: CancellationToken) -> dict[str, Any]:
        await asyncio.sleep(0.5)
        return {"ok": True}

    reg.register(spec, slow_handler)
    r_guide = asyncio.run(
        reg.dispatch(ActionRequest(tool_id="window.minimize", arguments={}, auth=AuthorizationContext(mode="guide")))
    )
    assert r_guide.status == "denied"
    r_to = asyncio.run(
        reg.dispatch(
            ActionRequest(
                tool_id="window.minimize",
                arguments={},
                timeout_s=0.05,
                auth=AuthorizationContext(mode="drive", dry_run=False, drive_consent=True),
            )
        )
    )
    assert r_to.status == "timed_out"


@pytest.mark.parametrize(
    ("status", "code", "needle"),
    [
        ("refused", "enumeration_index_only_rejected", "enumeration index"),
        ("refused", "native_window_id_mismatch", "native runtime identity"),
        ("refused", "duplicate_native_window_id", "same native identifier"),
        ("refused", "missing_native_window_identity", "stable native window identifier"),
        ("refused", "identity_mismatch", "role, subrole, or category"),
        ("refused", "stale_process_id", "process ID changed"),
        ("refused", "stale_target", "stale"),
        ("clarification_required", "ambiguous_window_identity", "ambiguous identity"),
        ("clarification_required", "cg_correlation_ambiguous", "CoreGraphics window ID"),
    ],
)
def test_identity_failure_codes_and_feedback_messages(status: str, code: str, needle: str) -> None:
    res = ActionResult(
        request_id="req1",
        tool_id="window.minimize",
        task_id="task1",
        status=status,  # type: ignore[arg-type]
        error=ActionError(code=code, message=code, phase="execution"),
    )
    msg = format_action_feedback(res)
    assert needle.lower() in msg.lower()


def test_registry_classifies_identity_error_codes_and_targeting_expected_identity() -> None:
    reg = ToolRegistry()
    for code, expected_status in (
        ("enumeration_index_only_rejected", "refused"),
        ("native_window_id_mismatch", "refused"),
        ("duplicate_native_window_id", "refused"),
        ("missing_native_window_identity", "refused"),
        ("identity_mismatch", "refused"),
        ("stale_process_id", "refused"),
        ("ambiguous_window_identity", "clarification_required"),
        ("cg_correlation_ambiguous", "clarification_required"),
    ):
        tid = f"test.{code}"
        reg.register(
            ToolSpec(tool_id=tid, description="test", safety="read_only"),
            lambda _r, _c, _code=code: _return_err(_code),
        )
        res = asyncio.run(
            reg.dispatch(
                ActionRequest(tool_id=tid, arguments={}, auth=AuthorizationContext(mode="guide", dry_run=False))
            )
        )
        assert res.status == expected_status, f"{code} -> {res.status}"

    # WindowTarget.expected_identity resolves across index shift and rejects index-only.
    win = WindowInfo(
        window_id=f"{_BUNDLE}:{_PID}:2",
        bundle_id=_BUNDLE,
        app_name="YouTube",
        title="YouTube",
        x=141,
        y=74,
        width=1200,
        height=840,
        pid=_PID,
        ax_role="AXWindow",
        ax_subrole="AXStandardWindow",
        surface_category="standard_window",
        native_window_id="4001",
        cg_window_id=4001,
        identity_source="cg_window_id_correlated",
        identity_confidence="high",
    )
    mb = MockWindowAXBackend([win])
    res_ok = asyncio.run(
        resolve_app_and_window_target(
            WindowTarget(
                app=AppTarget(bundle_id=_BUNDLE, pid=_PID),
                ax_role="AXWindow",
                ax_subrole="AXStandardWindow",
                surface_category="standard_window",
                expected_identity={
                    "pid": _PID,
                    "native_window_id": "4001",
                    "cg_window_id": 4001,
                    "identity_source": "cg_window_id_correlated",
                },
            ),
            window_backend=mb,
        )
    )
    assert res_ok.app_state == "resolved" and res_ok.window is not None and res_ok.window.window_id.endswith(":2")

    res_idx = asyncio.run(
        resolve_app_and_window_target(
            WindowTarget(
                app=AppTarget(bundle_id=_BUNDLE, pid=_PID),
                expected_identity={"identity_source": "enumeration_index"},
            ),
            window_backend=mb,
        )
    )
    assert res_idx.app_state == "stale" and res_idx.error_code == "enumeration_index_only_rejected"


async def _return_err(code: str) -> dict[str, Any]:
    return {"ok": False, "error_code": code, "message": code}
