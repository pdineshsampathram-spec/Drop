"""Offline regression tests for DROP M2.8.1 native full-screen safety hardening.

Strictly offline — uses synthetic AX dicts modeled on the verified YouTube Brave PWA
live finding (`AXFullScreen == True`, `movable == False`, `AXMinimized == False`).
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from freefall.automation import (
    ActionRequest,
    AppTarget,
    AuthorizationContext,
    CancellationToken,
    DisplayGeometry,
    LiveInteractionGate,
    StaticDisplayGeometryProvider,
    WindowTarget,
    build_window_action_plan,
    plan_window_geometry,
)
from freefall.automation.feedback import format_action_feedback
from freefall.automation.tools import AppIdentity, MockWindowAXBackend, WindowInfo, build_m2_registry
from freefall.automation.tools.native_macos import AXOperationError, NativeMacWindowAXBackend

_YT_BID = "com.brave.Browser.app.agimnkijcaahngcdmfeangaknmldooml"
_YT_PID = 22977
_YT_WID = f"{_YT_BID}:{_YT_PID}:0"
_DISP = DisplayGeometry(0, 0, 1470, 956, menu_bar_height=33, dock_bottom=72)
_BG_AUTH = AuthorizationContext(mode="background", dry_run=False, permissions=frozenset({"accessibility"}))


class _DynamicFullScreenAX:
    kAXValueCGPointType = "point"
    kAXValueCGSizeType = "size"

    def __init__(self, win: dict, *, fs_sequence: list[tuple[int, object]] | None = None):
        self._win = win
        self._fs_seq = list(fs_sequence) if fs_sequence is not None else None
        self.set_calls: list[tuple[str, object]] = []
        self.fs_reads = 0

    def AXUIElementCreateApplication(self, pid: int):
        return {"__pid__": pid}

    def AXUIElementCopyAttributeValue(self, elem, attr, _unused):
        if "__pid__" in elem and attr == "AXWindows":
            return 0, [self._win]
        if attr == "AXFullScreen":
            self.fs_reads += 1
            if self._fs_seq:
                return self._fs_seq.pop(0) if len(self._fs_seq) > 1 else self._fs_seq[0]
        if attr in elem:
            val = elem[attr]
            if isinstance(val, tuple) and len(val) == 2 and isinstance(val[0], int) and val[0] < 0:
                return val
            return 0, val
        return -25212, None

    def AXUIElementIsAttributeSettable(self, elem, attr, _unused):
        return 0, elem.get(f"settable_{attr}", True)

    def AXValueGetValue(self, val, val_type, _unused):
        return True, SimpleNamespace(**val)

    def AXValueCreate(self, val_type, pair):
        return {"x": pair[0], "y": pair[1]} if val_type == "point" else {"width": pair[0], "height": pair[1]}

    def AXUIElementSetAttributeValue(self, elem, attr, val):
        self.set_calls.append((attr, val))
        if attr == "AXMinimized":
            elem["AXMinimized"] = bool(val)
            if val:
                elem["AXMain"] = False
                elem["AXFocused"] = False
        elif attr == "AXPosition":
            elem["AXPosition"] = val
        return 0


def _yt_win(*, fullscreen: object = True, present: bool = True, movable: bool = False, minimized: bool = False):
    d: dict[str, object] = {
        "AXTitle": "",
        "AXRole": "AXWindow",
        "AXSubrole": "AXStandardWindow",
        "AXPosition": {"x": 0, "y": 71},
        "AXSize": {"width": 1470, "height": 885},
        "AXMain": True,
        "AXFocused": True,
        "AXMinimized": minimized,
        "settable_AXPosition": movable,
        "settable_AXSize": True,
    }
    if present:
        d["AXFullScreen"] = fullscreen
    return d


def _yt_app():
    return AppIdentity(_YT_BID, "YouTube", pid=_YT_PID, running=True, activation_policy="regular")


def _gate():
    return LiveInteractionGate(
        enabled=True,
        allowed_bundle_ids=frozenset({_YT_BID}),
        allowed_window_ids=frozenset({_YT_WID}),
        allowed_operations=frozenset({"window.minimize", "window.restore"}),
    )


def test_fullscreen_minimize_and_move_refused_before_write_and_token_preserved():
    async def go():
        app = _yt_app()
        ax = _DynamicFullScreenAX(_yt_win(fullscreen=True, movable=False))
        backend = NativeMacWindowAXBackend(
            enabled=True, allow_mutations=True, ax=ax, trusted_fn=lambda: True, running_apps_fn=lambda: [app]
        )
        gate = _gate()
        tok, _ = gate.issue_token(bundle_id=_YT_BID, window_id=_YT_WID, pid=_YT_PID, operation="window.minimize")
        assert tok is not None

        # 1. Discovery captures tri-state fullscreen=True
        discovered = await backend.get_window(_YT_WID)
        assert discovered is not None and discovered.fullscreen is True
        assert discovered.to_dict()["fullscreen"] is True

        # 2. Full-screen minimize refused BEFORE AXMinimized write AND token is NOT consumed!
        res = await backend.execute_supervised_minimize(
            _YT_WID, live_gate=gate, token_id=tok.token_id, expected_bundle_id=_YT_BID, expected_pid=_YT_PID
        )
        assert res["ok"] is False
        assert res["status"] == "refused"
        assert res["error_code"] == "window_is_fullscreen"
        assert res["window_id"] == _YT_WID and res["bundle_id"] == _YT_BID and res["pid"] == _YT_PID
        assert ax.set_calls == []
        assert gate.active_token_count() == 1  # token preserved!

        # 3. Full-screen move refused BEFORE AXPosition write
        with pytest.raises(AXOperationError) as ei:
            await backend.move(_YT_WID, 100, 100)
        assert ei.value.error_code == "window_is_fullscreen"
        assert ax.set_calls == []

        # 4. Planner & ToolRegistry refuse full-screen minimize and move cleanly
        reg = build_m2_registry(window_backend=backend)
        r_min = await reg.dispatch(ActionRequest("window.minimize", {"window_id": _YT_WID}, auth=_BG_AUTH))
        assert r_min.status == "refused" and r_min.error.code == "window_is_fullscreen"
        assert "full-screen" in format_action_feedback(r_min)

        r_mov = await reg.dispatch(
            ActionRequest("window.move", {"window_id": _YT_WID, "x": 10, "y": 40}, auth=_BG_AUTH)
        )
        assert r_mov.status == "refused" and r_mov.error.code == "window_is_fullscreen"
        assert ax.set_calls == []

        mock_wb = MockWindowAXBackend([discovered])
        p_min = await build_window_action_plan(
            "minimize", WindowTarget(window_id=_YT_WID, app=AppTarget(bundle_id=_YT_BID)), window_backend=mock_wb
        )
        assert p_min.stage == "blocked" and p_min.error_code == "window_is_fullscreen"
        assert p_min.fullscreen_state == "fullscreen"
        gp = plan_window_geometry(discovered, "move_left", display=_DISP)
        assert not gp.ok and gp.error_code == "window_is_fullscreen"

    asyncio.run(go())


def test_windowed_minimize_and_move_work_and_unavailable_fails_closed():
    async def go():
        app = _yt_app()

        # Windowed (AXFullScreen == False) preserves normal minimize & move behavior
        ax_win = _DynamicFullScreenAX(_yt_win(fullscreen=False, movable=True))
        b_win = NativeMacWindowAXBackend(
            enabled=True, allow_mutations=True, ax=ax_win, trusted_fn=lambda: True, running_apps_fn=lambda: [app]
        )
        gate = _gate()
        tok, _ = gate.issue_token(bundle_id=_YT_BID, window_id=_YT_WID, pid=_YT_PID, operation="window.minimize")
        assert tok is not None
        r_ok = await b_win.execute_supervised_minimize(
            _YT_WID, live_gate=gate, token_id=tok.token_id, expected_bundle_id=_YT_BID, expected_pid=_YT_PID
        )
        assert r_ok["status"] == "succeeded" and r_ok["verified"] is True
        assert gate.active_token_count() == 0

        moved = await b_win.move(_YT_WID, 50, 80)
        assert (moved.x, moved.y) == (50, 80) and moved.fullscreen is False

        # Restore remains allowed and unchanged (separate token required!)
        tok_r, _ = gate.issue_token(bundle_id=_YT_BID, window_id=_YT_WID, pid=_YT_PID, operation="window.restore")
        assert tok_r is not None
        r_rest = await b_win.execute_supervised_restore(
            _YT_WID, live_gate=gate, token_id=tok_r.token_id, expected_bundle_id=_YT_BID, expected_pid=_YT_PID
        )
        assert r_rest["status"] == "succeeded" and r_rest["verified"] is True

        # Unavailable AXFullScreen (missing -> -25212, and non-bool value) -> fullscreen=None, conservative refusal!
        for bad_ax in (
            _DynamicFullScreenAX(_yt_win(present=False, movable=True)),
            _DynamicFullScreenAX(_yt_win(fullscreen="true", movable=True)),
        ):
            b_un = NativeMacWindowAXBackend(
                enabled=True, allow_mutations=True, ax=bad_ax, trusted_fn=lambda: True, running_apps_fn=lambda: [app]
            )
            w_un = await b_un.get_window(_YT_WID)
            assert w_un is not None and w_un.fullscreen is None
            tok_u, _ = gate.issue_token(bundle_id=_YT_BID, window_id=_YT_WID, pid=_YT_PID, operation="window.minimize")
            assert tok_u is not None
            r_un = await b_un.execute_supervised_minimize(
                _YT_WID, live_gate=gate, token_id=tok_u.token_id, expected_bundle_id=_YT_BID, expected_pid=_YT_PID
            )
            assert r_un["status"] == "refused" and r_un["error_code"] == "fullscreen_state_unavailable"
            assert bad_ax.set_calls == []
            assert gate.active_token_count() == 1  # token preserved!
            gate.revoke_all()

            with pytest.raises(AXOperationError) as ei:
                await b_un.move(_YT_WID, 10, 40)
            assert ei.value.error_code == "fullscreen_state_unavailable"
            assert bad_ax.set_calls == []

        # LiveInteractionGate itself refuses minimize when fullscreen is True or None
        w_fs = WindowInfo(
            _YT_WID,
            _YT_BID,
            "YouTube",
            "",
            0,
            71,
            1470,
            885,
            pid=_YT_PID,
            surface_category="standard_window",
            fullscreen=True,
        )
        w_none = WindowInfo(
            _YT_WID,
            _YT_BID,
            "YouTube",
            "",
            0,
            71,
            1470,
            885,
            pid=_YT_PID,
            surface_category="standard_window",
            fullscreen=None,
        )
        assert gate.validate_target_surface(w_fs, operation="window.minimize") == (False, "window_is_fullscreen")
        assert gate.validate_target_surface(w_none, operation="window.minimize") == (
            False,
            "fullscreen_state_unavailable",
        )
        assert gate.validate_target_surface(w_fs, operation="window.restore") == (True, "ok")

        # Action plan exposes fullscreen_state="unknown" when unavailable (never coerces to "windowed")
        p_unk = await build_window_action_plan(
            "move",
            WindowTarget(window_id=_YT_WID, app=AppTarget(bundle_id=_YT_BID)),
            window_backend=MockWindowAXBackend([w_none]),
            geometry_op="center",
            geometry_provider=StaticDisplayGeometryProvider(_DISP),
        )
        assert p_unk.fullscreen_state == "unknown"

    asyncio.run(go())


def test_fullscreen_state_change_after_discovery_and_identity_guards():
    async def go():
        app = _yt_app()
        # First AXFullScreen read (discovery/get_window) returns False; second read (immediately before write) returns True!
        ax = _DynamicFullScreenAX(_yt_win(fullscreen=False, movable=True), fs_sequence=[(0, False), (0, True)])
        backend = NativeMacWindowAXBackend(
            enabled=True, allow_mutations=True, ax=ax, trusted_fn=lambda: True, running_apps_fn=lambda: [app]
        )
        gate = _gate()
        tok, _ = gate.issue_token(bundle_id=_YT_BID, window_id=_YT_WID, pid=_YT_PID, operation="window.minimize")
        assert tok is not None

        res = await backend.execute_supervised_minimize(
            _YT_WID, live_gate=gate, token_id=tok.token_id, expected_bundle_id=_YT_BID, expected_pid=_YT_PID
        )
        assert res["status"] == "refused" and res["error_code"] == "window_is_fullscreen"
        assert ax.fs_reads == 2 and ax.set_calls == []
        assert gate.active_token_count() == 1  # token preserved!

        # PID mismatch & bundle_id mismatch still refused without consuming token
        r_pid = await backend.execute_supervised_minimize(
            _YT_WID, live_gate=gate, token_id=tok.token_id, expected_bundle_id=_YT_BID, expected_pid=99999
        )
        assert r_pid["error_code"] == "stale_process_id" and gate.active_token_count() == 1

        r_bid = await backend.execute_supervised_minimize(
            _YT_WID, live_gate=gate, token_id=tok.token_id, expected_bundle_id="com.other.App", expected_pid=_YT_PID
        )
        assert r_bid["error_code"] == "stale_target" and gate.active_token_count() == 1

        # Cancellation still stops execution cleanly
        ctok = CancellationToken()
        ctok.cancel("stop")
        r_can = await backend.execute_supervised_minimize(
            _YT_WID, live_gate=gate, token_id=tok.token_id, cancellation_token=ctok
        )
        assert r_can["status"] == "cancelled" and gate.active_token_count() == 1

        # Format feedback for unavailable full-screen state
        reg = build_m2_registry(window_backend=MockWindowAXBackend())
        from freefall.automation import ActionError, ActionResult

        msg = format_action_feedback(
            ActionResult(
                "r",
                "window.minimize",
                None,
                "refused",
                error=ActionError("fullscreen_state_unavailable", "unavailable", "execution"),
            )
        )
        assert "full-screen" in msg and reg.get("window.minimize") is not None

    asyncio.run(go())
