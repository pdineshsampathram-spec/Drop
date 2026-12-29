"""Comprehensive offline tests for DROP M2.8.

Covers:
- `NativeMacDisplayGeometryProvider` + `NSScreen.visibleFrame` + AppKit-to-AX conversion
- Multi-display ambiguity & zero double-subtraction of menu bar / Dock
- `NativeMacWindowAXBackend` `minimize`/`restore` + `allow_mutations=False` default + exact AX error codes
- `LiveInteractionGate` single-use tokens, separate minimize/restore approvals, replay/expiry/cancel/mismatch
- PlannerBridge hard dry-run lock + zero native calls in offline Session tests
"""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from freefall.automation import (
    ActionRequest,
    AppTarget,
    AuthorizationContext,
    CancellationToken,
    LiveInteractionGate,
    NativeMacDisplayGeometryProvider,
    WindowTarget,
    appkit_rect_to_ax,
    build_window_action_plan,
    plan_window_geometry,
)
from freefall.automation.bridge import PlannerBridge
from freefall.automation.tools import (
    AppIdentity,
    MockWindowAXBackend,
    WindowInfo,
    build_m2_registry,
)
from freefall.automation.tools.native_macos import (
    AXOperationError,
    BackendDisabledError,
    NativeMacWindowAXBackend,
    build_m25_registry,
)
from freefall.config import Config
from freefall.server.session import Session
from freefall.tasks import TaskStore


class _FakeNSScreen:
    def __init__(self, frame, visible, *, scale=2.0, screen_id=1):
        self._frame = frame
        self._visible = visible
        self._scale = scale
        self._screen_id = screen_id

    @staticmethod
    def _nsrect(r):
        x, y, w, h = r
        return SimpleNamespace(origin=SimpleNamespace(x=x, y=y), size=SimpleNamespace(width=w, height=h))

    def frame(self):
        return self._nsrect(self._frame)

    def visibleFrame(self):
        return self._nsrect(self._visible)

    def backingScaleFactor(self):
        return self._scale

    def deviceDescription(self):
        return {"NSScreenNumber": self._screen_id}


class _FakeAX:
    kAXValueCGPointType = "point"
    kAXValueCGSizeType = "size"

    def __init__(
        self,
        win_elem: dict,
        *,
        set_err: int = 0,
        settable_res=(0, True),
        action_err: int = 0,
        apply_minimize: bool = True,
        mutate_pid_after_read: bool = False,
        set_raises: Exception | None = None,
    ):
        self._win = win_elem
        self._set_err = set_err
        self._settable_res = settable_res
        self._action_err = action_err
        self._apply_minimize = apply_minimize
        self._mutate_pid = mutate_pid_after_read
        self._set_raises = set_raises
        self.set_calls: list[tuple[str, object]] = []
        self.action_calls: list[str] = []

    def AXUIElementCreateApplication(self, pid: int):
        return {"__pid__": pid}

    def AXUIElementCopyAttributeValue(self, elem, attr, _unused):
        if "__pid__" in elem and attr == "AXWindows":
            return 0, [self._win]
        if attr in elem:
            return 0, elem[attr]
        return -25212, None

    def AXUIElementIsAttributeSettable(self, elem, attr, _unused):
        return self._settable_res

    def AXValueGetValue(self, val, val_type, _unused):
        return True, SimpleNamespace(**val)

    def AXValueCreate(self, val_type, pair):
        return {"x": pair[0], "y": pair[1]} if val_type == "point" else {"width": pair[0], "height": pair[1]}

    def AXUIElementSetAttributeValue(self, elem, attr, val):
        self.set_calls.append((attr, val))
        if self._set_raises is not None:
            raise self._set_raises
        if self._set_err != 0:
            return self._set_err
        if attr == "AXMinimized":
            if self._apply_minimize:
                elem["AXMinimized"] = bool(val)
                if val:
                    elem["AXMain"] = False
                    elem["AXFocused"] = False
        else:
            elem[attr] = val
        return 0

    def AXUIElementPerformAction(self, elem, action):
        self.action_calls.append(action)
        return self._action_err


def _std_win(title="Notes", *, x=100, y=100, w=800, h=600, minimized=False, focused=True):
    return {
        "AXTitle": title,
        "AXRole": "AXWindow",
        "AXSubrole": "AXStandardWindow",
        "AXPosition": {"x": x, "y": y},
        "AXSize": {"width": w, "height": h},
        "AXMain": focused,
        "AXFocused": focused,
        "AXMinimized": minimized,
        "AXFullScreen": False,
    }


def _test_app(bid="com.apple.TextEdit", name="TextEdit", pid=700):
    return AppIdentity(bid, name, pid=pid, running=True, activation_policy="regular")


# ============================================================ 1. Native Display Geometry


def test_nsscreen_visible_frame_conversion_and_multi_display_ambiguity():
    # Disabled by default -> returns empty/None without importing AppKit
    disabled = NativeMacDisplayGeometryProvider()
    assert disabled.enabled is False
    assert disabled.list_displays() == ()
    assert disabled.get_primary_display() is None

    # AppKit -> AX coordinate conversion (primary height = 956)
    # Primary visibleFrame: origin (0, 60), size (1470, 863) -> menu bar 33pt top, Dock 60pt bottom.
    assert appkit_rect_to_ax((0, 0, 1470, 956), primary_display_height=956) == (0, 0, 1470, 956)
    assert appkit_rect_to_ax((0, 60, 1470, 863), primary_display_height=956) == (0, 33, 1470, 863)
    # Secondary monitor directly to the right, top-aligned (1920x1080 -> AppKit y = 956 - 1080 = -124)
    assert appkit_rect_to_ax((1470, -124, 1920, 1080), primary_display_height=956) == (1470, 0, 1920, 1080)
    # Secondary monitor directly above primary (AppKit y = 956)
    assert appkit_rect_to_ax((0, 956, 1920, 1080), primary_display_height=956) == (0, -1080, 1920, 1080)
    # Invalid conversion inputs rejected
    assert appkit_rect_to_ax((0, 0, -10, 500), primary_display_height=956) is None
    assert appkit_rect_to_ax((0, 0, math.nan, 500), primary_display_height=956) is None
    assert appkit_rect_to_ax((0, 0, 100, 100), primary_display_height=0) is None

    primary = _FakeNSScreen((0, 0, 1470, 956), (0, 60, 1470, 863), scale=2.0, screen_id=1)
    secondary = _FakeNSScreen((1470, -124, 1920, 1080), (1470, -124, 1920, 1055), scale=1.0, screen_id=2)
    prov = NativeMacDisplayGeometryProvider(enabled=True, screens_fn=lambda: [primary, secondary])

    displays = prov.list_displays()
    assert len(displays) == 2
    p_info, s_info = displays
    assert p_info.is_primary is True and p_info.display_id == "1" and p_info.backing_scale_factor == 2.0
    assert p_info.ax_visible_frame == (0, 33, 1470, 863)
    assert p_info.menu_bar_height == 33 and p_info.dock_bottom == 60
    assert s_info.is_primary is False and s_info.display_id == "2" and s_info.ax_frame == (1470, 0, 1920, 1080)
    assert s_info.to_dict()["ax_visible_frame"] == [1470, 25, 1920, 1055]

    # No double subtraction of menu bar / Dock when feeding `plan_window_geometry`!
    dg = prov.get_primary_display()
    assert dg is not None and dg.usable_rect() == (0, 33, 1470, 863)
    w_primary = WindowInfo(
        "w1",
        "com.apple.TextEdit",
        "TextEdit",
        "Doc",
        100,
        100,
        800,
        600,
        pid=700,
        ax_role="AXWindow",
        ax_subrole="AXStandardWindow",
        surface_category="standard_window",
        fullscreen=False,
    )
    mx = plan_window_geometry(w_primary, "maximize", display=dg)
    assert mx.ok and mx.target_rect == {"x": 0, "y": 33, "width": 1470, "height": 863}

    # Window on secondary display resolves cleanly; straddling window flags ambiguous_display!
    w_sec = WindowInfo("w2", "com.apple.TextEdit", "TextEdit", "Sec", 1600, 100, 800, 600, pid=700)
    g_sec, err_sec = prov.resolve_display_for_window(w_sec)
    assert g_sec is not None and err_sec == "" and g_sec.usable_rect() == (1470, 25, 1920, 1055)

    w_straddle = WindowInfo("w3", "com.apple.TextEdit", "TextEdit", "Both", 1200, 100, 600, 500, pid=700)
    g_amb, err_amb = prov.resolve_display_for_window(w_straddle)
    assert g_amb is None and err_amb == "ambiguous_display"

    # build_window_action_plan surfaces multi-display ambiguity as clarification_required
    async def check_plan():
        mock_wb = MockWindowAXBackend([w_straddle])
        plan = await build_window_action_plan(
            "move",
            WindowTarget(window_id="w3", app=AppTarget(bundle_id="com.apple.TextEdit")),
            window_backend=mock_wb,
            geometry_op="move_left",
            geometry_provider=prov,
        )
        assert plan.stage == "clarification_required" and plan.error_code == "ambiguous_display"

    asyncio.run(check_plan())

    # Reject missing primary `(0,0)` screen, visibleFrame outside frame, bad scale, raising provider
    bad_vis = _FakeNSScreen((0, 0, 1470, 956), (0, -20, 1500, 956))
    assert NativeMacDisplayGeometryProvider(enabled=True, screens_fn=lambda: [secondary]).list_displays() == ()
    assert NativeMacDisplayGeometryProvider(enabled=True, screens_fn=lambda: [bad_vis]).list_displays() == ()
    assert (
        NativeMacDisplayGeometryProvider(
            enabled=True, screens_fn=lambda: [_FakeNSScreen((0, 0, 100, 100), (0, 0, 100, 100), scale=0)]
        ).list_displays()
        == ()
    )
    assert (
        NativeMacDisplayGeometryProvider(
            enabled=True, screens_fn=lambda: (_ for _ in ()).throw(RuntimeError("boom"))
        ).list_displays()
        == ()
    )


# ============================================================ 2. Restricted Live Authorization Gate


def test_live_interaction_gate_single_use_expiry_mismatch_and_disallowed_targets():
    now = [1000.0]
    gate = LiveInteractionGate()  # Default: strictly disabled + empty allowlists!
    assert gate.enabled is False
    assert gate.allowed_bundle_ids == frozenset()
    assert gate.allowed_operations == frozenset()
    assert gate.active_token_count() == 0

    tok_off, r_off = gate.issue_token(
        bundle_id="com.apple.TextEdit", window_id="com.apple.TextEdit:700:0", pid=700, operation="window.minimize"
    )
    assert tok_off is None and r_off == "live_gate_disabled"

    win = WindowInfo(
        "com.apple.TextEdit:700:0",
        "com.apple.TextEdit",
        "TextEdit",
        "Untitled",
        0,
        33,
        600,
        400,
        pid=700,
        ax_role="AXWindow",
        ax_subrole="AXStandardWindow",
        surface_category="standard_window",
        fullscreen=False,
    )
    active_gate = LiveInteractionGate(
        enabled=True,
        allowed_bundle_ids=frozenset({"com.apple.TextEdit", "ai.freefall.app"}),
        allowed_window_ids=frozenset({"com.apple.TextEdit:700:0", "com.apple.TextEdit:700:1"}),
        allowed_operations=frozenset({"window.minimize", "window.restore", "shell.exec"}),  # shell.exec stripped!
        clock=lambda: now[0],
    )
    assert active_gate.allowed_operations == frozenset({"window.minimize", "window.restore"})

    # Disallowed DROP overlay, MenuBarAgent, desktop, menu, unknown, unavailable
    assert (
        active_gate.issue_token(bundle_id="ai.freefall.app", window_id="x", pid=1, operation="window.minimize")[1]
        == "disallowed_bundle_id"
    )
    assert (
        active_gate.issue_token(
            bundle_id="com.apple.TextEdit", window_id="com.apple.TextEdit:700:0", pid=700, operation="window.move"
        )[1]
        == "operation_not_permitted"
    )
    overlay = WindowInfo(
        "ai.freefall.app:200:0",
        "ai.freefall.app",
        "Freefall",
        "",
        0,
        0,
        1470,
        956,
        pid=200,
        surface_category="helper_system",
        surface_subtype="companion_overlay",
    )
    menu = WindowInfo(
        "com.apple.MenuBarAgent:1:0",
        "com.apple.MenuBarAgent",
        "MenuBarAgent",
        "",
        0,
        0,
        1470,
        33,
        pid=1,
        surface_category="menu",
    )
    amb_unk = WindowInfo(
        "com.apple.TextEdit:700:0",
        "com.apple.TextEdit",
        "TextEdit",
        "",
        0,
        0,
        500,
        400,
        pid=700,
        surface_category="unknown",
        classification_ambiguous=True,
    )
    assert active_gate.validate_target_surface(overlay)[0] is False
    assert active_gate.validate_target_surface(menu)[0] is False
    assert active_gate.validate_target_surface(amb_unk)[0] is False

    # Issue single-use token for minimize ONLY
    tok, status = active_gate.issue_token(
        bundle_id="com.apple.TextEdit",
        window_id="com.apple.TextEdit:700:0",
        pid=700,
        operation="window.minimize",
        ttl_s=30.0,
    )
    assert tok is not None and status == "issued" and active_gate.active_token_count() == 1

    # Wrong operation (restore cannot reuse minimize token!), wrong window, wrong PID, wrong bundle
    assert active_gate.consume_and_authorize(token_id=tok.token_id, window=win, operation="window.restore") == (
        False,
        "token_operation_mismatch",
    )
    wrong_win = WindowInfo(
        "com.apple.TextEdit:700:1",
        "com.apple.TextEdit",
        "TextEdit",
        "Other",
        0,
        0,
        500,
        400,
        pid=700,
        surface_category="standard_window",
        fullscreen=False,
    )
    assert active_gate.consume_and_authorize(token_id=tok.token_id, window=wrong_win, operation="window.minimize") == (
        False,
        "token_window_mismatch",
    )
    wrong_pid = WindowInfo(
        "com.apple.TextEdit:700:0",
        "com.apple.TextEdit",
        "TextEdit",
        "Untitled",
        0,
        0,
        500,
        400,
        pid=999,
        surface_category="standard_window",
        fullscreen=False,
    )
    assert active_gate.consume_and_authorize(token_id=tok.token_id, window=wrong_pid, operation="window.minimize") == (
        False,
        "token_pid_mismatch",
    )

    # Cancellation token blocks execution without consuming
    ctok = CancellationToken()
    ctok.cancel("user_stop")
    assert active_gate.consume_and_authorize(
        token_id=tok.token_id, window=win, operation="window.minimize", cancellation_token=ctok
    ) == (False, "cancelled")

    # Valid consume succeeds ONCE, replay is blocked!
    assert active_gate.consume_and_authorize(token_id=tok.token_id, window=win, operation="window.minimize") == (
        True,
        "authorized",
    )
    assert active_gate.consume_and_authorize(token_id=tok.token_id, window=win, operation="window.minimize") == (
        False,
        "token_already_consumed",
    )

    # Expiry & revocation
    tok2, _ = active_gate.issue_token(
        bundle_id="com.apple.TextEdit",
        window_id="com.apple.TextEdit:700:0",
        pid=700,
        operation="window.restore",
        ttl_s=10.0,
    )
    assert tok2 is not None
    now[0] = 1011.0
    assert active_gate.consume_and_authorize(token_id=tok2.token_id, window=win, operation="window.restore") == (
        False,
        "token_expired",
    )

    tok3, _ = active_gate.issue_token(
        bundle_id="com.apple.TextEdit",
        window_id="com.apple.TextEdit:700:0",
        pid=700,
        operation="window.restore",
        ttl_s=30.0,
    )
    assert tok3 is not None and active_gate.revoke(tok3.token_id) is True
    assert active_gate.consume_and_authorize(token_id=tok3.token_id, window=win, operation="window.restore") == (
        False,
        "token_revoked",
    )
    assert active_gate.revoke_all() == 1  # cancels remaining unconsumed expired tok2
    assert active_gate.revoke_all() == 0


# ============================================================ 3. Native AX Minimize/Restore & Error Codes


def test_native_ax_minimize_restore_error_codes_and_mutations_disabled_by_default():
    async def go():
        app = _test_app()
        w = _std_win()
        ax = _FakeAX(w)

        # Even when enabled=True for read-only discovery, mutations stay DISABLED by default!
        ro_backend = NativeMacWindowAXBackend(
            enabled=True, ax=ax, trusted_fn=lambda: True, running_apps_fn=lambda: [app]
        )
        assert ro_backend.allow_mutations is False
        with pytest.raises(BackendDisabledError):
            await ro_backend.minimize("com.apple.TextEdit:700:0")
        assert ax.set_calls == []

        # Supervised minimize + separate restore approval with full postcondition verification
        gate = LiveInteractionGate(
            enabled=True,
            allowed_bundle_ids=frozenset({"com.apple.TextEdit"}),
            allowed_window_ids=frozenset({"com.apple.TextEdit:700:0"}),
            allowed_operations=frozenset({"window.minimize", "window.restore"}),
        )
        mut = NativeMacWindowAXBackend(
            enabled=True, allow_mutations=True, ax=ax, trusted_fn=lambda: True, running_apps_fn=lambda: [app]
        )
        tok_min, _ = gate.issue_token(
            bundle_id="com.apple.TextEdit", window_id="com.apple.TextEdit:700:0", pid=700, operation="window.minimize"
        )
        assert tok_min is not None
        r_min = await mut.execute_supervised_minimize(
            "com.apple.TextEdit:700:0",
            live_gate=gate,
            token_id=tok_min.token_id,
            expected_bundle_id="com.apple.TextEdit",
            expected_pid=700,
        )
        assert r_min["status"] == "succeeded" and r_min["verified"] is True and r_min["window"]["minimized"] is True

        # Replay of minimize token refused!
        r_replay = await mut.execute_supervised_minimize(
            "com.apple.TextEdit:700:0", live_gate=gate, token_id=tok_min.token_id
        )
        assert r_replay["status"] == "refused" and r_replay["error_code"] == "token_already_consumed"

        # Separate restore approval required and verified
        tok_res, _ = gate.issue_token(
            bundle_id="com.apple.TextEdit", window_id="com.apple.TextEdit:700:0", pid=700, operation="window.restore"
        )
        assert tok_res is not None
        r_res = await mut.execute_supervised_restore(
            "com.apple.TextEdit:700:0",
            live_gate=gate,
            token_id=tok_res.token_id,
            expected_bundle_id="com.apple.TextEdit",
            expected_pid=700,
        )
        assert r_res["status"] == "succeeded" and r_res["verified"] is True and r_res["window"]["minimized"] is False

        # Exact AX error codes preserved (-25211, -25204, -25202, -25205, -25212) + failed verification
        for err_code, exp_name in (
            (-25211, "kAXErrorAPIDisabled"),
            (-25204, "kAXErrorCannotComplete"),
            (-25202, "kAXErrorInvalidUIElement"),
            (-25205, "kAXErrorAttributeUnsupported"),
            (-25212, "kAXErrorNoValue"),
        ):
            ax_e = _FakeAX(_std_win(), set_err=err_code)
            b_e = NativeMacWindowAXBackend(
                enabled=True, allow_mutations=True, ax=ax_e, trusted_fn=lambda: True, running_apps_fn=lambda: [app]
            )
            tok_e, _ = gate.issue_token(
                bundle_id="com.apple.TextEdit",
                window_id="com.apple.TextEdit:700:0",
                pid=700,
                operation="window.minimize",
            )
            assert tok_e is not None
            re_out = await b_e.execute_supervised_minimize(
                "com.apple.TextEdit:700:0", live_gate=gate, token_id=tok_e.token_id
            )
            assert re_out["ok"] is False and re_out["ax_error_code"] == err_code and re_out["error_name"] == exp_name

        # Non-settable AXMinimized refused before mutation
        ax_ns = _FakeAX(_std_win(), settable_res=(0, False))
        b_ns = NativeMacWindowAXBackend(
            enabled=True, allow_mutations=True, ax=ax_ns, trusted_fn=lambda: True, running_apps_fn=lambda: [app]
        )
        with pytest.raises(AXOperationError) as ei:
            await b_ns.minimize("com.apple.TextEdit:700:0")
        assert ei.value.error_code == "ax_attribute_not_settable" and ax_ns.set_calls == []

        # Verification failure when AXSetAttributeValue returns 0 but window state stays un-minimized
        ax_nv = _FakeAX(_std_win(), apply_minimize=False)
        b_nv = NativeMacWindowAXBackend(
            enabled=True, allow_mutations=True, ax=ax_nv, trusted_fn=lambda: True, running_apps_fn=lambda: [app]
        )
        tok_nv, _ = gate.issue_token(
            bundle_id="com.apple.TextEdit", window_id="com.apple.TextEdit:700:0", pid=700, operation="window.minimize"
        )
        assert tok_nv is not None
        r_nv = await b_nv.execute_supervised_minimize(
            "com.apple.TextEdit:700:0", live_gate=gate, token_id=tok_nv.token_id
        )
        assert r_nv["status"] == "verification_failed" and r_nv["verified"] is False

        # Missing Accessibility permission -> kAXErrorAPIDisabled (-25211)
        b_untr = NativeMacWindowAXBackend(
            enabled=True, allow_mutations=True, ax=ax, trusted_fn=lambda: False, running_apps_fn=lambda: [app]
        )
        with pytest.raises(AXOperationError) as ei2:
            await b_untr.minimize("com.apple.TextEdit:700:0")
        assert ei2.value.ax_error_code == -25211

        # Exact AX error flows through ToolRegistry when wired via windows.py
        reg_err = build_m2_registry(
            window_backend=NativeMacWindowAXBackend(
                enabled=True,
                allow_mutations=True,
                ax=_FakeAX(_std_win(), set_err=-25204),
                trusted_fn=lambda: True,
                running_apps_fn=lambda: [app],
            )
        )
        r_reg = await reg_err.dispatch(
            ActionRequest(
                "window.minimize",
                {"window_id": "com.apple.TextEdit:700:0"},
                auth=AuthorizationContext(mode="background", dry_run=False, permissions=frozenset({"accessibility"})),
            )
        )
        assert r_reg.status == "not_available" and r_reg.output["ax_error_code"] == -25204

        # Cancellation before execution
        ctok = CancellationToken()
        ctok.cancel("stop")
        r_can = await mut.execute_supervised_minimize(
            "com.apple.TextEdit:700:0", live_gate=gate, token_id="unused", cancellation_token=ctok
        )
        assert r_can["status"] == "cancelled" and r_can["error_code"] == "cancelled"

        # Hard dry-run lock in Session & PlannerBridge never calls native handlers
        assert build_m25_registry().get("window.minimize") is not None

    asyncio.run(go())


def test_session_dry_run_lock_never_invokes_native_handlers(tmp_path: Path):
    async def go():
        cfg = Config(
            provider="fake:ok",
            decider="local",
            data_dir=str(tmp_path),
            intent_router_ai=False,
            persist_transcripts=False,
            automation_dry_run_bridge=True,
        )
        s = Session(
            cfg,
            ws=SimpleNamespace(send=lambda *_a, **_k: asyncio.sleep(0)),
            task_store=TaskStore(tmp_path / "t.sqlite"),
        )
        # Attach mock window backend + native-disabled lock check
        wb = MockWindowAXBackend(
            [
                WindowInfo(
                    "com.apple.TextEdit:700:0",
                    "com.apple.TextEdit",
                    "TextEdit",
                    "Draft",
                    100,
                    100,
                    700,
                    500,
                    pid=700,
                    ax_role="AXWindow",
                    ax_subrole="AXStandardWindow",
                    surface_category="standard_window",
                )
            ]
        )
        s.enable_automation_preview(window_backend=wb)
        _, ctx = s._ensure_automation_bridge()
        ctx.record_window_ref("com.apple.TextEdit:700:0", bundle_id="com.apple.TextEdit", app_name="TextEdit")
        with patch.object(NativeMacWindowAXBackend, "minimize", side_effect=AssertionError("native called!")):
            try:
                res = await s.handle_turn("Minimize this window.")
                assert res["automation_preview"]["results"][0]["status"] == "dry_run_preview"
                assert wb.calls == []
                # Drive mode cannot bypass PlannerBridge lock
                locked = PlannerBridge(s._automation_registry, allow_mock_execution=False)
                over = await locked.execute_proposal(
                    {"tool_id": "window.minimize", "arguments": {"window_id": "com.apple.TextEdit:700:0"}},
                    auth=AuthorizationContext(
                        mode="drive", dry_run=False, drive_consent=True, permissions=frozenset({"accessibility"})
                    ),
                )
                assert over.status == "dry_run_preview" and wb.calls == []
            finally:
                await s.close()

    asyncio.run(go())
