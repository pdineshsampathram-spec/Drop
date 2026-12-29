"""Comprehensive offline test suite for DROP M2.7.

Covers:
- Semantic targeting & WindowTarget/AppTarget resolution across all states
- Safe DisplayGeometry / GeometryPlan (move_left/right, center, maximize, restore_geometry, resize)
- Structured WindowActionPlan generation + fresh identity/classification validation + tolerance verifier
- EN / TE / Tenglish voice-to-window routing + bounded TTL VoiceContext follow-ups
- Authorization lock (drive/guide/unknown/cancellation/no duplicates) + bridge validation edge cases
- All 9 end-to-end offline Session.handle_turn() flows (zero real OS or native calls)
"""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from unittest.mock import patch

from freefall.automation import (
    AppTarget,
    AuthorizationContext,
    CancellationToken,
    DisplayGeometry,
    StaticDisplayGeometryProvider,
    WindowTarget,
    build_window_action_plan,
    plan_window_geometry,
    resolve_app_and_window_target,
)
from freefall.automation.bridge import PlannerBridge, ProposedAction
from freefall.automation.feedback import format_action_feedback, format_plan_feedback, format_preview_summary
from freefall.automation.tools import (
    AppIdentity,
    MockAppBackend,
    MockFinderBackend,
    MockWindowAXBackend,
    WindowInfo,
    build_m2_registry,
)
from freefall.automation.tools.native_macos import NativeMacWindowAXBackend
from freefall.automation.voice_map import VoiceContext, map_voice_command
from freefall.config import Config
from freefall.server.session import Session
from freefall.tasks import TaskStore

_DISPLAY = DisplayGeometry(x=0, y=0, width=1470, height=956, menu_bar_height=33, dock_bottom=60)
_BG_AUTH = AuthorizationContext(mode="background", dry_run=False, permissions=frozenset({"accessibility"}))


class _FakeWS:
    def __init__(self) -> None:
        self.events: list[dict] = []

    async def send(self, payload: str) -> None:
        self.events.append(json.loads(payload))


def _make_fixtures():
    apps = MockAppBackend(
        [
            AppIdentity(
                "com.google.Chrome", "Google Chrome", pid=101, running=True, active=True, activation_policy="regular"
            ),
            AppIdentity("com.apple.Safari", "Safari", pid=None, running=False, activation_policy="regular"),
            AppIdentity(
                "com.apple.finder", "Finder", pid=102, running=True, protected=True, activation_policy="regular"
            ),
            AppIdentity(
                "ai.freefall.app", "Freefall", pid=200, running=True, protected=True, activation_policy="accessory"
            ),
            AppIdentity("com.apple.MenuBarAgent", "MenuBarAgent", pid=201, running=True, activation_policy="accessory"),
            AppIdentity("com.example.DupA", "Twin", pid=301, running=True, activation_policy="regular"),
            AppIdentity("com.example.DupB", "Twin", pid=302, running=True, activation_policy="regular"),
            AppIdentity("com.example.Empty", "EmptyApp", pid=400, running=True, activation_policy="regular"),
        ]
    )
    windows = MockWindowAXBackend(
        [
            WindowInfo(
                "com.google.Chrome:101:0",
                "com.google.Chrome",
                "Google Chrome",
                "Docs",
                100,
                80,
                1000,
                700,
                pid=101,
                ax_role="AXWindow",
                ax_subrole="AXStandardWindow",
                surface_category="standard_window",
                surface_subtype="standard_window",
                classification_rule="explicit_ax_standard_window",
                focused=True,
                activation_policy="regular",
            ),
            WindowInfo(
                "com.google.Chrome:101:1",
                "com.google.Chrome",
                "Google Chrome",
                "Reference",
                140,
                120,
                900,
                650,
                pid=101,
                ax_role="AXWindow",
                ax_subrole="AXStandardWindow",
                surface_category="standard_window",
                surface_subtype="standard_window",
                classification_rule="explicit_ax_standard_window",
                activation_policy="regular",
            ),
            WindowInfo(
                "com.google.Chrome:101:2",
                "com.google.Chrome",
                "Google Chrome",
                "Open File",
                200,
                150,
                520,
                380,
                pid=101,
                ax_role="AXWindow",
                ax_subrole="AXDialog",
                surface_category="dialog",
                surface_subtype="dialog",
                classification_rule="explicit_ax_dialog",
                activation_policy="regular",
            ),
            WindowInfo(
                "com.apple.finder:102:0",
                "com.apple.finder",
                "Finder",
                "",
                0,
                0,
                1470,
                956,
                pid=102,
                ax_role="AXScrollArea",
                surface_category="desktop_surface",
                surface_subtype="finder_desktop",
                classification_rule="finder_desktop_scroll_area",
                movable=False,
                resizable=False,
                activation_policy="regular",
            ),
            WindowInfo(
                "ai.freefall.app:200:0",
                "ai.freefall.app",
                "Freefall",
                "",
                0,
                0,
                1470,
                956,
                pid=200,
                ax_role="AXWindow",
                ax_subrole="AXSystemDialog",
                surface_category="helper_system",
                surface_subtype="companion_overlay",
                classification_rule="drop_companion_overlay",
                movable=True,
                resizable=False,
                activation_policy="accessory",
            ),
            WindowInfo(
                "com.apple.MenuBarAgent:201:0",
                "com.apple.MenuBarAgent",
                "MenuBarAgent",
                "",
                0,
                0,
                1470,
                33,
                pid=201,
                ax_role="AXWindow",
                ax_subrole="AXDialog",
                surface_category="menu",
                surface_subtype="menubar_surface",
                classification_rule="menubar_agent_system_menu",
                movable=True,
                resizable=False,
                activation_policy="accessory",
            ),
            WindowInfo(
                "com.example.DupA:301:0",
                "com.example.DupA",
                "Twin",
                "Same",
                0,
                0,
                600,
                400,
                pid=301,
                ax_role="AXWindow",
                ax_subrole="AXStandardWindow",
                surface_category="standard_window",
            ),
            WindowInfo(
                "com.example.DupA:301:1",
                "com.example.DupA",
                "Twin",
                "Same",
                40,
                40,
                600,
                400,
                pid=301,
                ax_role="AXWindow",
                ax_subrole="AXStandardWindow",
                surface_category="standard_window",
            ),
            WindowInfo(
                "com.example.Unknown:500:0",
                "com.example.Unknown",
                "UnknownApp",
                "Mystery",
                0,
                0,
                500,
                400,
                pid=500,
                ax_role="AXWindow",
                ax_subrole="",
                surface_category="unknown",
                classification_rule="missing_ax_subrole",
                classification_ambiguous=True,
            ),
            WindowInfo(
                "com.example.Locked:600:0",
                "com.example.Locked",
                "LockedApp",
                "Fixed",
                10,
                50,
                700,
                500,
                pid=600,
                ax_role="AXWindow",
                ax_subrole="AXStandardWindow",
                surface_category="standard_window",
                movable=False,
                resizable=False,
            ),
        ]
    )
    return apps, windows


# ============================================================ 1. Semantic Targeting States


def test_semantic_targeting_all_states_and_surface_safety():
    async def go():
        apps, windows = _make_fixtures()

        # Exact standard window
        r_ok = await resolve_app_and_window_target(
            WindowTarget(app=AppTarget(display_name="Google Chrome"), title="Docs"),
            window_backend=windows,
            app_backend=apps,
        )
        assert r_ok.app_state == "resolved" and r_ok.window.window_id == "com.google.Chrome:101:0"
        assert r_ok.to_dict()["global_window_presence"] == "unknown"

        # App exists, not running
        r_nr = await resolve_app_and_window_target(
            WindowTarget(app=AppTarget(display_name="Safari")), window_backend=windows, app_backend=apps
        )
        assert r_nr.app_state == "not_running" and r_nr.error_code == "app_not_running"

        # Running app with empty AXWindows -> global_window_presence="unknown"
        r_empty = await resolve_app_and_window_target(
            WindowTarget(app=AppTarget(bundle_id="com.example.Empty")), window_backend=windows, app_backend=apps
        )
        assert r_empty.app_state == "no_ax_windows"
        assert r_empty.space_visibility == "ax_exposed_empty"
        assert r_empty.global_window_presence == "unknown"

        # Duplicate app display names -> ambiguous
        r_dup_app = await resolve_app_and_window_target(
            WindowTarget(app=AppTarget(display_name="Twin")), window_backend=windows, app_backend=apps
        )
        assert r_dup_app.app_state == "ambiguous" and r_dup_app.error_code == "ambiguous_application"

        # Duplicate window titles -> ambiguous
        r_dup_win = await resolve_app_and_window_target(
            WindowTarget(app=AppTarget(bundle_id="com.example.DupA"), title="Same"),
            window_backend=windows,
            app_backend=apps,
        )
        assert r_dup_win.app_state == "ambiguous" and r_dup_win.error_code == "ambiguous_window"

        # Stale PID detected cleanly
        r_stale_pid = await resolve_app_and_window_target(
            WindowTarget(window_id="com.google.Chrome:101:0", app=AppTarget(bundle_id="com.google.Chrome", pid=99999)),
            window_backend=windows,
            app_backend=apps,
        )
        assert r_stale_pid.app_state == "stale" and r_stale_pid.error_code == "stale_process_id"

        # Stale window_id detected cleanly
        r_stale_wid = await resolve_app_and_window_target(
            WindowTarget(window_id="com.google.Chrome:101:99", app=AppTarget(bundle_id="com.google.Chrome")),
            window_backend=windows,
            app_backend=apps,
        )
        assert r_stale_wid.app_state == "stale" and r_stale_wid.error_code == "stale_target"

        # DROP companion overlay, MenuBarAgent menu, Finder desktop NOT auto-selected
        for bid in ("ai.freefall.app", "com.apple.MenuBarAgent", "com.apple.finder"):
            res = await resolve_app_and_window_target(
                WindowTarget(app=AppTarget(bundle_id=bid)), window_backend=windows, app_backend=apps
            )
            assert res.error_code == "non_document_surface_excluded"

        # Explicit dialog selection succeeds
        r_dlg = await resolve_app_and_window_target(
            WindowTarget(
                target_kind="dialog",
                app=AppTarget(bundle_id="com.google.Chrome"),
                title="Open File",
                surface_category="dialog",
            ),
            window_backend=windows,
            app_backend=apps,
        )
        assert r_dlg.app_state == "resolved" and r_dlg.window.window_id == "com.google.Chrome:101:2"

        # Unknown ambiguous surface requires explicit evidence
        r_unk = await resolve_app_and_window_target(
            WindowTarget(app=AppTarget(display_name="UnknownApp")), window_backend=windows
        )
        assert r_unk.app_state == "ambiguous" and r_unk.error_code == "unknown_surface_requires_explicit_evidence"

        # Permission unavailable -> inaccessible
        windows.ax_available = False
        r_perm = await resolve_app_and_window_target(
            WindowTarget(app=AppTarget(bundle_id="com.google.Chrome")), window_backend=windows, app_backend=apps
        )
        assert r_perm.app_state == "inaccessible" and r_perm.error_code == "ax_unavailable"

    asyncio.run(go())


# ============================================================ 2. Geometry & Action Planning


def test_geometry_planning_and_window_action_plans():
    async def go():
        apps, windows = _make_fixtures()
        chrome_win = await windows.get_window("com.google.Chrome:101:0")
        locked_win = await windows.get_window("com.example.Locked:600:0")
        assert chrome_win is not None and locked_win is not None

        # Usable rect accounts for menu_bar_height=33 and dock_bottom=60 -> (0, 33, 1470, 863)
        assert _DISPLAY.usable_rect() == (0, 33, 1470, 863)
        left = plan_window_geometry(chrome_win, "move_left", display=_DISPLAY)
        assert left.ok and left.target_rect == {"x": 0, "y": 33, "width": 735, "height": 863}
        assert left.original_rect == {"x": 100, "y": 80, "width": 1000, "height": 700}

        right = plan_window_geometry(chrome_win, "move_right", display=_DISPLAY)
        assert right.ok and right.target_rect == {"x": 735, "y": 33, "width": 735, "height": 863}

        ctr = plan_window_geometry(chrome_win, "center", display=_DISPLAY)
        assert ctr.ok and ctr.target_rect == {"x": 235, "y": 114, "width": 1000, "height": 700}

        mx = plan_window_geometry(chrome_win, "maximize", display=_DISPLAY)
        assert mx.ok and mx.target_rect == {"x": 0, "y": 33, "width": 1470, "height": 863}

        # No-op detection avoids unnecessary movement
        noop = plan_window_geometry(chrome_win, "resize", display=_DISPLAY, explicit_size=(1000, 700))
        assert noop.ok and noop.no_op is True

        # Restore previous geometry
        rst = plan_window_geometry(
            chrome_win, "restore_geometry", previous_rect={"x": 50, "y": 60, "width": 800, "height": 600}
        )
        assert rst.ok and rst.target_rect == {"x": 50, "y": 60, "width": 800, "height": 600}

        # Reject missing display, invalid/negative/NaN/oversized geometry, unmovable/unresizable
        assert plan_window_geometry(chrome_win, "move_left", display=None).error_code == "missing_display_geometry"
        assert (
            plan_window_geometry(chrome_win, "resize", display=_DISPLAY, explicit_size=(-100, 400)).error_code
            == "invalid_geometry"
        )
        assert (
            plan_window_geometry(chrome_win, "resize", display=_DISPLAY, explicit_size=(math.nan, 400)).error_code
            == "invalid_geometry"
        )
        assert (
            plan_window_geometry(chrome_win, "resize", display=_DISPLAY, explicit_size=(5000, 5000)).error_code
            == "invalid_geometry"
        )
        assert plan_window_geometry(locked_win, "move_left", display=_DISPLAY).error_code == "window_not_movable"
        assert (
            plan_window_geometry(locked_win, "resize", display=_DISPLAY, explicit_size=(800, 600)).error_code
            == "window_not_resizable"
        )

        # Structured WindowActionPlan for focus, minimize, restore, move, resize
        prov = StaticDisplayGeometryProvider(_DISPLAY)
        target = WindowTarget(app=AppTarget(bundle_id="com.google.Chrome"), title="Docs")
        for op, kw in (
            ("focus", {}),
            ("minimize", {}),
            ("restore", {}),
            ("move", {"geometry_op": "move_left", "geometry_provider": prov}),
            ("resize", {"geometry_op": "resize", "geometry_provider": prov, "explicit_size": (900, 600)}),
        ):
            plan = await build_window_action_plan(op, target, window_backend=windows, app_backend=apps, **kw)
            assert plan.stage == "proposal" and plan.dry_run is True
            assert plan.safety_tier == "reversible" and "accessibility" in plan.required_permissions
            assert plan.verification_postcondition and "dry-run preview" in format_plan_feedback(plan)
            assert plan.to_dict()["stage"] == "proposal"

        # Missing geometry yields clarification_required plan
        p_nogeom = await build_window_action_plan("move", target, window_backend=windows, geometry_op="move_left")
        assert p_nogeom.stage == "clarification_required" and p_nogeom.error_code == "missing_display_geometry"

    asyncio.run(go())


# ============================================================ 3. Window Tools Validation, Safety & Bridge


def test_window_tools_stale_classification_tolerance_and_bridge_lock():
    async def go():
        apps, windows = _make_fixtures()
        reg = build_m2_registry(app_backend=apps, window_backend=windows, finder_backend=MockFinderBackend())

        # Hard dry-run lock: even drive mode CANNOT override PlannerBridge(allow_mock_execution=False)
        locked = PlannerBridge(reg, allow_mock_execution=False)
        r_lock = await locked.execute_proposal(
            {"tool_id": "window.minimize", "arguments": {"window_id": "com.google.Chrome:101:0"}},
            auth=AuthorizationContext(
                mode="drive", dry_run=False, drive_consent=True, permissions=frozenset({"accessibility"})
            ),
        )
        assert r_lock.status == "dry_run_preview" and r_lock.dry_run is True and windows.calls == []

        # Guide mode remains read-only (mutation denied)
        mock_bridge = PlannerBridge(reg, allow_mock_execution=True)
        r_guide = await mock_bridge.execute_proposal(
            {"tool_id": "window.focus", "arguments": {"window_id": "com.google.Chrome:101:0"}},
            auth=AuthorizationContext(mode="guide", dry_run=False, permissions=frozenset({"accessibility"})),
        )
        assert r_guide.status == "denied" and windows.calls == []

        # Unknown tool & malformed proposal validation edge cases (covers bridge.py)
        assert (await locked.execute_proposal({"tool_id": "os.exec"})).status == "denied"
        for bad in (
            "not-a-dict",
            {"tool_id": ""},
            {"tool_id": "window.focus", "arguments": "nope"},
            {"tool_id": "window.focus", "task_id": True},
            {"tool_id": "window.focus", "reason": 123},
            {"tool_id": "window.focus", "expected_state": []},
            {"tool_id": "window.focus", "timeout_s": True},
        ):
            _, err = locked.build_request(bad)  # type: ignore[arg-type]
            assert err is not None and err.code == "invalid_proposal"

        # Cancellation propagates before handler executes
        tok = CancellationToken()
        tok.cancel("stop")
        r_can = await mock_bridge.execute_proposal(
            {"tool_id": "window.focus", "arguments": {"window_id": "com.google.Chrome:101:0"}},
            auth=_BG_AUTH,
            token=tok,
        )
        assert r_can.status == "cancelled" and windows.calls == []

        # Fresh classification drift -> stale_target refusal (no mutation!)
        orig_get = windows.get_window
        calls = 0

        async def drift_get(wid: str):
            nonlocal calls
            calls += 1
            w = await orig_get(wid)
            if w is not None and calls == 2:
                return WindowInfo(
                    w.window_id,
                    w.bundle_id,
                    w.app_name,
                    w.title,
                    w.x,
                    w.y,
                    w.width,
                    w.height,
                    pid=w.pid,
                    surface_category="dialog",
                )
            return w

        windows.get_window = drift_get  # type: ignore[method-assign]
        r_stale = await mock_bridge.execute_proposal(
            {"tool_id": "window.focus", "arguments": {"window_id": "com.google.Chrome:101:0"}},
            auth=_BG_AUTH,
        )
        assert r_stale.status == "refused" and r_stale.error.code == "stale_target"
        windows.get_window = orig_get  # type: ignore[method-assign]

        # Tolerance-aware move verification (within 2px succeeds, beyond fails!)
        orig_move = windows.move

        async def drift_move(wid, x, y):
            return await orig_move(wid, x + 2, y - 1)

        windows.move = drift_move  # type: ignore[method-assign]
        r_tol_ok = await mock_bridge.execute_proposal(
            ProposedAction(
                "window.move",
                {"window_id": "com.google.Chrome:101:0", "x": 50, "y": 60},
                expected_state={"tolerance_px": 2},
            ),
            auth=_BG_AUTH,
        )
        assert r_tol_ok.status == "succeeded" and r_tol_ok.verification.ok

        r_tol_bad = await mock_bridge.execute_proposal(
            ProposedAction(
                "window.move",
                {"window_id": "com.google.Chrome:101:0", "x": 50, "y": 60},
                expected_state={"tolerance_px": 0},
            ),
            auth=_BG_AUTH,
        )
        assert r_tol_bad.status == "verification_failed"
        windows.move = orig_move  # type: ignore[method-assign]

        # Unknown ambiguous surface refused with clarification_required status
        r_unk = await mock_bridge.execute_proposal(
            {"tool_id": "window.focus", "arguments": {"display_name": "UnknownApp", "role": "AXWindow"}},
            auth=_BG_AUTH,
        )
        assert r_unk.status == "clarification_required"
        assert "Clarification required" in format_action_feedback(r_unk)

        # Native adapter previews never touch macOS
        assert "focus" in format_preview_summary("window.focus", {"window_id": "w1"})
        assert "minimize" in format_preview_summary("window.minimize", {"window_id": "w1"})
        assert "restore" in format_preview_summary("window.restore", {"window_id": "w1"})
        assert "(10, 20)" in format_preview_summary("window.move", {"window_id": "w1", "x": 10, "y": 20})
        assert "800x600" in format_preview_summary("window.resize", {"window_id": "w1", "width": 800, "height": 600})

    asyncio.run(go())


# ============================================================ 4. Voice Mapping & Bounded TTL Context


def test_voice_mapping_en_te_tenglish_and_context_expiry():
    now_t = [100.0]
    ctx = VoiceContext(max_history=3, ttl_s=60.0, clock=lambda: now_t[0])
    ctx.record_window_ref("chrome:1", bundle_id="com.google.Chrome", app_name="Google Chrome")
    now_t[0] = 110.0
    ctx.record_window_ref("chrome:2", bundle_id="com.google.Chrome", app_name="Google Chrome")
    now_t[0] = 120.0
    ctx.record_window_ref("finder:1", bundle_id="com.apple.finder", app_name="Finder")

    # EN/TE/Tenglish app switching
    assert map_voice_command("Switch to Chrome.").tool_id == "app.activate"
    assert map_voice_command("Bring Finder to the front.").tool_id == "app.activate"
    assert map_voice_command("క్రోమ్‌కి మారి.").tool_id == "app.activate"
    assert map_voice_command("ఫైండర్ ఓపెన్ చేయి.").tool_id == "app.launch"
    assert map_voice_command("Chrome ki switch avvu.").tool_id == "app.activate"
    assert map_voice_command("Finder ni front ki teesukura.").tool_id == "app.activate"

    # Previous window & previous Chrome window (EN + Tenglish)
    p_prev = map_voice_command("Switch back to the window I was using.", context=ctx)
    assert p_prev.tool_id == "window.focus" and p_prev.arguments["window_id"] == "chrome:2"
    p_prev_ch = map_voice_command("Focus my previous Chrome window.", context=ctx)
    assert p_prev_ch.tool_id == "window.focus" and p_prev_ch.arguments["window_id"] == "chrome:2"
    p_prev_te = map_voice_command("Previous Chrome window ki switch avvu.", context=ctx)
    assert p_prev_te.tool_id == "window.focus" and p_prev_te.arguments["window_id"] == "chrome:2"

    # Minimize / Restore / Move / Resize (EN + TE + Tenglish)
    assert map_voice_command("Minimize this window.", context=ctx).tool_id == "window.minimize"
    assert map_voice_command("ఈ విండోను మినిమైజ్ చేయి.", context=ctx).tool_id == "window.minimize"
    assert map_voice_command("Ee window minimize cheyyi.", context=ctx).tool_id == "window.minimize"
    assert map_voice_command("Restore that window.", context=ctx).tool_id == "window.restore"
    assert map_voice_command("విండోను మళ్లీ తెరువు.", context=ctx).tool_id == "window.restore"
    assert map_voice_command("Move this window to the left.", context=ctx).geometry_op == "move_left"
    assert map_voice_command("Move it to the right.", context=ctx).geometry_op == "move_right"
    assert map_voice_command("Center this window.", context=ctx).geometry_op == "center"
    assert map_voice_command("Maximize it.", context=ctx).geometry_op == "maximize"
    assert map_voice_command("Resize this window.", context=ctx).clarification_needed is True
    assert map_voice_command("Resize this window to 900 by 600.", context=ctx).tool_id == "window.resize"

    # Unknown app / missing context -> clarification
    assert map_voice_command("Focus my previous mystery window.", context=ctx).clarification_needed is True

    # TTL expiry clears stale window references safely
    now_t[0] = 300.0
    p_expired = map_voice_command("Minimize it.", context=ctx)
    assert p_expired.clarification_needed is True and p_expired.ambiguous_reason == "missing_window_context"


# ============================================================ 5. All 9 End-to-End Offline Session Flows


def test_session_m27_end_to_end_offline_flows_never_call_native(tmp_path: Path):
    async def go():
        apps, windows = _make_fixtures()
        cfg = Config(
            provider="fake:ok",
            decider="local",
            data_dir=str(tmp_path),
            intent_router_ai=False,
            persist_transcripts=False,
            preferred_reply_language="auto",
            automation_dry_run_bridge=True,
        )
        s = Session(cfg, ws=_FakeWS(), task_store=TaskStore(tmp_path / "tasks.sqlite"))
        s.enable_automation_preview(
            app_backend=apps,
            window_backend=windows,
            geometry_provider=StaticDisplayGeometryProvider(_DISPLAY),
        )
        # Seed bounded window context (as if Chrome ref was seen, then Chrome docs focused).
        _, ctx = s._ensure_automation_bridge()
        ctx.record_window_ref("com.google.Chrome:101:1", bundle_id="com.google.Chrome", app_name="Google Chrome")
        ctx.record_window_ref("com.google.Chrome:101:0", bundle_id="com.google.Chrome", app_name="Google Chrome")

        with patch.object(NativeMacWindowAXBackend, "focus", side_effect=AssertionError("native called!")):
            try:
                # 1. "Switch to Chrome."
                r1 = await s.handle_turn("Switch to Chrome.")
                assert r1["automation_preview"]["lifecycle_stage"] == "preview"
                assert r1["automation_preview"]["results"][0]["tool_id"] == "app.activate"
                assert r1["automation_preview"]["results"][0]["status"] == "dry_run_preview"

                # 2. "Focus my previous Chrome window."
                r2 = await s.handle_turn("Focus my previous Chrome window.")
                assert r2["automation_preview"]["results"][0]["tool_id"] == "window.focus"
                assert r2["automation_preview"]["results"][0]["status"] == "dry_run_preview"
                assert r2["automation_preview"]["plan"]["stage"] == "proposal"

                # 3. "Minimize this window."
                r3 = await s.handle_turn("Minimize this window.")
                assert r3["automation_preview"]["results"][0]["tool_id"] == "window.minimize"
                assert r3["automation_preview"]["results"][0]["status"] == "dry_run_preview"

                # 4. "Restore it."
                r4 = await s.handle_turn("Restore it.")
                assert r4["automation_preview"]["results"][0]["tool_id"] == "window.restore"
                assert r4["automation_preview"]["results"][0]["status"] == "dry_run_preview"

                # 5. "Move this window to the left."
                r5 = await s.handle_turn("Move this window to the left.")
                assert r5["automation_preview"]["results"][0]["tool_id"] == "window.move"
                assert r5["automation_preview"]["plan"]["geometry_plan"]["target_rect"] == {
                    "x": 0,
                    "y": 33,
                    "width": 735,
                    "height": 863,
                }
                assert r5["automation_preview"]["results"][0]["status"] == "dry_run_preview"

                # 6. Telugu application selection
                r6 = await s.handle_turn("క్రోమ్‌కి మారి.")
                assert r6["automation_preview"]["results"][0]["tool_id"] == "app.activate"
                assert r6["automation_preview"]["results"][0]["status"] == "dry_run_preview"

                # 7. Tenglish window operation
                r7 = await s.handle_turn("Ee window minimize cheyyi.")
                assert r7["automation_preview"]["results"][0]["tool_id"] == "window.minimize"
                assert r7["automation_preview"]["results"][0]["status"] == "dry_run_preview"

                # 8. Ambiguous window request (clear context)
                ctx.current_window = None
                ctx.previous_window = None
                ctx.recent_windows.clear()
                r8 = await s.handle_turn("Minimize this window.")
                assert r8["automation_preview"]["clarification_needed"] is True
                assert r8["automation_preview"]["lifecycle_stage"] == "clarification_required"

                # 9. Ordinary conversation remains unchanged
                r9 = await s.handle_turn("What is the difference between a process and a thread?")
                assert r9["decision"]["category"] == "conversation"
                assert "automation_preview" not in r9

                # Zero mock mutations actually executed (dry-run lock held everywhere!)
                assert windows.calls == [] and apps.calls == []
            finally:
                await s.close()

    asyncio.run(go())
