"""Offline regression tests for DROP M2.6.1 using sanitized live M2.6 fixtures.

Strictly offline:
- Zero real macOS Accessibility, NSWorkspace, Space, screenshot, mic, or API calls.
- Reproduces exact recorded live combinations from the M2.6 read-only probe.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from freefall.automation import ActionRequest, AuthorizationContext, ToolRegistry
from freefall.automation.feedback import format_action_feedback, format_selection_feedback
from freefall.automation.tools import (
    DEFAULT_DISCOVERY_LIMITATION,
    AppIdentity,
    WindowInfo,
    classify_window_surface_detail,
    register_window_tools,
    select_window,
)
from freefall.automation.tools.native_macos import NativeMacWindowAXBackend

_BG_AUTH = AuthorizationContext(mode="background", dry_run=False, permissions=frozenset({"accessibility"}))


class _RecordedLiveAX:
    """Synthetic AX backend returning recorded M2.6 live attributes (never touches OS)."""

    kAXValueCGPointType = "point"
    kAXValueCGSizeType = "size"

    def __init__(self, wins_by_pid: dict[int, object]):
        self._wins = wins_by_pid

    def AXUIElementCreateApplication(self, pid: int):
        return {"__pid__": pid}

    def AXUIElementCopyAttributeValue(self, elem, attr, _unused):
        if "__pid__" in elem and attr == "AXWindows":
            return self._wins[elem["__pid__"]]
        if attr in elem:
            val = elem[attr]
            if isinstance(val, tuple) and len(val) == 2 and isinstance(val[0], int) and val[0] < 0:
                return val
            return 0, val
        return -25212, None  # kAXErrorNoValue

    def AXUIElementIsAttributeSettable(self, elem, attr, _unused):
        return 0, elem.get(f"settable_{attr}", False)

    def AXValueGetValue(self, val, val_type, _unused):
        if val is None:
            return False, None
        return True, SimpleNamespace(**val)


def _live_win(
    *,
    role: str | None,
    subrole: str | None,
    title: str = "",
    x=0,
    y=0,
    w=1470,
    h=956,
    focused=False,
    movable=False,
    resizable=False,
):
    d: dict[str, object] = {
        "AXTitle": title,
        "AXPosition": {"x": x, "y": y},
        "AXSize": {"width": w, "height": h},
        "AXMain": focused,
        "AXFocused": focused,
        "AXMinimized": False,
        "settable_AXPosition": movable,
        "settable_AXSize": resizable,
    }
    if role is not None:
        d["AXRole"] = role
    if subrole is not None:
        d["AXSubrole"] = subrole
    return d


def _app(bundle_id: str, name: str, pid: int, *, policy: str):
    return AppIdentity(
        bundle_id=bundle_id,
        display_name=name,
        pid=pid,
        running=True,
        activation_policy=policy,
    )


# ============================================================ 1. Provenance & Exact Live Rules


def test_menubar_agent_and_drop_overlay_classification_with_provenance():
    # Exact live MenuBarAgent surface: accessory + AXWindow + AXDialog -> menu / menubar_surface
    mb = classify_window_surface_detail(
        ax_role="AXWindow",
        ax_subrole="AXDialog",
        bundle_id="com.apple.MenuBarAgent",
        activation_policy="accessory",
    )
    assert mb.category == "menu"
    assert mb.subtype == "menubar_surface"
    assert mb.rule == "menubar_agent_system_menu"
    assert mb.ambiguous is False
    assert mb.to_dict() == {
        "category": "menu",
        "subtype": "menubar_surface",
        "rule": "menubar_agent_system_menu",
        "ambiguous": False,
        "observed_role": "AXWindow",
        "observed_subrole": "AXDialog",
        "observed_bundle_id": "com.apple.MenuBarAgent",
        "observed_policy": "accessory",
    }

    # Exact live DROP companion overlay: ai.freefall.app + accessory + AXWindow + AXSystemDialog
    ov = classify_window_surface_detail(
        ax_role="AXWindow",
        ax_subrole="AXSystemDialog",
        bundle_id="ai.freefall.app",
        activation_policy="accessory",
    )
    assert ov.category == "helper_system"
    assert ov.subtype == "companion_overlay"
    assert ov.rule == "drop_companion_overlay"
    assert ov.ambiguous is False

    # DROP's own Settings/History window (AXStandardWindow) MUST remain standard_window
    drop_std = classify_window_surface_detail(
        ax_role="AXWindow",
        ax_subrole="AXStandardWindow",
        bundle_id="ai.freefall.app",
        activation_policy="accessory",
    )
    assert drop_std.category == "standard_window" and drop_std.rule == "explicit_ax_standard_window"

    # DROP's own confirmation dialog (AXDialog) MUST remain dialog
    drop_dlg = classify_window_surface_detail(
        ax_role="AXWindow",
        ax_subrole="AXDialog",
        bundle_id="ai.freefall.app",
        activation_policy="accessory",
    )
    assert drop_dlg.category == "dialog" and drop_dlg.subtype == "dialog"

    # Unrelated accessory app with AXSystemDialog MUST remain genuine system dialog!
    third_sys = classify_window_surface_detail(
        ax_role="AXWindow",
        ax_subrole="AXSystemDialog",
        bundle_id="com.example.OtherAccessory",
        activation_policy="accessory",
    )
    assert third_sys.category == "dialog"
    assert third_sys.subtype == "system_dialog"
    assert third_sys.rule == "explicit_ax_system_dialog"
    assert third_sys.ambiguous is False

    # Regular user app dialog MUST remain ordinary dialog!
    reg_dlg = classify_window_surface_detail(
        ax_role="AXWindow",
        ax_subrole="AXDialog",
        bundle_id="com.google.Chrome",
        activation_policy="regular",
    )
    assert reg_dlg.category == "dialog" and reg_dlg.subtype == "dialog" and reg_dlg.rule == "explicit_ax_dialog"

    # Live Finder desktop: AXScrollArea with missing subrole -> desktop_surface / finder_desktop
    finder_desk = classify_window_surface_detail(
        ax_role="AXScrollArea",
        ax_subrole="",
        bundle_id="com.apple.finder",
        activation_policy="regular",
    )
    assert finder_desk.category == "desktop_surface"
    assert finder_desk.subtype == "finder_desktop"
    assert finder_desk.rule == "finder_desktop_scroll_area"
    assert finder_desk.ambiguous is False

    # Missing role/subrole and unknown accessory app -> unknown (ambiguous=True)
    miss_both = classify_window_surface_detail(
        ax_role="",
        ax_subrole="",
        bundle_id="ai.freefall.app",
        activation_policy="accessory",
    )
    assert miss_both.category == "unknown" and miss_both.ambiguous is True
    assert miss_both.rule == "missing_ax_role_and_subrole"

    miss_sub = classify_window_surface_detail(
        ax_role="AXWindow",
        ax_subrole="",
        bundle_id="com.example.MysteryAccessory",
        activation_policy="accessory",
    )
    assert miss_sub.category == "unknown" and miss_sub.ambiguous is True
    assert miss_sub.rule == "missing_ax_subrole"


# ============================================================ 2. Recorded Live Fixture Replay & Spaces


def test_recorded_live_fixture_space_awareness_and_regular_only_comparison():
    async def go():
        ax = _RecordedLiveAX(
            {
                # Antigravity IDE (regular): standard focused window
                9358: (
                    0,
                    [
                        _live_win(
                            role="AXWindow",
                            subrole="AXStandardWindow",
                            title="Antigravity Workspace",
                            y=33,
                            h=923,
                            focused=True,
                            resizable=True,
                        )
                    ],
                ),
                # Finder (regular): desktop AXScrollArea with missing AXSubrole (-25212)
                488: (0, [_live_win(role="AXScrollArea", subrole=None)]),
                # Brave Browser (regular): empty AXWindows array (likely on inactive Space!)
                847: (0, []),
                # WhatsApp (regular): empty AXWindows array (leading LRM preserved in raw display_name)
                1632: (0, []),
                # Freefall (accessory): two companion overlays
                21794: (
                    0,
                    [
                        _live_win(role="AXWindow", subrole="AXSystemDialog", movable=True),
                        _live_win(role="AXWindow", subrole="AXSystemDialog", movable=True),
                    ],
                ),
                # MenuBarAgent (accessory): three menu strips reported as AXWindow + AXDialog
                485: (
                    0,
                    [
                        _live_win(role="AXWindow", subrole="AXDialog", h=33, movable=True),
                        _live_win(role="AXWindow", subrole="AXDialog", h=33, movable=True),
                        _live_win(role="AXWindow", subrole="AXDialog", h=33, movable=True),
                    ],
                ),
                # Third-party regular app dialog (save dialog)
                2001: (0, [_live_win(role="AXWindow", subrole="AXDialog", title="Save As", w=520, h=360)]),
                # Prohibited daemon failing with kAXErrorCannotComplete (-25204)
                462: (-25204, None),
                # Prohibited auth agent failing with kAXErrorAPIDisabled (-25211)
                854: (-25211, None),
            }
        )
        apps = [
            _app("com.google.antigravity-ide", "Antigravity IDE", 9358, policy="regular"),
            _app("com.apple.finder", "Finder", 488, policy="regular"),
            _app("com.brave.Browser", "Brave Browser", 847, policy="regular"),
            _app("net.whatsapp.WhatsApp", "\u200eWhatsApp", 1632, policy="regular"),
            _app("com.example.Editor", "Editor", 2001, policy="regular"),
            _app("ai.freefall.app", "Freefall", 21794, policy="accessory"),
            _app("com.apple.MenuBarAgent", "MenuBarAgent", 485, policy="accessory"),
            _app("", "universalaccessd", 462, policy="prohibited"),
            _app(
                "com.apple.AuthenticationServicesCore.AuthenticationServicesAgent",
                "AuthAgent",
                854,
                policy="prohibited",
            ),
        ]
        backend = NativeMacWindowAXBackend(enabled=True, ax=ax, trusted_fn=lambda: True, running_apps_fn=lambda: apps)
        reg = ToolRegistry()
        register_window_tools(reg, backend)

        # Unfiltered diagnostic run
        r_all = await reg.dispatch(ActionRequest("window.list", {"regular_only": False}, auth=_BG_AUTH))
        assert r_all.status == "succeeded"
        out = r_all.output
        assert out["partial"] is True
        assert out["windows_exposed"] == 8
        assert out["window_scope"] == "ax_exposed_only"
        assert out["space_visibility"] == "active_space_or_ax_exposed"
        assert out["global_window_presence"] == "unknown"
        assert out["discovery_limitation"] == DEFAULT_DISCOVERY_LIMITATION

        # Exact live category counts: MenuBarAgent -> menu, DROP -> helper_system, Editor -> dialog!
        counts = out["category_counts"]
        assert counts["standard_windows"] == 1  # Antigravity IDE
        assert counts["dialogs_and_sheets"] == 1  # ONLY Editor's genuine "Save As" dialog!
        assert counts["desktop_and_menus"] == 4  # 1 Finder desktop + 3 MenuBarAgent menu strips
        assert counts["helper_system"] == 2  # 2 DROP companion overlays
        assert counts["unknown"] == 0
        assert counts["unavailable"] == 2  # PID 462 (-25204) + PID 854 (-25211)

        by_id = {w["window_id"]: w for w in out["all_windows"]}
        assert by_id["ai.freefall.app:21794:0"]["surface_subtype"] == "companion_overlay"
        assert by_id["ai.freefall.app:21794:0"]["classification_rule"] == "drop_companion_overlay"
        assert by_id["ai.freefall.app:21794:0"]["classification_ambiguous"] is False
        assert by_id["com.apple.MenuBarAgent:485:0"]["surface_category"] == "menu"
        assert by_id["com.apple.MenuBarAgent:485:0"]["surface_subtype"] == "menubar_surface"
        assert by_id["com.apple.MenuBarAgent:485:0"]["classification_rule"] == "menubar_agent_system_menu"
        assert by_id["com.apple.finder:488:0"]["surface_subtype"] == "finder_desktop"
        assert by_id["com.google.antigravity-ide:9358:0"]["classification_rule"] == "explicit_ax_standard_window"
        assert by_id["pid:462:unavailable"]["ax_error_code"] == -25204
        assert (
            by_id["com.apple.AuthenticationServicesCore.AuthenticationServicesAgent:854:unavailable"]["ax_error_code"]
            == -25211
        )

        # Space-awareness on empty AXWindows arrays (Brave & WhatsApp)
        zero_by_bid = {z["bundle_id"]: z for z in out["zero_window_apps"]}
        assert set(zero_by_bid) == {"com.brave.Browser", "net.whatsapp.WhatsApp"}
        for z in zero_by_bid.values():
            assert z["windows_exposed"] == 0
            assert z["window_scope"] == "ax_exposed_only"
            assert z["space_visibility"] == "ax_exposed_empty"
            assert z["global_window_presence"] == "unknown"

        msg_all = format_action_feedback(r_all)
        assert "1 window" in msg_all and "1 dialog/sheet" in msg_all
        assert "4 desktop/menu surfaces" in msg_all and "2 helper surfaces" in msg_all
        assert "Some background applications could not expose their window information." in msg_all
        assert "2 app(s) exposed no Accessibility windows on the active Space (other Spaces unknown)." in msg_all

        # Comparison: regular_only=True yields identical policy stats and regular classifications
        r_reg = await reg.dispatch(ActionRequest("window.list", {"regular_only": True}, auth=_BG_AUTH))
        assert r_reg.status == "succeeded"
        reg_out = r_reg.output
        assert reg_out["discovered_by_policy"] == out["discovered_by_policy"]
        assert reg_out["filtered_apps_count"] == 4
        assert reg_out["filtered_by_policy"] == {"accessory": 2, "prohibited": 2}
        assert reg_out["unavailable_count"] == 0
        assert reg_out["partial"] is False
        assert reg_out["zero_window_apps"] == out["zero_window_apps"]
        assert reg_out["global_window_presence"] == "unknown"
        assert [w for w in reg_out["all_windows"] if w["activation_policy"] == "regular"] == [
            w for w in out["all_windows"] if w["activation_policy"] == "regular"
        ]

        # regular_only=True does NOT assume guaranteed success when a regular app fails AX!
        ax_fail_reg = _RecordedLiveAX({3001: (-25204, None)})
        b_fail = NativeMacWindowAXBackend(
            enabled=True,
            ax=ax_fail_reg,
            trusted_fn=lambda: True,
            running_apps_fn=lambda: [_app("com.example.Hung", "Hung", 3001, policy="regular")],
        )
        reg_fail = ToolRegistry()
        register_window_tools(reg_fail, b_fail)
        rf = await reg_fail.dispatch(ActionRequest("window.list", {"regular_only": True}, auth=_BG_AUTH))
        assert rf.status == "not_available" and rf.output["error_code"] == "ax_windows_unavailable"

    asyncio.run(go())


# ============================================================ 3. Semantic Selection Respecting Classification


def test_semantic_selection_excludes_overlays_menus_and_ambiguous_unknowns():
    wins = [
        WindowInfo(
            "ai.freefall.app:21794:0",
            "ai.freefall.app",
            "Freefall",
            "",
            0,
            0,
            1470,
            956,
            ax_role="AXWindow",
            ax_subrole="AXSystemDialog",
            surface_category="helper_system",
            surface_subtype="companion_overlay",
            classification_rule="drop_companion_overlay",
            activation_policy="accessory",
        ),
        WindowInfo(
            "com.apple.MenuBarAgent:485:0",
            "com.apple.MenuBarAgent",
            "MenuBarAgent",
            "",
            0,
            0,
            1470,
            33,
            ax_role="AXWindow",
            ax_subrole="AXDialog",
            surface_category="menu",
            surface_subtype="menubar_surface",
            classification_rule="menubar_agent_system_menu",
            activation_policy="accessory",
        ),
        WindowInfo(
            "com.example.Editor:2001:0",
            "com.example.Editor",
            "Editor",
            "Save As",
            100,
            100,
            520,
            360,
            ax_role="AXWindow",
            ax_subrole="AXDialog",
            surface_category="dialog",
            surface_subtype="dialog",
            classification_rule="explicit_ax_dialog",
        ),
        WindowInfo(
            "com.example.Unknown:5000:0",
            "com.example.Unknown",
            "UnknownApp",
            "Mystery",
            0,
            0,
            500,
            400,
            ax_role="AXWindow",
            ax_subrole="",
            surface_category="unknown",
            classification_rule="missing_ax_subrole",
            classification_ambiguous=True,
        ),
        WindowInfo(
            "com.example.Bad:6000:unavailable",
            "com.example.Bad",
            "BadApp",
            "",
            0,
            0,
            0,
            0,
            ax_available=False,
            movable=False,
            resizable=False,
            classification_rule="ax_unavailable",
            classification_ambiguous=True,
        ),
    ]

    # Companion overlay NOT treated as normal document window
    s_ov = select_window(wins, display_name="Freefall")
    assert s_ov.status == "not_found" and s_ov.reason == "non_document_surface_excluded"

    # Companion overlay IS selectable when explicitly requested by subtype
    s_ov_exp = select_window(wins, bundle_id="ai.freefall.app", subtype="companion_overlay")
    assert s_ov_exp.status == "selected" and s_ov_exp.window is not None

    # Menu surface NOT selected when querying by app name alone
    s_menu = select_window(wins, display_name="MenuBarAgent")
    assert s_menu.status == "not_found" and s_menu.reason == "non_document_surface_excluded"

    # Dialog remains selectable when explicitly requested
    s_dlg = select_window(wins, display_name="Editor", title="Save As", category="dialog")
    assert s_dlg.status == "selected" and s_dlg.window.window_id == "com.example.Editor:2001:0"

    # Ambiguous unknown surface requires explicit evidence (title+role or window_id)
    s_unk_amb = select_window(wins, display_name="UnknownApp")
    assert s_unk_amb.status == "clarification_required"
    assert s_unk_amb.reason == "unknown_surface_requires_explicit_evidence"

    s_unk_ok = select_window(wins, display_name="UnknownApp", title="Mystery", role="AXWindow")
    assert s_unk_ok.status == "selected"

    # Incomplete AX entry never becomes actionable
    s_inc = select_window(wins, window_id="com.example.Bad:6000:unavailable")
    assert s_inc.status == "incomplete_ax"
    assert format_selection_feedback(s_inc) == "Accessibility data is incomplete for this window."

    # Backward-compatible serialization carries new provenance fields
    ser = wins[0].to_dict()
    assert ser["surface_subtype"] == "companion_overlay"
    assert ser["classification_rule"] == "drop_companion_overlay"
    assert ser["classification_ambiguous"] is False
