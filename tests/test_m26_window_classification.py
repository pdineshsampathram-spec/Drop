"""Comprehensive offline tests for DROP Milestone M2.6 (window classification & selection).

Strictly offline:
- Uses synthetic Accessibility trees, mocked backends, and in-memory registries only.
- Zero real macOS Accessibility, NSWorkspace, screenshot, mic, API, or permission calls.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from freefall.automation import ActionRequest, AuthorizationContext, ToolRegistry
from freefall.automation.feedback import format_action_feedback, format_selection_feedback
from freefall.automation.tools import (
    WINDOW_CATEGORIES,
    AppIdentity,
    MockWindowAXBackend,
    WindowInfo,
    classify_window_surface,
    format_process_key,
    format_window_id,
    register_window_tools,
    select_window,
)
from freefall.automation.tools.native_macos import NativeMacWindowAXBackend

_BG_AUTH = AuthorizationContext(mode="background", dry_run=False, permissions=frozenset({"accessibility"}))


class _SyntheticAX:
    kAXValueCGPointType = "point"
    kAXValueCGSizeType = "size"

    def __init__(self, wins_by_pid: dict[int, object]):
        self._wins = wins_by_pid

    def AXUIElementCreateApplication(self, pid: int):
        return {"__pid__": pid}

    def AXUIElementCopyAttributeValue(self, elem, attr, _unused):
        if "__pid__" in elem and attr == "AXWindows":
            res = self._wins[elem["__pid__"]]
            return res
        if attr in elem:
            val = elem[attr]
            if isinstance(val, tuple) and len(val) == 2 and isinstance(val[0], int) and val[0] < 0:
                return val
            return 0, val
        return -25205, None  # kAXErrorAttributeUnsupported

    def AXUIElementIsAttributeSettable(self, elem, attr, _unused):
        return 0, elem.get(f"settable_{attr}", True)

    def AXValueGetValue(self, val, val_type, _unused):
        if val is None:
            return False, None
        return True, SimpleNamespace(**val)


def _w(
    title: str = "",
    *,
    role: str | object = "AXWindow",
    subrole: str | object = "AXStandardWindow",
    x=0,
    y=0,
    w=1000,
    h=700,
    focused=False,
    minimized=False,
    movable=True,
    resizable=True,
):
    d: dict[str, object] = {
        "AXTitle": title,
        "AXPosition": {"x": x, "y": y},
        "AXSize": {"width": w, "height": h},
        "AXMain": focused,
        "AXFocused": focused,
        "AXMinimized": minimized,
        "settable_AXPosition": movable,
        "settable_AXSize": resizable,
    }
    if role is not None:
        d["AXRole"] = role
    if subrole is not None:
        d["AXSubrole"] = subrole
    return d


def _app(
    bundle_id: str,
    name: str,
    pid: int | None,
    *,
    policy: str = "regular",
    running: bool = True,
):
    return AppIdentity(
        bundle_id=bundle_id,
        display_name=name,
        pid=pid,
        running=running,
        activation_policy=policy,
    )


# ============================================================ 1. Surface Classification


def test_classify_all_documented_macos_surfaces_without_guessing():
    assert (
        classify_window_surface(
            ax_role="AXWindow",
            ax_subrole="AXStandardWindow",
            bundle_id="com.google.Chrome",
            activation_policy="regular",
        )
        == "standard_window"
    )
    assert classify_window_surface(ax_role="AXWindow", ax_subrole="AXDialog", bundle_id="com.google.Chrome") == "dialog"
    assert classify_window_surface(ax_role="AXWindow", ax_subrole="AXSystemDialog") == "dialog"
    assert classify_window_surface(ax_role="AXSheet", ax_subrole="AXSheet") == "sheet"
    assert classify_window_surface(ax_role="AXWindow", ax_subrole="AXSheet") == "sheet"
    assert classify_window_surface(ax_role="AXWindow", ax_subrole="AXFloatingWindow") == "utility_panel"
    assert classify_window_surface(ax_role="AXPopover") == "utility_panel"
    assert classify_window_surface(ax_role="AXDrawer") == "utility_panel"
    assert classify_window_surface(
        ax_role="AXWindow", ax_subrole="AXSystemFloatingWindow", activation_policy="regular"
    ) == ("utility_panel")
    assert (
        classify_window_surface(
            ax_role="AXWindow",
            ax_subrole="AXSystemFloatingWindow",
            bundle_id="com.apple.MenuBarAgent",
            activation_policy="accessory",
        )
        == "helper_system"
    )
    assert (
        classify_window_surface(
            ax_role="AXWindow",
            ax_subrole="",
            bundle_id="com.apple.MenuBarAgent",
            activation_policy="accessory",
        )
        == "helper_system"
    )
    assert classify_window_surface(ax_role="AXWindow", ax_subrole="", activation_policy="prohibited") == "helper_system"
    assert classify_window_surface(ax_role="AXMenuBar", bundle_id="com.apple.MenuBarAgent") == "menu"
    assert classify_window_surface(ax_role="AXMenu") == "menu"
    assert classify_window_surface(ax_role="AXMenuBarItem") == "menu"
    assert classify_window_surface(ax_role="AXScrollArea", bundle_id="com.apple.finder") == "desktop_surface"
    assert classify_window_surface(ax_role="AXDesktop", bundle_id="com.apple.finder") == "desktop_surface"
    assert classify_window_surface(ax_role="AXGroup", ax_subrole="AXDesktop") == "desktop_surface"
    # Real Finder folder window stays standard_window!
    assert (
        classify_window_surface(
            ax_role="AXWindow", ax_subrole="AXStandardWindow", bundle_id="com.apple.finder", activation_policy="regular"
        )
        == "standard_window"
    )
    # Missing AXRole, missing AXSubrole on AXWindow, unknown roles, unavailable -> unknown (never guessed!)
    assert classify_window_surface(ax_role="", ax_subrole="", bundle_id="com.google.Chrome") == "unknown"
    assert classify_window_surface(ax_role="AXWindow", ax_subrole="", bundle_id="com.google.Chrome") == "unknown"
    assert classify_window_surface(ax_role="AXCustomWidget", ax_subrole="AXOdd") == "unknown"
    assert classify_window_surface(ax_role="AXWindow", ax_subrole="AXStandardWindow", ax_available=False) == "unknown"


# ============================================================ 2. Process Identity Helpers


def test_empty_bundle_id_identity_preserves_pid_without_fabricating_bundle_id():
    assert format_process_key("com.google.Chrome", 100) == "bundle:com.google.Chrome"
    assert format_process_key("", 462) == "pid:462"
    assert format_process_key("", None) == "pid:unknown"
    assert format_process_key("", True) == "pid:unknown"
    assert format_window_id("com.google.Chrome", 100, "0") == "com.google.Chrome:100:0"
    assert format_window_id("", 462, "0") == "pid:462:0"
    assert format_window_id("", 463, "0") == "pid:463:0"
    assert format_window_id("", 462, "0") != format_window_id("", 463, "0")
    assert format_window_id("", None, "unavailable") == "pid:unknown:unavailable"
    a = _app("", "Daemon", 462, policy="prohibited")
    assert a.bundle_id == ""
    assert a.identity_key == "pid:462"
    assert a.to_dict()["identity_key"] == "pid:462"


# ============================================================ 3. Native Discovery + Classification + Filtering


def test_native_m26_classification_filtering_missing_attrs_empty_bundles_and_errors():
    async def go():
        ax = _SyntheticAX(
            {
                101: (
                    0,
                    [
                        _w("Main", role="AXWindow", subrole="AXStandardWindow", focused=True),
                        _w("Open File", role="AXWindow", subrole="AXDialog"),
                        _w("Save", role="AXSheet", subrole="AXSheet"),
                        _w("Inspector", role="AXWindow", subrole="AXFloatingWindow"),
                        _w("NoRole", role=None, subrole=None),
                        _w("NoSubrole", role="AXWindow", subrole=None),
                        _w("Mystery", role="AXVendorSurface", subrole="AXVendorSub"),
                        None,  # Invalid/stale None handle inside AXWindows
                    ],
                ),
                102: (
                    0,
                    [
                        _w("", role="AXScrollArea", subrole="AXUnknown", movable=False, resizable=False),
                        _w("Downloads", role="AXWindow", subrole="AXStandardWindow"),
                    ],
                ),
                103: (
                    0,
                    [
                        _w("", role="AXMenuBar", subrole="AXMenuBar", h=33),
                        _w("", role="AXWindow", subrole="AXSystemFloatingWindow", h=33),
                    ],
                ),
                104: (-25204, None),  # Background daemon with empty bundle_id
                105: (-25211, None),  # Unknown-policy helper with kAXErrorAPIDisabled
            }
        )
        apps = [
            _app("com.google.Chrome", "Google Chrome", 101, policy="regular"),
            _app("com.apple.finder", "Finder", 102, policy="regular"),
            _app("com.apple.MenuBarAgent", "MenuBarAgent", 103, policy="accessory"),
            _app("", "universalaccessd", 104, policy="prohibited"),
            _app("com.apple.AuthAgent", "AuthAgent", 105, policy=""),
            _app("com.example.NoPid", "NoPid", None, policy="regular", running=True),
        ]
        backend = NativeMacWindowAXBackend(enabled=True, ax=ax, trusted_fn=lambda: True, running_apps_fn=lambda: apps)
        reg = ToolRegistry()
        register_window_tools(reg, backend)

        # Unfiltered discovery preserves EVERY category, unknown surfaces, empty bundle_id, missing PID, and AX errors!
        r_all = await reg.dispatch(ActionRequest("window.list", auth=_BG_AUTH))
        assert r_all.status == "succeeded"
        out = r_all.output
        assert out["partial"] is True
        assert out["regular_only"] is False
        assert out["filtered_apps_count"] == 0
        assert out["discovered_by_policy"] == {"accessory": 1, "prohibited": 1, "regular": 3, "unknown": 1}
        counts = out["category_counts"]
        assert counts["standard_windows"] == 2
        assert counts["dialogs_and_sheets"] == 2
        assert counts["utility_panels"] == 1
        assert counts["desktop_and_menus"] == 2
        assert counts["helper_system"] == 1
        assert counts["unknown"] == 3  # NoRole, NoSubrole, Mystery
        assert counts["unavailable"] == 4  # Chrome None handle, PID 104 (-25204), PID 105 (-25211), NoPid (missing_pid)

        by_id = {w["window_id"]: w for w in out["all_windows"]}
        # Empty bundle_id preserved cleanly with PID key
        assert by_id["pid:104:unavailable"]["bundle_id"] == ""
        assert by_id["pid:104:unavailable"]["process_key"] == "pid:104"
        assert by_id["pid:104:unavailable"]["ax_error_code"] == -25204
        assert by_id["pid:104:unavailable"]["movable"] is False
        assert by_id["pid:104:unavailable"]["resizable"] is False
        # Missing PID recorded safely without fabricating a bundle_id or PID
        assert by_id["com.example.NoPid:unknown:unavailable"]["error_code"] == "missing_pid"
        assert by_id["com.example.NoPid:unknown:unavailable"]["ax_available"] is False
        # Stale None element recorded as kAXErrorInvalidUIElement (-25202) and never actionable
        assert by_id["com.google.Chrome:101:7"]["ax_error_code"] == -25202
        assert by_id["com.google.Chrome:101:7"]["ax_available"] is False
        assert "com.google.Chrome:101:7" not in backend._element_refs
        # Exact AXRole/AXSubrole missing errors preserved in metadata_errors without crashing
        assert any(e["attribute"] == "AXRole" and e["ax_error_code"] == -25205 for e in out["metadata_errors"])
        assert any(e["attribute"] == "AXSubrole" and e["ax_error_code"] == -25205 for e in out["metadata_errors"])
        # Category buckets contain the right entries
        assert {w["title"] for w in out["categories"]["standard_windows"]} == {"Main", "Downloads"}
        assert {w["title"] for w in out["categories"]["dialogs_and_sheets"]} == {"Open File", "Save"}
        assert {w["surface_category"] for w in out["categories"]["desktop_and_menus"]} == {"desktop_surface", "menu"}
        # Honest summary mentions categories and unavailable background apps
        msg = format_action_feedback(r_all)
        assert "2 windows" in msg and "2 dialogs/sheets" in msg and "1 helper surface" in msg
        assert "Some background applications could not expose their window information." in msg

        # Filtered discovery by regular_only reports filtered apps & policy counts honestly
        r_reg = await reg.dispatch(ActionRequest("window.list", {"regular_only": True}, auth=_BG_AUTH))
        assert r_reg.output["regular_only"] is True
        assert r_reg.output["filtered_apps_count"] == 3
        assert r_reg.output["filtered_by_policy"] == {"accessory": 1, "prohibited": 1, "unknown": 1}
        assert "Filtered out 3 non-regular app(s)." in format_action_feedback(r_reg)
        # No -25204 / -25211 calls from filtered background apps!
        assert not any(e["pid"] in (104, 105) for e in r_reg.output["app_errors"])

        # Filtered by category preserves `all_windows` and `categories`!
        r_cat = await reg.dispatch(
            ActionRequest("window.list", {"category": "dialog", "display_name": "google chrome"}, auth=_BG_AUTH)
        )
        assert r_cat.output["count"] == 1
        assert r_cat.output["windows"][0]["title"] == "Open File"
        assert len(r_cat.output["all_windows"]) == 15
        assert r_cat.output["filtered_out_count"] == 14

        # Invalid category refused cleanly
        r_bad = await reg.dispatch(ActionRequest("window.list", {"category": "bogus"}, auth=_BG_AUTH))
        assert r_bad.status == "refused" and r_bad.error.code == "invalid_category"

        # Empty match after category filter reports no_windows while keeping all_windows
        r_none = await reg.dispatch(
            ActionRequest("window.list", {"category": "dialog", "display_name": "Finder"}, auth=_BG_AUTH)
        )
        assert r_none.status == "succeeded" and r_none.output["count"] == 0
        assert r_none.output["discovery_status"] == "no_windows"
        assert len(r_none.output["all_windows"]) == 15

        # Fallback WindowAXBackend (no list_windows_report) supports regular_only filtering & stats too
        fb = MockWindowAXBackend(
            [
                WindowInfo(
                    "w1",
                    "com.google.Chrome",
                    "Chrome",
                    "Docs",
                    0,
                    0,
                    800,
                    600,
                    activation_policy="regular",
                    ax_role="AXWindow",
                    ax_subrole="AXStandardWindow",
                    surface_category="standard_window",
                ),
                WindowInfo(
                    "w2",
                    "com.apple.MenuBarAgent",
                    "MenuBarAgent",
                    "",
                    0,
                    0,
                    800,
                    33,
                    activation_policy="accessory",
                    ax_role="AXMenuBar",
                    surface_category="menu",
                ),
            ]
        )
        reg_fb = ToolRegistry()
        register_window_tools(reg_fb, fb)
        rfb = await reg_fb.dispatch(ActionRequest("window.list", {"regular_only": True}, auth=_BG_AUTH))
        assert rfb.status == "succeeded" and rfb.output["count"] == 1
        assert rfb.output["filtered_apps_count"] == 1 and rfb.output["filtered_by_policy"] == {"accessory": 1}

    asyncio.run(go())


# ============================================================ 4. Semantic Window Selection


def test_semantic_window_selection_exact_ambiguity_and_incomplete_ax():
    wins = [
        WindowInfo(
            "c1",
            "com.google.Chrome",
            "Google Chrome",
            "Project Report",
            0,
            0,
            1200,
            800,
            ax_role="AXWindow",
            ax_subrole="AXStandardWindow",
            surface_category="standard_window",
            focused=True,
        ),
        WindowInfo(
            "c2",
            "com.google.Chrome",
            "Google Chrome",
            "Untitled",
            40,
            40,
            800,
            600,
            ax_role="AXWindow",
            ax_subrole="AXStandardWindow",
            surface_category="standard_window",
        ),
        WindowInfo(
            "c3",
            "com.google.Chrome",
            "Google Chrome",
            "Untitled",
            80,
            80,
            800,
            600,
            ax_role="AXWindow",
            ax_subrole="AXStandardWindow",
            surface_category="standard_window",
            focused=False,
        ),
        WindowInfo(
            "a1",
            "com.example.AppA",
            "Twin",
            "Main",
            0,
            0,
            600,
            400,
            ax_role="AXWindow",
            ax_subrole="AXStandardWindow",
            surface_category="standard_window",
        ),
        WindowInfo(
            "a2",
            "com.example.AppB",
            "Twin",
            "Main",
            20,
            20,
            600,
            400,
            ax_role="AXWindow",
            ax_subrole="AXStandardWindow",
            surface_category="standard_window",
        ),
        WindowInfo(
            "bad1",
            "com.example.Opaque",
            "Opaque",
            "Secret",
            0,
            0,
            0,
            0,
            ax_available=False,
            movable=False,
            resizable=False,
        ),
    ]

    # Empty criteria -> clarification_required
    s_empty = select_window(wins)
    assert s_empty.status == "clarification_required" and s_empty.reason == "missing_selection_criteria"

    # Partial title MUST NOT match ("Project" != "Project Report")
    s_part = select_window(wins, bundle_id="com.google.Chrome", title="Project")
    assert s_part.status == "not_found"
    assert "No matching window" in format_selection_feedback(s_part)

    # Exact match by app + bidi-normalized title + role + subrole + category
    s_ok = select_window(
        wins,
        display_name="\u200egoogle chrome",
        title="project report",
        role="AXWindow",
        subrole="AXStandardWindow",
        category="standard_window",
    )
    assert s_ok.status == "selected" and s_ok.window is not None and s_ok.window.window_id == "c1"
    assert s_ok.to_dict()["window"]["window_id"] == "c1"
    assert "Matched window c1." == format_selection_feedback(s_ok)

    # Duplicate titles -> clarification_required (never picks arbitrarily!)
    s_dup = select_window(wins, bundle_id="com.google.Chrome", title="Untitled")
    assert s_dup.status == "clarification_required" and s_dup.reason == "ambiguous_window"
    assert len(s_dup.candidates) == 2
    assert format_selection_feedback(s_dup) == "Multiple windows match your request. Which one do you mean?"

    # Ambiguous application display name across distinct bundle IDs -> clarification_required
    s_amb_app = select_window(wins, display_name="Twin", title="Main")
    assert s_amb_app.status == "clarification_required" and s_amb_app.reason == "ambiguous_application"

    # Incomplete AX reference -> incomplete_ax (never selected!)
    s_inc = select_window(wins, window_id="bad1")
    assert s_inc.status == "incomplete_ax"
    assert format_selection_feedback(s_inc) == "Accessibility data is incomplete for this window."

    # Single accessible + incomplete matching same query -> clarification_required
    mix = [
        WindowInfo("ok_x", "com.x.A", "X", "Doc", 0, 0, 500, 400, ax_available=True),
        WindowInfo("inc_x", "com.x.A", "X", "Doc", 0, 0, 0, 0, ax_available=False, movable=False, resizable=False),
    ]
    s_mix = select_window(mix, bundle_id="com.x.A", title="Doc")
    assert s_mix.status == "clarification_required" and s_mix.reason == "ambiguous_with_incomplete_ax"

    # Explicit prefer_focused=True breaks tie ONLY when exactly one match is focused
    tie = [
        WindowInfo("t1", "com.x.A", "X", "Doc", 0, 0, 500, 400, focused=True),
        WindowInfo("t2", "com.x.A", "X", "Doc", 20, 20, 500, 400, focused=False),
    ]
    assert select_window(tie, bundle_id="com.x.A", title="Doc", prefer_focused=False).status == "clarification_required"
    s_foc = select_window(tie, bundle_id="com.x.A", title="Doc", prefer_focused=True)
    assert s_foc.status == "selected" and s_foc.window.window_id == "t1" and "focused" in s_foc.matched_by

    # Verify all 8 documented category constants present
    assert set(WINDOW_CATEGORIES) == {
        "standard_window",
        "dialog",
        "sheet",
        "utility_panel",
        "menu",
        "desktop_surface",
        "helper_system",
        "unknown",
    }
