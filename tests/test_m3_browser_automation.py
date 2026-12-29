"""Offline regression tests for DROP M3 safe browser automation foundation.

Verifies direct reuse of upstream Freefall (`open_links`, `validate_safe_url`,
`commands.parse_line`, `elements.ElementStore`/`SECURE_ROLES`, `decide.local.RISKY`)
plus browser discovery, multi-window/tab ambiguity, page inspection, secure-field
masking, stale element rejection, URL/SSRF blocking, command dispatch, authorization
boundaries, dry-run lock, cancellation, timeouts, verification failures, EN/TE/Tenglish
voice intents, and the full mocked YouTube search vertical slice.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from freefall.automation import (
    ActionError,
    ActionRequest,
    ActionResult,
    AuthorizationContext,
    CancellationToken,
    ToolRegistry,
)
from freefall.automation.bridge import PlannerBridge
from freefall.automation.feedback import format_action_feedback, format_preview_summary
from freefall.automation.tools import (
    M2_TOOL_IDS,
    M3_BROWSER_TOOL_IDS,
    SUPPORTED_BROWSERS,
    AppIdentity,
    BrowserCommandOutcome,
    DisabledBrowserCommandRunner,
    MockAppBackend,
    MockBrowserCommandRunner,
    MockWindowAXBackend,
    WindowInfo,
    execute_browser_search_slice,
    register_browser_tools,
    validate_browser_url,
)
from freefall.automation.voice_map import map_voice_command
from freefall.commands import Command
from freefall.elements import ElementStore, parse_table

_CHROME = "com.google.chrome"
_BRAVE = "com.brave.browser"
_PID = 4242


def _browser_app(bundle_id: str = _CHROME, name: str = "Google Chrome", pid: int = _PID) -> AppIdentity:
    return AppIdentity(
        bundle_id=bundle_id,
        display_name=name,
        pid=pid,
        running=True,
        active=True,
        activation_policy="regular",
    )


def _browser_win(
    bundle_id: str = _CHROME,
    app_name: str = "Google Chrome",
    idx: int = 0,
    pid: int = _PID,
    title: str = "YouTube",
    native_window_id: str = "5001",
    cg_window_id: int | None = 5001,
    identity_source: str = "cg_window_id_correlated",
) -> WindowInfo:
    return WindowInfo(
        window_id=f"{bundle_id}:{pid}:{idx}",
        bundle_id=bundle_id,
        app_name=app_name,
        title=title,
        x=0,
        y=33,
        width=1440,
        height=850,
        ax_available=True,
        focused=True,
        minimized=False,
        fullscreen=False,
        pid=pid,
        ax_role="AXWindow",
        ax_subrole="AXStandardWindow",
        surface_category="standard_window",
        native_window_id=native_window_id,
        cg_window_id=cg_window_id,
        identity_source=identity_source,
        identity_confidence="high" if identity_source == "cg_window_id_correlated" else "low",
    )


def _youtube_table(*, table_id: str = "e1", frame_seq: int = 10, results: bool = False) -> dict[str, Any]:
    els: list[dict[str, Any]] = [
        {
            "n": 1,
            "role": "AXSearchField",
            "title": "Search",
            "placeholder": "Search",
            "x": 400,
            "y": 90,
            "w": 500,
            "h": 40,
        },
        {"n": 2, "role": "AXButton", "title": "Search", "x": 910, "y": 90, "w": 60, "h": 40},
        {"n": 3, "role": "AXButton", "title": "Delete Account", "x": 1100, "y": 90, "w": 120, "h": 40},
        {
            "n": 4,
            "role": "AXSecureTextField",
            "title": "Password",
            "value": "super-secret",
            "x": 400,
            "y": 200,
            "w": 300,
            "h": 36,
        },
    ]
    if results:
        els.append(
            {
                "n": 5,
                "role": "AXLink",
                "title": "AI Agent Automation Tutorials - Full Course",
                "x": 200,
                "y": 260,
                "w": 640,
                "h": 48,
            }
        )
    return {"table": table_id, "frame_seq": frame_seq, "frame": [1440, 850], "elements": els}


def _bg_auth(*, approved: bool = False) -> AuthorizationContext:
    return AuthorizationContext(
        mode="background",
        dry_run=False,
        approved_by_user=approved,
        permissions=frozenset({"accessibility"}),
    )


def _make_stack(
    *,
    apps: list[AppIdentity] | None = None,
    windows: list[WindowInfo] | None = None,
    runner: Any = None,
    table_payload: dict[str, Any] | None = None,
    settle_timeout_s: float = 0.2,
) -> tuple[ToolRegistry, ElementStore, MockBrowserCommandRunner]:
    store = ElementStore()
    if table_payload is not None:
        store.put(parse_table(table_payload))
    eff_runner = (
        runner
        if runner is not None
        else MockBrowserCommandRunner(enabled=True, element_store=store, url="https://www.youtube.com", title="YouTube")
    )
    reg = ToolRegistry()
    register_browser_tools(
        reg,
        app_backend=MockAppBackend(apps if apps is not None else [_browser_app()]),
        window_backend=MockWindowAXBackend(windows if windows is not None else [_browser_win()]),
        element_store=store,
        command_runner=eff_runner,
        settle_timeout_s=settle_timeout_s,
    )
    return reg, store, eff_runner


# ------------------------------------------------------------------ Discovery & Compatibility


def test_m2_tool_ids_preserved_and_default_runner_disabled() -> None:
    assert len(M2_TOOL_IDS) == 19
    assert len(M3_BROWSER_TOOL_IDS) == 4
    assert _CHROME in SUPPORTED_BROWSERS and _BRAVE in SUPPORTED_BROWSERS

    disabled = DisabledBrowserCommandRunner()
    assert disabled.enabled is False
    out = asyncio.run(
        disabled.execute_command(
            command=Command("inspect", {}, "inspect", 0),
            bundle_id=_CHROME,
            window_id=f"{_CHROME}:{_PID}:0",
            pid=_PID,
            mode="dry-run",
            confirmed=False,
            cancel=CancellationToken(),
        )
    )
    assert out.ok is False and out.error == "browser_runner_disabled"


def test_browser_discovery_identity_and_ambiguity() -> None:
    reg, _, _ = _make_stack()
    res = asyncio.run(reg.dispatch(ActionRequest(tool_id="browser.discover", arguments={}, auth=_bg_auth())))
    assert res.status == "succeeded"
    assert res.output["browser"]["bundle_id"] == _CHROME
    assert res.output["window"]["native_window_id"] == "5001"

    # Unsupported bundle ID rejected.
    r_bad = asyncio.run(
        reg.dispatch(
            ActionRequest(tool_id="browser.discover", arguments={"bundle_id": "com.evil.fake"}, auth=_bg_auth())
        )
    )
    assert r_bad.status == "refused" and r_bad.error is not None and r_bad.error.code == "browser_not_supported"

    # Multiple browser windows -> clarification_required (never guess).
    reg_multi, _, _ = _make_stack(
        windows=[
            _browser_win(idx=0, title="Tab A", native_window_id="5001", cg_window_id=5001),
            _browser_win(idx=1, title="Tab B", native_window_id="5002", cg_window_id=5002),
        ]
    )
    r_multi = asyncio.run(reg_multi.dispatch(ActionRequest(tool_id="browser.discover", arguments={}, auth=_bg_auth())))
    assert r_multi.status == "clarification_required"
    assert r_multi.error is not None and r_multi.error.code == "ambiguous_browser_window"

    # Multiple supported browsers running -> clarification_required unless specified.
    reg_two_apps, _, _ = _make_stack(
        apps=[_browser_app(_CHROME, "Google Chrome", 100), _browser_app(_BRAVE, "Brave Browser", 200)],
        windows=[
            _browser_win(_CHROME, "Google Chrome", 0, 100, "A", "1", 1),
            _browser_win(_BRAVE, "Brave Browser", 0, 200, "B", "2", 2),
        ],
    )
    r_two = asyncio.run(reg_two_apps.dispatch(ActionRequest(tool_id="browser.discover", arguments={}, auth=_bg_auth())))
    assert r_two.status == "clarification_required"
    r_pick = asyncio.run(
        reg_two_apps.dispatch(
            ActionRequest(tool_id="browser.discover", arguments={"browser_name": "Brave"}, auth=_bg_auth())
        )
    )
    # Exact display name check: "Brave" != "Brave Browser" -> honest refusal instead of loose substring match!
    assert r_pick.status == "not_available" and r_pick.error is not None and r_pick.error.code == "browser_not_found"
    r_pick_exact = asyncio.run(
        reg_two_apps.dispatch(
            ActionRequest(tool_id="browser.discover", arguments={"browser_name": "Brave Browser"}, auth=_bg_auth())
        )
    )
    assert r_pick_exact.status == "succeeded" and r_pick_exact.output["browser"]["bundle_id"] == _BRAVE


# ------------------------------------------------------------------ Page Inspection & Secure Masking


def test_page_inspection_masks_secure_fields_and_rejects_ambiguous_tabs() -> None:
    reg, _, _ = _make_stack(table_payload=_youtube_table())
    res = asyncio.run(reg.dispatch(ActionRequest(tool_id="browser.inspect_page", arguments={}, auth=_bg_auth())))
    assert res.status == "succeeded"
    els = res.output["page"]["elements"]
    pw = next(e for e in els if e["role"] == "AXSecureTextField")
    assert pw["secure"] is True
    assert "name" not in pw and "value" not in pw and "title" not in pw

    # Stale expected_table rejected.
    r_stale = asyncio.run(
        reg.dispatch(
            ActionRequest(tool_id="browser.inspect_page", arguments={"expected_table": "e999"}, auth=_bg_auth())
        )
    )
    assert r_stale.status == "refused" and r_stale.error is not None and r_stale.error.code == "element_table_stale"

    # Missing element table returns honest not_available.
    reg_empty, _, _ = _make_stack(table_payload=None)
    r_empty = asyncio.run(
        reg_empty.dispatch(ActionRequest(tool_id="browser.inspect_page", arguments={}, auth=_bg_auth()))
    )
    assert (
        r_empty.status == "not_available"
        and r_empty.error is not None
        and r_empty.error.code == "element_table_missing"
    )

    # Multiple tabs with none marked active -> clarification_required.
    store = ElementStore()
    store.put(parse_table(_youtube_table()))
    tab_runner = MockBrowserCommandRunner(
        enabled=True,
        element_store=store,
        tabs=[{"id": "t1", "title": "A"}, {"id": "t2", "title": "B"}],
    )
    reg_tabs, _, _ = _make_stack(runner=tab_runner, table_payload=_youtube_table())
    r_tabs = asyncio.run(
        reg_tabs.dispatch(ActionRequest(tool_id="browser.inspect_page", arguments={}, auth=_bg_auth()))
    )
    assert r_tabs.status == "clarification_required"
    assert r_tabs.error is not None and r_tabs.error.code == "multiple_tabs_ambiguous"


# ------------------------------------------------------------------ URL Validation


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "youtube.com",
        "javascript:alert(1)",
        "file:///etc/passwd",
        "data:text/html,<h1>hi</h1>",
        "chrome://settings",
        "mailto:user@example.com",
        "http://localhost/admin",
        "http://127.0.0.1/",
        "http://10.0.0.1/",
        "http://100.64.0.1/",
        "https://user:pass@example.com/",
        "https://xn--pple-43d.com/",
        "https://example.com:8443/",
    ],
)
def test_navigation_rejects_unsafe_or_unsupported_urls(bad_url: str) -> None:
    safe, code, _ = validate_browser_url(bad_url)
    assert safe is None and code in ("open_scheme_refused", "unsafe_url")


def test_navigation_accepts_public_http_https_and_verifies_host() -> None:
    reg, _, runner = _make_stack()
    res = asyncio.run(
        reg.dispatch(
            ActionRequest(
                tool_id="browser.navigate",
                arguments={"url": "https://www.youtube.com"},
                auth=_bg_auth(),
            )
        )
    )
    assert res.status == "succeeded"
    assert res.verification is not None and res.verification.ok is True
    assert runner.commands[0][0] == 'open "https://www.youtube.com"'

    # Host mismatch fails verification honestly (never claims success).
    bad_runner = MockBrowserCommandRunner(
        enabled=True,
        on_command=lambda cmd, _b, _w: (
            BrowserCommandOutcome(ok=True, observed={"open": "url"}, current_url="https://example.org/")
            if cmd.verb == "open"
            else None
        ),
    )
    reg_bad, _, _ = _make_stack(runner=bad_runner)
    r_bad = asyncio.run(
        reg_bad.dispatch(
            ActionRequest(
                tool_id="browser.navigate",
                arguments={"url": "https://www.youtube.com"},
                auth=_bg_auth(),
            )
        )
    )
    assert r_bad.status == "verification_failed"
    assert r_bad.error is not None and r_bad.error.code == "nav_host_mismatch"


# ------------------------------------------------------------------ Command Dispatch, Auth, Dry-Run, Cancel, Timeout


def test_command_dispatch_stale_checks_and_side_effect_approval() -> None:
    reg, _, runner = _make_stack(table_payload=_youtube_table())

    # Valid Freefall element commands parse and dispatch canonically.
    for line in (
        "click #2",
        "focus #1",
        'type #1 "AI agents"',
        'point #1 "Search"',
        "scroll 500 400 0 -3",
        "inspect 0 0 400 300",
    ):
        res = asyncio.run(
            reg.dispatch(
                ActionRequest(
                    tool_id="browser.command",
                    arguments={"command_line": line, "expected_table": "e1", "expected_frame_seq": 10},
                    auth=_bg_auth(),
                )
            )
        )
        assert res.status == "succeeded", f"{line} -> {res}"
    assert any(c[0] == "press #2" for c in runner.commands)  # Freefall normalizes click #2 -> press #2

    # Raw pixel click rejected (vision/pixels alone cannot authorize clicks here).
    r_px = asyncio.run(
        reg.dispatch(
            ActionRequest(tool_id="browser.command", arguments={"command_line": "click 100 200"}, auth=_bg_auth())
        )
    )
    assert r_px.status == "refused" and r_px.error is not None and r_px.error.code == "invalid_command"

    # Missing element #99 -> stale_target.
    r_miss = asyncio.run(
        reg.dispatch(ActionRequest(tool_id="browser.command", arguments={"command_line": "click #99"}, auth=_bg_auth()))
    )
    assert r_miss.status == "refused" and r_miss.error is not None and r_miss.error.code == "stale_target"

    # Delete Account button requires explicit approval.
    r_del = asyncio.run(
        reg.dispatch(ActionRequest(tool_id="browser.command", arguments={"command_line": "click #3"}, auth=_bg_auth()))
    )
    assert r_del.status == "refused" and r_del.error is not None and r_del.error.code == "approval_required"
    r_del_ok = asyncio.run(
        reg.dispatch(
            ActionRequest(
                tool_id="browser.command", arguments={"command_line": "click #3"}, auth=_bg_auth(approved=True)
            )
        )
    )
    assert r_del_ok.status == "succeeded"

    # Typing into AXSecureTextField requires explicit approval.
    r_pw = asyncio.run(
        reg.dispatch(
            ActionRequest(tool_id="browser.command", arguments={"command_line": 'type #4 "abc"'}, auth=_bg_auth())
        )
    )
    assert r_pw.status == "refused" and r_pw.error is not None and r_pw.error.code == "secure_field_approval_required"

    # Stale expected_table refuses before calling runner.
    count_before = len(runner.commands)
    r_stale = asyncio.run(
        reg.dispatch(
            ActionRequest(
                tool_id="browser.command",
                arguments={"command_line": "click #2", "expected_table": "e0"},
                auth=_bg_auth(),
            )
        )
    )
    assert r_stale.status == "refused" and len(runner.commands) == count_before

    # Stale PID / native ID rejected.
    r_pid = asyncio.run(
        reg.dispatch(
            ActionRequest(
                tool_id="browser.command",
                arguments={"command_line": "click #2", "expected_pid": 99999},
                auth=_bg_auth(),
            )
        )
    )
    assert r_pid.status == "refused" and r_pid.error is not None and r_pid.error.code == "stale_process_id"


def test_dry_run_guide_mode_cancellation_timeout_and_planner_bridge() -> None:
    reg, _, runner = _make_stack(table_payload=_youtube_table())
    bridge = PlannerBridge(reg)

    # Dry-run via PlannerBridge never invokes runner.
    r_dry = asyncio.run(
        bridge.execute_proposal(
            {"tool_id": "browser.navigate", "arguments": {"url": "https://www.youtube.com"}},
            auth=AuthorizationContext(mode="background", dry_run=False),
        )
    )
    assert r_dry.status == "dry_run_preview" and r_dry.dry_run is True and runner.commands == []

    # Guide mode denies mutating browser tools.
    r_guide = asyncio.run(
        reg.dispatch(
            ActionRequest(
                tool_id="browser.command",
                arguments={"command_line": "click #2"},
                auth=AuthorizationContext(mode="guide", dry_run=False, permissions=frozenset({"accessibility"})),
            )
        )
    )
    assert r_guide.status == "denied"

    # Cancellation token halts execution without calling runner.
    ct = CancellationToken()
    ct.cancel("user_interrupt")
    r_cancel = asyncio.run(
        reg.dispatch(
            ActionRequest(tool_id="browser.navigate", arguments={"url": "https://www.youtube.com"}, auth=_bg_auth()),
            token=ct,
        )
    )
    assert r_cancel.status == "cancelled" and runner.commands == []

    # Slow runner hits timeout cleanly.
    class _SlowRunner(MockBrowserCommandRunner):
        async def execute_command(self, **kwargs: Any) -> BrowserCommandOutcome:
            await asyncio.sleep(0.5)
            return await super().execute_command(**kwargs)

    reg_slow, _, _ = _make_stack(runner=_SlowRunner(enabled=True))
    r_to = asyncio.run(
        reg_slow.dispatch(
            ActionRequest(
                tool_id="browser.navigate",
                arguments={"url": "https://www.youtube.com"},
                timeout_s=0.05,
                auth=_bg_auth(),
            )
        )
    )
    assert r_to.status == "timed_out"


# ------------------------------------------------------------------ Multilingual Voice + E2E Slice


def test_multilingual_browser_voice_mappings_and_app_launch_preserved() -> None:
    p_en = map_voice_command("DROP, open YouTube and search for AI agent automation tutorials")
    assert p_en.matched is True and len(p_en.steps) == 4
    assert p_en.steps[1].tool_id == "browser.navigate"
    assert p_en.steps[1].arguments["url"] == "https://www.youtube.com"
    assert p_en.arguments["query"] == "AI agent automation tutorials"

    p_mix = map_voice_command("YouTube lo AI agent automation tutorials search cheyyi")
    assert p_mix.matched is True and len(p_mix.steps) == 4
    assert p_mix.arguments["query"] == "AI agent automation tutorials"

    p_te = map_voice_command("యూట్యూబ్ ఓపెన్ చేసి AI agents కోసం వెతుకు")
    assert p_te.matched is True and len(p_te.steps) == 4
    assert p_te.language == "mixed"
    assert p_te.arguments["query"] == "AI agents"

    p_te_pure = map_voice_command("యూట్యూబ్ ఓపెన్ చేసి వార్తలు కోసం వెతుకు")
    assert p_te_pure.matched is True and len(p_te_pure.steps) == 4
    assert p_te_pure.language == "te"
    assert p_te_pure.arguments["query"] == "వార్తలు"

    p_insp = map_voice_command("inspect this page")
    assert p_insp.matched is True and p_insp.tool_id == "browser.inspect_page"

    p_url = map_voice_command("open https://www.youtube.com in Chrome")
    assert p_url.matched is True and p_url.tool_id == "browser.navigate"
    assert p_url.arguments["browser_name"] == "Google Chrome"

    p_disc = map_voice_command("what browsers are open")
    assert p_disc.matched is True and p_disc.tool_id == "browser.discover"

    # Existing app.launch mapping stays intact!
    p_app = map_voice_command("open Chrome")
    assert p_app.matched is True and p_app.tool_id == "app.launch"


def test_end_to_end_mocked_voice_to_youtube_search_vertical_slice() -> None:
    proposal = map_voice_command("DROP, open YouTube and search for AI agent automation tutorials")
    assert proposal.matched is True

    store = ElementStore()

    def _on_cmd(cmd: Command, _b: str, _w: str) -> BrowserCommandOutcome | None:
        if cmd.verb == "open":
            store.put(parse_table(_youtube_table(table_id="e1", frame_seq=10, results=False)))
            return BrowserCommandOutcome(
                ok=True,
                observed={"open": "url"},
                current_url="https://www.youtube.com/",
                page_title="YouTube",
            )
        if cmd.verb == "el_type":
            typed = _youtube_table(table_id="e_typed", frame_seq=11, results=False)
            typed["elements"][0]["value"] = str(cmd.args.get("text") or "")
            store.put(parse_table(typed))
            return BrowserCommandOutcome(
                ok=True,
                observed={"via": "mock-freefall-client"},
                current_url="https://www.youtube.com/",
                page_title="YouTube",
            )
        if cmd.verb == "el_press" and cmd.args.get("el") == 2:
            store.put(parse_table(_youtube_table(table_id="e2", frame_seq=12, results=True)))
            return BrowserCommandOutcome(
                ok=True,
                observed={"via": "mock-freefall-client"},
                current_url="https://www.youtube.com/results?search_query=AI+agent+automation+tutorials",
                page_title="AI agent automation tutorials - YouTube",
            )
        return None

    runner = MockBrowserCommandRunner(enabled=True, element_store=store, on_command=_on_cmd)
    reg = ToolRegistry()
    register_browser_tools(
        reg,
        app_backend=MockAppBackend([_browser_app()]),
        window_backend=MockWindowAXBackend([_browser_win()]),
        element_store=store,
        command_runner=runner,
    )

    out = asyncio.run(
        execute_browser_search_slice(
            reg,
            url=proposal.arguments["url"],
            query=proposal.arguments["query"],
            element_store=store,
            auth=_bg_auth(),
        )
    )
    assert out["ok"] is True and out["stage"] == "succeeded"
    assert "results" in out["url"]
    assert out["element_count"] == 5
    assert [c[0] for c in runner.commands] == [
        'open "https://www.youtube.com"',
        'type #1 "AI agent automation tutorials"',
        "press #2",
    ]

    # Missing search box fails honestly without guessing coordinates.
    no_search_payload = {
        "table": "e1",
        "frame_seq": 1,
        "frame": [1440, 850],
        "elements": [{"n": 1, "role": "AXButton", "title": "OK", "x": 10, "y": 10, "w": 60, "h": 30}],
    }
    reg_ns, ns_store, r_ns = _make_stack(table_payload=no_search_payload)
    out_ns = asyncio.run(
        execute_browser_search_slice(
            reg_ns, url="https://www.youtube.com", query="AI", element_store=ns_store, auth=_bg_auth()
        )
    )
    assert out_ns["ok"] is False and out_ns["error_code"] == "search_box_verification_timeout"
    assert len(r_ns.commands) == 1  # only open ran; zero blind clicks or typing

    # Ambiguous search boxes fail closed with ambiguous_search_element.
    amb_payload = {
        "table": "e1",
        "frame_seq": 1,
        "frame": [1440, 850],
        "elements": [
            {"n": 1, "role": "AXSearchField", "title": "Search 1", "x": 10, "y": 10, "w": 200, "h": 30},
            {"n": 2, "role": "AXSearchField", "title": "Search 2", "x": 300, "y": 10, "w": 200, "h": 30},
        ],
    }
    amb_store = ElementStore()
    amb_runner = MockBrowserCommandRunner(
        enabled=True,
        element_store=amb_store,
        url="https://www.youtube.com",
        on_command=lambda cmd, _b, _w: (
            (amb_store.put(parse_table(amb_payload)) or None) if cmd.verb == "open" else None
        ),
    )
    reg_amb = ToolRegistry()
    register_browser_tools(
        reg_amb,
        app_backend=MockAppBackend([_browser_app()]),
        window_backend=MockWindowAXBackend([_browser_win()]),
        element_store=amb_store,
        command_runner=amb_runner,
        settle_timeout_s=0.2,
    )
    out_amb = asyncio.run(
        execute_browser_search_slice(
            reg_amb, url="https://www.youtube.com", query="AI", element_store=amb_store, auth=_bg_auth()
        )
    )
    assert out_amb["ok"] is False and out_amb["error_code"] == "ambiguous_search_element"


def test_browser_feedback_messages() -> None:
    assert "dry-run preview" in format_preview_summary("browser.inspect_page", {})
    assert "dry-run" in format_preview_summary("browser.navigate", {"url": "https://www.youtube.com"}, lang="te")
    assert "dry-run" in format_preview_summary("browser.navigate", {"url": "https://www.youtube.com"}, lang="mixed")
    for status, code, needle in (
        ("refused", "open_scheme_refused", "http/https"),
        ("refused", "unsafe_url", "http/https"),
        ("refused", "secure_field_approval_required", "password"),
        ("refused", "approval_required", "approval"),
        ("refused", "guide_mode_refused", "guide mode"),
        ("refused", "element_table_stale", "page elements changed"),
        ("clarification_required", "ambiguous_browser_window", "multiple browser windows"),
        ("clarification_required", "ambiguous_search_element", "multiple search boxes"),
        ("clarification_required", "multiple_tabs_ambiguous", "multiple browser tabs"),
    ):
        msg = format_action_feedback(
            ActionResult(
                request_id="r",
                tool_id="browser.command",
                task_id="t",
                status=status,  # type: ignore[arg-type]
                error=ActionError(code=code, message=code, phase="execution"),
            )
        )
        assert needle in msg.lower()
