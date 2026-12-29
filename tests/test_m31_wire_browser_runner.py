"""Offline M3.1 integration tests for `WireSinkBrowserCommandRunner` + `IntentRouter`.

Mocks Freefall's `Session`, WebSocket client replies (`computer.commands`),
`WireSink`, `WireGate`, `ElementStore`, and frame ring to exercise the full
10-step voice-to-YouTube-search pipeline plus all required failure modes.
Zero live browsers, websites, API calls, or macOS permissions.
"""

from __future__ import annotations

import asyncio
from collections import deque
from typing import Any

import brain_host
import pytest

from freefall.automation import (
    ActionRequest,
    AuthorizationContext,
    CancellationToken,
    ToolRegistry,
)
from freefall.automation.tools import (
    AppIdentity,
    MockAppBackend,
    MockWindowAXBackend,
    WindowInfo,
    WireSinkBrowserCommandRunner,
    execute_browser_search_slice,
    extract_url_from_element_table,
    register_browser_tools,
)
from freefall.automation.voice_map import map_voice_command
from freefall.clock import SessionClock
from freefall.commands import Command
from freefall.elements import ElementStore, parse_table
from freefall.intent_router import IntentRouter
from freefall.safety.gate import TypedLine
from freefall.types import Frame

_CHROME = "com.google.chrome"
_PID = 5151


@pytest.fixture(autouse=True)
def _pin_macos_brain_host(monkeypatch: pytest.MonkeyPatch) -> None:
    brain_host.as_brain_host(monkeypatch, "macos")


class _FakeRing:
    def __init__(self, frame: Frame | None) -> None:
        self._frame = frame

    def newest(self) -> Frame | None:
        return self._frame


class _FakeWS:
    def __init__(self) -> None:
        self.sent: list[str] = []

    async def send(self, payload: str) -> None:
        self.sent.append(payload)


class _FakeCfg:
    risk_threshold = 0.7
    risk_timeout_s = 1.0
    risk_check = "mutating"
    risk_fast_path = True


class _FakeSession:
    """Minimal faithful stand-in matching attributes consumed by `WireSink` & `WireGate`."""

    def __init__(
        self,
        *,
        mode: str = "background",
        connected: bool = True,
        target_app: str | None = "Google Chrome",
        frame: Frame | None = None,
        on_request: Any = None,
        confirm_reply: bool = False,
        frame_hold_msg: str | None = None,
    ) -> None:
        self.id = "sess_m31"
        self.cfg = _FakeCfg()
        self.clock = SessionClock()
        self.mode = mode
        self.modes = {"dry-run", "guide", "background", "drive"}
        self.consent = mode == "drive"
        self.confirmations = True
        self.platform = "macos"
        self.local = False
        self.ws = _FakeWS() if connected else None
        self.target_app = target_app
        self.ring = _FakeRing(
            frame if frame is not None else Frame(b"jpeg", 1440, 850, 1.0, seq=10, meta={"display": 0})
        )
        self.elements = ElementStore()
        self.state: dict[str, Any] = {"held": []}
        self.held: set[str] = set()
        self.typed_line = TypedLine()
        self.serial = 0
        self.cmd_id = ""
        self.sent_cmd_id = ""
        self.acted: deque[tuple[Any, ...]] = deque(maxlen=50)
        self.action_times: deque[dict[str, Any]] = deque(maxlen=50)
        self.last_scroll = None
        self.emitted: list[tuple[str, dict[str, Any]]] = []
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self._on_request = on_request
        self._confirm_reply = confirm_reply
        self._frame_hold_msg = frame_hold_msg

    async def emit(self, kind: str, **data: Any) -> None:
        self.emitted.append((kind, data))

    async def label(self, text: str) -> None:
        self.emitted.append(("label", {"text": text}))

    def validate_mode(self, mode: str) -> None:
        if mode not in self.modes:
            raise ValueError("mode unavailable on this client")
        if mode == "drive" and not self.consent:
            raise ValueError("drive requires explicit app consent")

    def scripted_ok(self, mode: str) -> bool:
        return mode == "dry-run"

    def frame_hold(self, _frame: Frame) -> str | None:
        return self._frame_hold_msg

    def held_message(self) -> str:
        return self._frame_hold_msg or "frame held"

    async def request(self, key: str, kind: str, timeout: float, **data: Any) -> Any:
        self.requests.append((kind, data))
        if kind == "confirm.request":
            return self._confirm_reply
        if self._on_request is not None:
            return await self._on_request(key, kind, timeout, data)
        return {"ok": True, "at": 1.1, "observed": {"via": "mock-wire"}}


def _youtube_table(
    *, table_id: str = "e1", frame_seq: int = 10, url: str = "https://www.youtube.com/", results: bool = False
) -> dict[str, Any]:
    els: list[dict[str, Any]] = [
        {
            "n": 1,
            "role": "AXTextField",
            "title": "Address and search bar",
            "value": url,
            "x": 150,
            "y": 40,
            "w": 800,
            "h": 30,
        },
        {
            "n": 2,
            "role": "AXSearchField",
            "title": "Search",
            "placeholder": "Search",
            "x": 400,
            "y": 110,
            "w": 500,
            "h": 40,
        },
        {"n": 3, "role": "AXButton", "title": "Search", "x": 910, "y": 110, "w": 60, "h": 40},
        {
            "n": 4,
            "role": "AXSecureTextField",
            "title": "Password",
            "value": "secret-pw",
            "x": 400,
            "y": 240,
            "w": 280,
            "h": 34,
        },
    ]
    if results:
        els.append(
            {"n": 5, "role": "AXLink", "title": "AI Agent Automation Tutorials", "x": 200, "y": 300, "w": 600, "h": 44}
        )
    return {"table": table_id, "frame_seq": frame_seq, "frame": [1440, 850], "elements": els}


def _browser_app(pid: int = _PID) -> AppIdentity:
    return AppIdentity(
        bundle_id=_CHROME, display_name="Google Chrome", pid=pid, running=True, active=True, activation_policy="regular"
    )


def _browser_win(idx: int = 0, pid: int = _PID, native_id: str = "7001") -> WindowInfo:
    return WindowInfo(
        window_id=f"{_CHROME}:{pid}:{idx}",
        bundle_id=_CHROME,
        app_name="Google Chrome",
        title="YouTube",
        x=0,
        y=33,
        width=1440,
        height=850,
        pid=pid,
        ax_role="AXWindow",
        ax_subrole="AXStandardWindow",
        surface_category="standard_window",
        native_window_id=native_id,
        cg_window_id=int(native_id),
        identity_source="cg_window_id_correlated",
        identity_confidence="high",
    )


def _bg_auth(*, approved: bool = False) -> AuthorizationContext:
    return AuthorizationContext(
        mode="background",
        dry_run=False,
        approved_by_user=approved,
        permissions=frozenset({"accessibility"}),
    )


# ------------------------------------------------------------------ IntentRouter gap fix


@pytest.mark.parametrize(
    ("text", "expected_cat", "expected_visual"),
    [
        ("inspect this page", "conversation", True),
        ("inspect current page", "conversation", True),
        ("show what's on this page", "conversation", True),
        ("ee page inspect cheyyi", "conversation", True),
        ("ఈ పేజీలో ఏం ఉంది", "conversation", True),
        ("inspect this page and click Save", "desktop_action", False),
        ("open Chrome", "desktop_action", False),
        ("open Brave", "desktop_action", False),
        ("DROP, open YouTube and search for AI agent automation tutorials", "desktop_action", False),
    ],
)
def test_intent_router_inspect_page_and_existing_browser_actions(
    text: str, expected_cat: str, expected_visual: bool
) -> None:
    d = asyncio.run(IntentRouter().route(text))
    assert d.category == expected_cat, f"{text!r} -> {d.category} ({d.routing_reason})"
    assert d.visual_query is expected_visual


def test_runner_disabled_by_default_and_url_readback_honest() -> None:
    sess = _FakeSession()
    runner = WireSinkBrowserCommandRunner(sess)
    assert runner.enabled is False
    out = asyncio.run(
        runner.execute_command(
            command=Command("open", {"text": "https://www.youtube.com"}, 'open "https://www.youtube.com"', 0),
            bundle_id=_CHROME,
            window_id=f"{_CHROME}:{_PID}:0",
            pid=_PID,
            mode="background",
            confirmed=False,
            cancel=CancellationToken(),
        )
    )
    assert out.ok is False and out.error == "browser_runner_disabled"
    assert sess.requests == []

    # Without an AX address bar, URL readback MUST be empty (never fabricated).
    assert extract_url_from_element_table(None) == ""
    no_addr = parse_table(
        {
            "table": "e1",
            "frame_seq": 1,
            "frame": [1440, 850],
            "elements": [{"n": 1, "role": "AXButton", "title": "OK", "x": 10, "y": 10, "w": 60, "h": 30}],
        }
    )
    assert extract_url_from_element_table(no_addr) == ""
    # With a valid AX address bar value, extracts the real URL.
    with_addr = parse_table(_youtube_table(url="https://www.youtube.com/results?search_query=ai"))
    assert extract_url_from_element_table(with_addr) == "https://www.youtube.com/results?search_query=ai"
    # Password field is never read as a URL even if labeled "URL".
    pw_fake = parse_table(
        {
            "table": "e1",
            "frame_seq": 1,
            "frame": [1440, 850],
            "elements": [
                {
                    "n": 1,
                    "role": "AXSecureTextField",
                    "title": "URL",
                    "value": "https://evil.example",
                    "x": 10,
                    "y": 10,
                    "w": 100,
                    "h": 30,
                }
            ],
        }
    )
    assert extract_url_from_element_table(pw_fake) == ""


# ------------------------------------------------------------------ Full 10-step mocked E2E flow


def test_full_10_step_mocked_session_wiresink_wiregate_youtube_search() -> None:
    query_text = "DROP, open YouTube and search for AI agent automation tutorials."
    # 1. Intent interpretation + voice proposal.
    decision = asyncio.run(IntentRouter().route(query_text))
    assert decision.category == "desktop_action"
    proposal = map_voice_command(query_text)
    assert proposal.matched is True and proposal.arguments["query"] == "AI agent automation tutorials"

    dispatched_lines: list[str] = []

    async def _on_req(_key: str, kind: str, _timeout: float, data: dict[str, Any]) -> dict[str, Any]:
        assert kind == "computer.commands"
        item = data["cmds"][0]
        line = item["line"]
        dispatched_lines.append(line)
        if line.startswith("open "):
            sess.elements.put(parse_table(_youtube_table(table_id="e1", frame_seq=10, url="https://www.youtube.com/")))
            sess.state["page_title"] = "YouTube"
            return {"ok": True, "at": 1.1, "observed": {"open": "url"}}
        if line.startswith("type "):
            typed = _youtube_table(table_id="e_typed", frame_seq=11, url="https://www.youtube.com/")
            typed["elements"][1]["value"] = "AI agent automation tutorials"
            sess.elements.put(parse_table(typed))
            return {"ok": True, "at": 1.2, "observed": {"via": "ax-insert"}}
        if line == "press #3":
            sess.elements.put(
                parse_table(
                    _youtube_table(
                        table_id="e2",
                        frame_seq=12,
                        url="https://www.youtube.com/results?search_query=AI+agent+automation+tutorials",
                        results=True,
                    )
                )
            )
            sess.state["page_title"] = "AI agent automation tutorials - YouTube"
            return {"ok": True, "at": 1.3, "observed": {"via": "ax-press"}}
        return {"ok": True, "at": 1.2, "observed": {"via": "ax-insert"}}

    sess = _FakeSession(on_request=_on_req)
    runner = WireSinkBrowserCommandRunner(sess, enabled=True)
    reg = ToolRegistry()
    register_browser_tools(
        reg,
        app_backend=MockAppBackend([_browser_app()]),
        window_backend=MockWindowAXBackend([_browser_win()]),
        element_store=sess.elements,
        command_runner=runner,
    )

    out = asyncio.run(
        execute_browser_search_slice(
            reg,
            url=proposal.arguments["url"],
            query=proposal.arguments["query"],
            element_store=sess.elements,
            auth=_bg_auth(),
        )
    )
    assert out["ok"] is True and out["stage"] == "succeeded"
    assert "results" in out["url"]
    assert out["title"] == "AI agent automation tutorials - YouTube"
    assert out["element_count"] == 5
    assert dispatched_lines == [
        'open "https://www.youtube.com"',
        'type #2 "AI agent automation tutorials"',
        "press #3",
    ]
    assert any(kind == "computer.safety.started" for kind, _ in sess.emitted)
    assert any(kind == "computer.safety.finished" for kind, _ in sess.emitted)


# ------------------------------------------------------------------ Failure-mode matrix


def test_wire_runner_failure_modes() -> None:
    # Wire disconnected.
    s_disc = _FakeSession(connected=False)
    r_disc = WireSinkBrowserCommandRunner(s_disc, enabled=True)
    reg_disc = ToolRegistry()
    register_browser_tools(
        reg_disc,
        app_backend=MockAppBackend([_browser_app()]),
        window_backend=MockWindowAXBackend([_browser_win()]),
        element_store=s_disc.elements,
        command_runner=r_disc,
    )
    res_disc = asyncio.run(
        reg_disc.dispatch(
            ActionRequest(tool_id="browser.navigate", arguments={"url": "https://www.youtube.com"}, auth=_bg_auth())
        )
    )
    assert res_disc.ok is False and res_disc.error is not None and res_disc.error.code == "wire_disconnected"

    # Wire timeout (Session.request returns None -> WireSink returns "no acknowledgement" -> "wire_timeout").
    async def _timeout_req(_k: str, _kind: str, _t: float, _d: dict[str, Any]) -> None:
        return None

    s_to = _FakeSession(on_request=_timeout_req)
    reg_to = ToolRegistry()
    register_browser_tools(
        reg_to,
        app_backend=MockAppBackend([_browser_app()]),
        window_backend=MockWindowAXBackend([_browser_win()]),
        element_store=s_to.elements,
        command_runner=WireSinkBrowserCommandRunner(s_to, enabled=True),
    )
    res_to = asyncio.run(
        reg_to.dispatch(
            ActionRequest(tool_id="browser.navigate", arguments={"url": "https://www.youtube.com"}, auth=_bg_auth())
        )
    )
    assert res_to.ok is False and res_to.error is not None and res_to.error.code == "wire_timeout"

    # Authorization refusal from WireGate (user declined confirm.request on risky command).
    s_deny = _FakeSession(confirm_reply=False)
    s_deny.elements.put(
        parse_table(
            {
                "table": "e1",
                "frame_seq": 10,
                "frame": [1440, 850],
                "elements": [{"n": 1, "role": "AXButton", "title": "Delete", "x": 10, "y": 10, "w": 80, "h": 30}],
            }
        )
    )
    reg_deny = ToolRegistry()
    register_browser_tools(
        reg_deny,
        app_backend=MockAppBackend([_browser_app()]),
        window_backend=MockWindowAXBackend([_browser_win()]),
        element_store=s_deny.elements,
        command_runner=WireSinkBrowserCommandRunner(s_deny, enabled=True),
    )
    res_deny = asyncio.run(
        reg_deny.dispatch(
            ActionRequest(
                tool_id="browser.command", arguments={"command_line": "click #1"}, auth=_bg_auth(approved=True)
            )
        )
    )
    assert res_deny.ok is False and res_deny.error is not None and res_deny.error.code == "wire_gate_denied"

    # Failed navigation verification when client acks open ok=True WITHOUT real URL readback!
    s_nourl = _FakeSession()
    reg_nourl = ToolRegistry()
    register_browser_tools(
        reg_nourl,
        app_backend=MockAppBackend([_browser_app()]),
        window_backend=MockWindowAXBackend([_browser_win()]),
        element_store=s_nourl.elements,
        command_runner=WireSinkBrowserCommandRunner(s_nourl, enabled=True),
        settle_timeout_s=0.1,
    )
    res_nourl = asyncio.run(
        reg_nourl.dispatch(
            ActionRequest(tool_id="browser.navigate", arguments={"url": "https://www.youtube.com"}, auth=_bg_auth())
        )
    )
    assert res_nourl.status == "verification_failed"
    assert res_nourl.error is not None and res_nourl.error.code == "nav_verification_timeout"

    # Failed result verification (search button pressed, URL stayed on homepage instead of /results).
    async def _stay_home(_k: str, _kind: str, _t: float, data: dict[str, Any]) -> dict[str, Any]:
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            s_fail.elements.put(
                parse_table(_youtube_table(table_id="e1", frame_seq=11, url="https://www.youtube.com/"))
            )
        elif line.startswith("type "):
            typed = _youtube_table(table_id="e_typed", frame_seq=12, url="https://www.youtube.com/")
            typed["elements"][1]["value"] = "AI"
            s_fail.elements.put(parse_table(typed))
        return {"ok": True, "at": 1.1, "observed": {"open": "url"}}

    s_fail = _FakeSession(on_request=_stay_home)
    reg_fail = ToolRegistry()
    register_browser_tools(
        reg_fail,
        app_backend=MockAppBackend([_browser_app()]),
        window_backend=MockWindowAXBackend([_browser_win()]),
        element_store=s_fail.elements,
        command_runner=WireSinkBrowserCommandRunner(s_fail, enabled=True),
        settle_timeout_s=0.1,
    )
    out_fail = asyncio.run(
        execute_browser_search_slice(
            reg_fail,
            url="https://www.youtube.com",
            query="AI",
            element_store=s_fail.elements,
            auth=_bg_auth(),
        )
    )
    assert (
        out_fail["ok"] is False
        and out_fail["stage"] == "submit_search"
        and out_fail["error_code"] == "search_verification_timeout"
    )

    # Off-target session binding refuses acting on a different browser.
    s_other = _FakeSession(target_app="Safari")
    r_other = WireSinkBrowserCommandRunner(s_other, enabled=True)
    out_other = asyncio.run(
        r_other.execute_command(
            command=Command("open", {"text": "https://www.youtube.com"}, 'open "https://www.youtube.com"', 0),
            bundle_id=_CHROME,
            window_id=f"{_CHROME}:{_PID}:0",
            pid=_PID,
            mode="background",
            confirmed=False,
            cancel=CancellationToken(),
        )
    )
    assert out_other.ok is False and out_other.error.startswith("off_target_app")

    # Cancellation, no browser, ambiguous windows, stale window identity, stale element table, password field.
    s_ok = _FakeSession()
    s_ok.elements.put(parse_table(_youtube_table()))
    reg_none = ToolRegistry()
    register_browser_tools(
        reg_none,
        app_backend=MockAppBackend([]),
        window_backend=MockWindowAXBackend([]),
        element_store=s_ok.elements,
        command_runner=WireSinkBrowserCommandRunner(s_ok, enabled=True),
    )
    assert (
        asyncio.run(
            reg_none.dispatch(ActionRequest(tool_id="browser.discover", arguments={}, auth=_bg_auth()))
        ).error.code
        == "browser_not_found"
    )  # type: ignore[union-attr]

    reg_amb = ToolRegistry()
    register_browser_tools(
        reg_amb,
        app_backend=MockAppBackend([_browser_app()]),
        window_backend=MockWindowAXBackend([_browser_win(0, _PID, "1"), _browser_win(1, _PID, "2")]),
        element_store=s_ok.elements,
        command_runner=WireSinkBrowserCommandRunner(s_ok, enabled=True),
    )
    assert (
        asyncio.run(reg_amb.dispatch(ActionRequest(tool_id="browser.discover", arguments={}, auth=_bg_auth()))).status
        == "clarification_required"
    )

    reg_ok = ToolRegistry()
    register_browser_tools(
        reg_ok,
        app_backend=MockAppBackend([_browser_app()]),
        window_backend=MockWindowAXBackend([_browser_win()]),
        element_store=s_ok.elements,
        command_runner=WireSinkBrowserCommandRunner(s_ok, enabled=True),
    )
    assert (
        asyncio.run(
            reg_ok.dispatch(
                ActionRequest(
                    tool_id="browser.command",
                    arguments={"command_line": "click #2", "expected_native_id": "9999"},
                    auth=_bg_auth(),
                )
            )
        ).error.code
        == "native_window_id_mismatch"
    )  # type: ignore[union-attr]
    assert (
        asyncio.run(
            reg_ok.dispatch(
                ActionRequest(tool_id="browser.command", arguments={"command_line": 'type #4 "pw"'}, auth=_bg_auth())
            )
        ).error.code
        == "secure_field_approval_required"
    )  # type: ignore[union-attr]
    assert (
        asyncio.run(
            reg_ok.dispatch(
                ActionRequest(
                    tool_id="browser.command",
                    arguments={"command_line": "click #2", "expected_table": "e0"},
                    auth=_bg_auth(),
                )
            )
        ).error.code
        == "stale_target"
    )  # type: ignore[union-attr]
    ct = CancellationToken()
    ct.cancel("stop")
    assert (
        asyncio.run(
            reg_ok.dispatch(
                ActionRequest(
                    tool_id="browser.navigate", arguments={"url": "https://www.youtube.com"}, auth=_bg_auth()
                ),
                token=ct,
            )
        ).status
        == "cancelled"
    )
