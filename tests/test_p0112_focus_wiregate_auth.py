"""Offline P0.1.12 regression tests: focus-aware WireGate authorization & explicit confirmation.

Covers all 16 required invariants:
1. Fresh focused non-secure element recognized as a known target (never "unknown").
2. Focus evidence verified against the exact current ElementTable.
3. Stale focus table / sequence rejected (`untrusted_focus`).
4. `focused=False` rejected.
5. Missing/unknown focus rejected.
6. Secure elements rejected.
7. Wrong element ID rejected.
8. Wrong browser/window identity rejected.
9. Known focused target STILL requires explicit user confirmation (never auto-approved).
10. `confirm.request` summary clearly identifies the search action.
11. User approval permits exactly one `ax_only` `AXConfirmAction`.
12. User rejection causes zero submission dispatch.
13. Confirmation timeout (`None`) causes zero submission dispatch.
14. Lost/raising confirmation response fails closed with zero dispatch.
15. AX-only execution never falls back to synthetic events.
16. Fresh `/results` verification remains mandatory.
"""

from __future__ import annotations

import asyncio
from collections import deque
from typing import Any

import brain_host
import pytest

from freefall.automation import ToolRegistry
from freefall.automation.contracts import AuthorizationContext, CancellationToken
from freefall.automation.tools import AppIdentity, MockAppBackend, MockWindowAXBackend, WindowInfo
from freefall.automation.tools.browser import execute_browser_search_slice, register_browser_tools
from freefall.automation.tools.browser_wire import WireSinkBrowserCommandRunner
from freefall.capture.ring import FrameRing
from freefall.clock import SessionClock
from freefall.commands import Command
from freefall.config import Config
from freefall.elements import ElementStore, parse_table
from freefall.safety.gate import TypedLine
from freefall.types import Frame

_BRAVE = "com.brave.Browser"
_PID = 964
_QUERY = "AI agent automation tutorials"


@pytest.fixture(autouse=True)
def _pin_macos_host(monkeypatch: pytest.MonkeyPatch) -> None:
    brain_host.as_brain_host(monkeypatch, "macos")


def _brave_app() -> AppIdentity:
    return AppIdentity(_BRAVE, "Brave Browser", pid=_PID, running=True, active=True, activation_policy="regular")


def _brave_win(native_id: str = "141") -> WindowInfo:
    return WindowInfo(
        f"{_BRAVE}:{_PID}:1",
        _BRAVE,
        "Brave Browser",
        "YouTube - Brave",
        0,
        0,
        1400,
        900,
        pid=_PID,
        ax_role="AXWindow",
        ax_subrole="AXStandardWindow",
        surface_category="standard_window",
        native_window_id=native_id,
        cg_window_id=int(native_id) if native_id.isdigit() else None,
        identity_source="cg_window_id_correlated",
        identity_confidence="high",
    )


def _bg_auth() -> AuthorizationContext:
    return AuthorizationContext(mode="background", dry_run=False, permissions=frozenset({"accessibility"}))


def _table(
    table_id: str,
    frame_seq: int,
    elements: list[dict[str, Any]],
    *,
    url: str = "https://www.youtube.com/",
) -> dict[str, Any]:
    addr = {
        "n": 1,
        "role": "AXTextField",
        "title": "Address and search bar",
        "value": url,
        "x": 80,
        "y": 40,
        "w": 600,
        "h": 28,
    }
    return {"table": table_id, "frame_seq": frame_seq, "frame": [1400, 900], "elements": [addr, *elements]}


def _search_el(*, n: int = 2, value: str = _QUERY, focused: Any = True, role: str = "AXComboBox") -> dict[str, Any]:
    el: dict[str, Any] = {
        "n": n,
        "role": role,
        "placeholder": "Search",
        "value": value,
        "enabled": True,
        "x": 300,
        "y": 90,
        "w": 360,
        "h": 34,
    }
    if focused is not None:
        el["focused"] = focused
    return el


class _FakeWireSession:
    def __init__(self, *, on_request: Any = None, confirm_reply: Any = False, confirm_raises: bool = False) -> None:
        self.id = "s_p0112_test"
        self.cfg = Config(free_tier_only=True, provider="gemini:gemini-3.5-flash-lite", decider="local")
        self.ws: object | None = object()
        self.local = False
        self.mode = "background"
        self.modes = {"dry-run", "background"}
        self.consent = False
        self.platform = "macos"
        self.target_app = "Brave Browser"
        self.capture_mode = "app"
        self.confirmations = True
        self.clock = SessionClock()
        self.ring = FrameRing()
        self.elements = ElementStore()
        self.state: dict[str, Any] = {"held": []}
        self.held: set[str] = set()
        self.typed_line = TypedLine()
        self.serial = 0
        self.cmd_id = ""
        self.sent_cmd_id = ""
        self.status = "Listening"
        self.acted: deque[tuple[Any, ...]] = deque(maxlen=50)
        self.action_times: deque[dict[str, Any]] = deque(maxlen=50)
        self.last_scroll = None
        self.commands_sent: list[dict[str, Any]] = []
        self.confirm_requests: list[dict[str, Any]] = []
        self._on_request = on_request
        self._confirm_reply = confirm_reply
        self._confirm_raises = confirm_raises

    def validate_mode(self, mode: str) -> None:
        if mode not in self.modes:
            raise ValueError("mode unavailable")

    def frame_hold(self, _frame: Any = None) -> None:
        return None

    def scripted_ok(self, mode: str) -> bool:
        return mode == "dry-run"

    def held_message(self) -> str:
        return "frame held"

    async def emit(self, _kind: str, **_data: Any) -> None:
        return None

    async def label(self, value: str) -> None:
        self.status = value

    async def request(self, key: str, kind: str, timeout: float, **data: Any) -> Any:
        if kind == "confirm.request":
            self.confirm_requests.append(dict(data))
            if self._confirm_raises:
                raise RuntimeError("confirm response lost")
            return self._confirm_reply
        if kind == "computer.commands":
            self.commands_sent.append(dict(data["cmds"][0]))
        if self._on_request is not None:
            return await self._on_request(key, kind, timeout, **data)
        return {"ok": True, "at": 1.1, "observed": {"open": "url"}}


def _push(sess: _FakeWireSession, payload: dict[str, Any]) -> None:
    seq = int(payload["frame_seq"])
    sess.ring.push(Frame(b"jpeg", 1400, 900, 1.0 + seq * 0.01, seq=seq, meta={"display": 1}), seq=seq)
    sess.elements.put(parse_table(payload))


def _build(
    on_request: Any,
    *,
    confirm_reply: Any = False,
    confirm_raises: bool = False,
    settle_timeout_s: float = 0.6,
) -> tuple[_FakeWireSession, ToolRegistry, WireSinkBrowserCommandRunner, MockWindowAXBackend]:
    sess = _FakeWireSession(on_request=on_request, confirm_reply=confirm_reply, confirm_raises=confirm_raises)
    _push(sess, _table("e0", 10, [], url=""))
    win_b = MockWindowAXBackend([_brave_win()])
    runner = WireSinkBrowserCommandRunner(sess, enabled=True)
    reg = ToolRegistry()
    register_browser_tools(
        reg,
        app_backend=MockAppBackend([_brave_app()]),
        window_backend=win_b,
        element_store=sess.elements,
        command_runner=runner,
        settle_timeout_s=settle_timeout_s,
        quiet_settle_s=0.05,
    )
    return sess, reg, runner, win_b


def _run_search(reg: ToolRegistry, sess: _FakeWireSession) -> dict[str, Any]:
    return asyncio.run(
        execute_browser_search_slice(
            reg,
            url="https://www.youtube.com",
            query=_QUERY,
            element_store=sess.elements,
            auth=_bg_auth(),
            bundle_id=_BRAVE,
        )
    )


def _direct_return_cmd(**overrides: Any) -> Command:
    args: dict[str, Any] = {
        "keys": ["return"],
        "ax_only": True,
        "focus_table": "e_post",
        "focus_frame_seq": 12,
        "focus_element_id": 2,
        "focus_query": _QUERY,
        "confirm_summary": f"Submit the YouTube search for {_QUERY}?",
    }
    args.update(overrides)
    return Command("press", args, "press return")


def test_1_2_9_10_11_16_known_focused_target_asks_clearly_and_executes_once() -> None:
    box: dict[str, _FakeWireSession] = {}

    async def _on_req(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess = box["s"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(sess, _table("e1", 11, [_search_el(value="", focused=True)]))
        elif line.startswith("type "):
            _push(sess, _table("e_post", 12, [_search_el(value=_QUERY, focused=True)]))
        elif line == "press return":
            _push(
                sess,
                _table(
                    "e_res",
                    13,
                    [{"n": 9, "role": "AXLink", "title": "Result", "x": 200, "y": 240, "w": 300, "h": 30}],
                    url="https://www.youtube.com/results?search_query=AI+agent+automation+tutorials",
                ),
            )
            return {"ok": True, "at": 1.3, "observed": {"via": "ax-confirm"}}
        return {"ok": True, "at": 1.1}

    sess, reg, _, _ = _build(_on_req, confirm_reply=True)
    box["s"] = sess
    out = _run_search(reg, sess)
    assert out["ok"] is True and out["stage"] == "succeeded"
    assert len(sess.confirm_requests) == 1
    summary = str(sess.confirm_requests[0]["summary"])
    assert summary.startswith(f"Submit the YouTube search for {_QUERY}?")
    assert 'combobox "Search"' in summary
    assert "unknown" not in summary.lower()
    assert [c["line"] for c in sess.commands_sent] == [
        'open "https://www.youtube.com"',
        f'type #2 "{_QUERY}"',
        "press return",
    ]
    assert sess.commands_sent[2].get("ax_only") is True
    assert out["diagnostics"]["execution_via"] == "ax-confirm"
    assert out["diagnostics"]["result_verification_status"] == "results_verified"


@pytest.mark.parametrize(
    "confirm_reply,confirm_raises,expected_reason",
    [
        (False, False, 'the focused element is combobox "Search", where Return may send (not confirmed)'),
        (None, False, 'the focused element is combobox "Search", where Return may send (not confirmed)'),
        (False, True, 'the focused element is combobox "Search", where Return may send (not confirmed)'),
    ],
)
def test_12_13_14_reject_timeout_and_lost_confirm_cause_zero_dispatch(
    confirm_reply: Any, confirm_raises: bool, expected_reason: str
) -> None:
    box: dict[str, _FakeWireSession] = {}

    async def _on_req(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess = box["s"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(sess, _table("e1", 11, [_search_el(value="", focused=True)]))
        elif line.startswith("type "):
            _push(sess, _table("e_post", 12, [_search_el(value=_QUERY, focused=True)]))
        return {"ok": True, "at": 1.1}

    sess, reg, _, _ = _build(_on_req, confirm_reply=confirm_reply, confirm_raises=confirm_raises)
    box["s"] = sess
    out = _run_search(reg, sess)
    assert out["ok"] is False and out["stage"] == "submit_search" and out["error_code"] == "wire_gate_denied"
    assert len(sess.confirm_requests) == 1
    assert out["steps"][-1]["message"] == f"wire_gate_denied: {expected_reason}"
    assert "unknown" not in out["steps"][-1]["message"].lower()
    # Zero press return dispatched!
    assert [c["line"] for c in sess.commands_sent] == ['open "https://www.youtube.com"', f'type #2 "{_QUERY}"']


@pytest.mark.parametrize(
    "table_el,overrides,want_err",
    [
        (_search_el(focused=False), {}, "untrusted_focus"),
        (_search_el(focused=None), {}, "untrusted_focus"),
        (_search_el(role="AXSecureTextField", focused=True), {}, "untrusted_focus"),
        (_search_el(focused=True), {"focus_table": "e_stale"}, "untrusted_focus"),
        (_search_el(focused=True), {"focus_frame_seq": 99}, "untrusted_focus"),
        (_search_el(focused=True), {"focus_element_id": 7}, "untrusted_focus"),
        (_search_el(value="other", focused=True), {}, "untrusted_focus"),
        (_search_el(focused=True), {"ax_only": False}, "untrusted_focus"),
    ],
)
def test_3_4_5_6_7_untrusted_focus_metadata_fails_closed_before_gate(
    table_el: dict[str, Any], overrides: dict[str, Any], want_err: str
) -> None:
    sess, _, runner, _ = _build(None, confirm_reply=True)
    _push(sess, _table("e_post", 12, [table_el]))
    out = asyncio.run(
        runner.execute_command(
            command=_direct_return_cmd(**overrides),
            bundle_id=_BRAVE,
            window_id=f"{_BRAVE}:{_PID}:1",
            pid=_PID,
            mode="background",
            confirmed=False,
            cancel=CancellationToken(),
        )
    )
    assert out.ok is False and out.error.startswith(want_err)
    assert sess.confirm_requests == []
    assert sess.commands_sent == []


def test_8_wrong_browser_identity_rejected_and_confirm_stays_mandatory_even_when_confirmations_off() -> None:
    sess, _, runner, _ = _build(None, confirm_reply=False)
    sess.confirmations = False
    _push(sess, _table("e_post", 12, [_search_el(focused=True)]))

    # Wrong browser bundle rejected before WireGate.
    bad_b = asyncio.run(
        runner.execute_command(
            command=_direct_return_cmd(),
            bundle_id="com.google.chrome",
            window_id=f"com.google.chrome:{_PID}:1",
            pid=_PID,
            mode="background",
            confirmed=False,
            cancel=CancellationToken(),
        )
    )
    assert bad_b.ok is False and bad_b.error.startswith("off_target_app")
    assert sess.confirm_requests == []

    # Even with confirmations=False, `force=True` keeps explicit confirmation mandatory.
    need_c = asyncio.run(
        runner.execute_command(
            command=_direct_return_cmd(),
            bundle_id=_BRAVE,
            window_id=f"{_BRAVE}:{_PID}:1",
            pid=_PID,
            mode="background",
            confirmed=False,
            cancel=CancellationToken(),
        )
    )
    assert need_c.ok is False and "wire_gate_denied" in need_c.error
    assert len(sess.confirm_requests) == 1
    assert sess.commands_sent == []


def test_15_ax_only_confirm_failure_never_falls_back_to_synthetic_events() -> None:
    box: dict[str, _FakeWireSession] = {}

    async def _on_req(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess = box["s"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(sess, _table("e1", 11, [_search_el(value="", focused=True)]))
        elif line.startswith("type "):
            _push(sess, _table("e_post", 12, [_search_el(value=_QUERY, focused=True)]))
        elif line == "press return":
            return {"ok": False, "error": "ax_confirm_failed"}
        return {"ok": True, "at": 1.1}

    sess, reg, _, _ = _build(_on_req, confirm_reply=True)
    box["s"] = sess
    out = _run_search(reg, sess)
    assert out["ok"] is False and out["error_code"] == "ax_confirm_failed"
    assert len(sess.confirm_requests) == 1
    assert len(sess.commands_sent) == 3
    assert sess.commands_sent[2].get("ax_only") is True
