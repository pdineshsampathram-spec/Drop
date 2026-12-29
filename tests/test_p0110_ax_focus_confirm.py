"""Offline P0.1.10 regression tests: AXFocused transport, AXConfirm-only, and zero PID fallback."""

from __future__ import annotations

import asyncio
from collections import deque
from typing import Any

import brain_host
import pytest

from freefall.automation import CancellationToken, ToolRegistry
from freefall.automation.contracts import AuthorizationContext, CancellationError
from freefall.automation.tools import AppIdentity, MockAppBackend, MockWindowAXBackend, WindowInfo
from freefall.automation.tools.browser import execute_browser_search_slice, register_browser_tools
from freefall.automation.tools.browser_wire import WireSinkBrowserCommandRunner
from freefall.capture.ring import FrameRing
from freefall.clock import SessionClock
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


def _search_el(*, value: str = _QUERY, focused: Any = None, omit_focus: bool = False) -> dict[str, Any]:
    el: dict[str, Any] = {
        "n": 2,
        "role": "AXComboBox",
        "placeholder": "Search",
        "value": value,
        "enabled": True,
        "x": 300,
        "y": 90,
        "w": 360,
        "h": 34,
    }
    if not omit_focus:
        el["focused"] = focused
    return el


def _search_btn() -> dict[str, Any]:
    return {"n": 3, "role": "AXButton", "title": "Search", "x": 664, "y": 90, "w": 60, "h": 34}


class _FakeWireSession:
    def __init__(self, on_request: Any = None, *, confirm_reply: bool = False) -> None:
        self.id = "s_p0110_test"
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
        self._on_request = on_request
        self._confirm_reply = confirm_reply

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
    confirm_reply: bool = False,
    settle_timeout_s: float = 0.8,
    quiet_settle_s: float = 0.06,
) -> tuple[_FakeWireSession, ToolRegistry, MockWindowAXBackend]:
    sess = _FakeWireSession(on_request=on_request, confirm_reply=confirm_reply)
    _push(sess, _table("e0", 10, [], url=""))
    win_b = MockWindowAXBackend([_brave_win()])
    reg = ToolRegistry()
    register_browser_tools(
        reg,
        app_backend=MockAppBackend([_brave_app()]),
        window_backend=win_b,
        element_store=sess.elements,
        command_runner=WireSinkBrowserCommandRunner(sess, enabled=True),
        settle_timeout_s=settle_timeout_s,
        quiet_settle_s=quiet_settle_s,
    )
    return sess, reg, win_b


def _run(reg: ToolRegistry, sess: _FakeWireSession, cancel: CancellationToken | None = None) -> dict[str, Any]:
    return asyncio.run(
        execute_browser_search_slice(
            reg,
            url="https://www.youtube.com",
            query=_QUERY,
            element_store=sess.elements,
            auth=_bg_auth(),
            bundle_id=_BRAVE,
            cancel=cancel,
        )
    )


def test_parse_table_focus_privacy_and_tristate() -> None:
    t = parse_table(
        _table(
            "t_focus",
            12,
            [
                _search_el(focused=True),
                {
                    "n": 3,
                    "role": "AXTextField",
                    "title": "Other",
                    "focused": False,
                    "x": 100,
                    "y": 200,
                    "w": 200,
                    "h": 30,
                },
                {"n": 4, "role": "AXTextField", "title": "Unknown", "x": 100, "y": 250, "w": 200, "h": 30},
                {
                    "n": 5,
                    "role": "AXTextField",
                    "title": "Bad",
                    "focused": "yes",
                    "x": 100,
                    "y": 300,
                    "w": 200,
                    "h": 30,
                },
                {
                    "n": 6,
                    "role": "AXSecureTextField",
                    "title": "Password",
                    "value": "topsecret",
                    "focused": True,
                    "x": 100,
                    "y": 350,
                    "w": 200,
                    "h": 30,
                },
            ],
        )
    )
    assert t.elements[2]["focused"] is True
    assert t.elements[3]["focused"] is False
    assert "focused" not in t.elements[4]
    assert "focused" not in t.elements[5]
    assert "focused" not in t.elements[6]
    assert "value" not in t.elements[6]


def test_focused_true_prefers_ax_confirm_only_and_enforces_wiregate() -> None:
    box: dict[str, _FakeWireSession] = {}

    async def _on_req(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess = box["s"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(sess, _table("e1", 11, [_search_el(value="", focused=True), _search_btn()]))
        elif line.startswith("type "):
            _push(sess, _table("e_post", 12, [_search_el(value=_QUERY, focused=True), _search_btn()]))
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

    # Unconfirmed WireGate must still refuse `press return`.
    sess_d, reg_d, _ = _build(_on_req, confirm_reply=False)
    box["s"] = sess_d
    out_d = _run(reg_d, sess_d)
    assert out_d["ok"] is False and out_d["error_code"] == "wire_gate_denied"
    assert out_d["diagnostics"]["submit_method"] == "ax_confirm"
    assert out_d["diagnostics"]["native_ax_action"] == "AXConfirm"
    assert out_d["diagnostics"]["focused_verified"] is True
    assert out_d["diagnostics"]["focus_frame_seq"] == 12
    assert len(sess_d.commands_sent) == 2

    # Confirmed WireGate dispatches `press return` with `ax_only=True` and reports `ax-confirm`.
    sess_ok, reg_ok, _ = _build(_on_req, confirm_reply=True)
    box["s"] = sess_ok
    out_ok = _run(reg_ok, sess_ok)
    assert out_ok["ok"] is True and out_ok["stage"] == "succeeded"
    assert [c["line"] for c in sess_ok.commands_sent] == [
        'open "https://www.youtube.com"',
        f'type #2 "{_QUERY}"',
        "press return",
    ]
    assert sess_ok.commands_sent[2].get("ax_only") is True
    d = out_ok["diagnostics"]
    assert d["submit_method"] == "ax_confirm"
    assert d["native_ax_action"] == "AXConfirm"
    assert d["execution_via"] == "ax-confirm"
    assert d["focused_verified"] is True
    assert d["focus_frame_seq"] == 12
    assert d["pre_submit_content_seq"] == 12
    assert d["post_submit_content_seq"] == 13
    assert d["submit_acknowledged"] is True
    assert d["result_verification_status"] == "results_verified"


def test_unsupported_ax_confirm_fails_closed_without_button_or_pid_fallback() -> None:
    box: dict[str, _FakeWireSession] = {}

    async def _on_req(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess = box["s"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(sess, _table("e1", 11, [_search_el(value="", focused=True), _search_btn()]))
        elif line.startswith("type "):
            _push(sess, _table("e_post", 12, [_search_el(value=_QUERY, focused=True), _search_btn()]))
        elif line == "press return":
            return {"ok": False, "error": "ax_confirm_failed"}
        return {"ok": True, "at": 1.1}

    sess, reg, _ = _build(_on_req, confirm_reply=True)
    box["s"] = sess
    out = _run(reg, sess)
    assert out["ok"] is False and out["error_code"] == "ax_confirm_failed"
    assert out["diagnostics"]["submit_acknowledged"] is False
    # Zero retry, zero sequential press #3 fallback, zero retyping.
    assert [c["line"] for c in sess.commands_sent] == [
        'open "https://www.youtube.com"',
        f'type #2 "{_QUERY}"',
        "press return",
    ]
    assert sess.commands_sent[2].get("ax_only") is True


def test_focused_false_missing_and_stale_focus_rejected_without_button() -> None:
    for case_name, post_el in (
        ("false", _search_el(value=_QUERY, focused=False)),
        ("missing", _search_el(value=_QUERY, omit_focus=True)),
    ):
        box: dict[str, _FakeWireSession] = {}

        async def _on_req(
            _k: str,
            _kind: str,
            _t: float,
            el: dict[str, Any] = post_el,
            b: dict[str, _FakeWireSession] = box,
            cname: str = case_name,
            **data: Any,
        ) -> dict[str, Any]:
            sess = b["s"]
            line = data["cmds"][0]["line"]
            if line.startswith("open "):
                # Even though pre-typing table had focused=True, fresh post-typing table lost it!
                _push(sess, _table("e1", 11, [_search_el(value="", focused=True)]))
            elif line.startswith("type "):
                _push(sess, _table(f"e_{cname}", 12, [el]))
            return {"ok": True, "at": 1.1}

        sess, reg, _ = _build(_on_req, confirm_reply=True)
        box["s"] = sess
        out = _run(reg, sess)
        assert out["ok"] is False and out["error_code"] == "search_focus_unverified"
        assert len(sess.commands_sent) == 2


def test_button_fallback_sets_ax_only_and_fails_closed_on_ax_focus_failed() -> None:
    box: dict[str, _FakeWireSession] = {}

    async def _on_req(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess = box["s"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(sess, _table("e1", 11, [_search_el(value="", focused=False), _search_btn()]))
        elif line.startswith("type "):
            _push(sess, _table("e_post", 12, [_search_el(value=_QUERY, focused=False), _search_btn()]))
        elif line == "press #3":
            return {"ok": False, "error": "ax_focus_failed"}
        return {"ok": True, "at": 1.1}

    sess, reg, _ = _build(_on_req)
    box["s"] = sess
    out = _run(reg, sess)
    assert out["ok"] is False and out["error_code"] == "ax_focus_failed"
    assert out["diagnostics"]["submit_method"] == "ax_press"
    assert out["diagnostics"]["native_ax_action"] == "AXPress"
    assert out["diagnostics"]["focused_verified"] is False
    assert out["diagnostics"]["focus_frame_seq"] is None
    assert sess.commands_sent[2].get("ax_only") is True
    assert len(sess.commands_sent) == 3


def test_identity_mismatch_query_mismatch_cancel_and_disconnect() -> None:
    # Wrong native window identity.
    box1: dict[str, Any] = {}

    async def _swap_win(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess: _FakeWireSession = box1["s"]
        win_b: MockWindowAXBackend = box1["w"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(sess, _table("e1", 11, [_search_el(value="", focused=True)]))
        elif line.startswith("type "):
            win_b.add(_brave_win(native_id="999"))
            _push(sess, _table("e_post", 12, [_search_el(value=_QUERY, focused=True)]))
        return {"ok": True, "at": 1.1}

    s1, r1, w1 = _build(_swap_win, confirm_reply=True)
    box1["s"], box1["w"] = s1, w1
    o1 = _run(r1, s1)
    assert o1["ok"] is False and o1["error_code"] in ("duplicate_native_window_id", "native_window_id_mismatch")

    # Wrong query value.
    box2: dict[str, Any] = {}

    async def _wrong_val(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess: _FakeWireSession = box2["s"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(sess, _table("e1", 11, [_search_el(value="", focused=True)]))
        elif line.startswith("type "):
            _push(sess, _table("e_post", 12, [_search_el(value="other query", focused=True)]))
        return {"ok": True, "at": 1.1}

    s2, r2, _ = _build(_wrong_val, confirm_reply=True)
    box2["s"] = s2
    o2 = _run(r2, s2)
    assert o2["ok"] is False and o2["error_code"] == "search_query_mismatch"

    # Cancel and disconnect.
    ct = CancellationToken()
    box3: dict[str, Any] = {}

    async def _cancel(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess: _FakeWireSession = box3["s"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(sess, _table("e1", 11, [_search_el(value="", focused=True)]))
        elif line.startswith("type "):

            async def _do_cancel() -> None:
                await asyncio.sleep(0.02)
                ct.cancel()

            asyncio.create_task(_do_cancel())
        return {"ok": True, "at": 1.1}

    s3, r3, _ = _build(_cancel, confirm_reply=True)
    box3["s"] = s3
    with pytest.raises(CancellationError):
        _run(r3, s3, cancel=ct)

    box4: dict[str, Any] = {}

    async def _disc(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess: _FakeWireSession = box4["s"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(sess, _table("e1", 11, [_search_el(value="", focused=True)]))
        elif line.startswith("type "):
            sess.ws = None
            sess.elements.wake()
        return {"ok": True, "at": 1.1}

    s4, r4, _ = _build(_disc, confirm_reply=True)
    box4["s"] = s4
    o4 = _run(r4, s4)
    assert o4["ok"] is False and o4["error_code"] == "wire_disconnected"
