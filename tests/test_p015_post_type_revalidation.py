"""Offline P0.1.5 regression tests: post-typing fresh AX target revalidation.

Covers all 12 required behaviors:
1. Typing triggers an AX table replacement with autocomplete suggestions.
2. Pre-typing table/button/frame references are never reused.
3. Fresh search field and button are reacquired cleanly.
4. Query is never typed a second time.
5. Refreshed search field must still contain the requested query.
6. Keyboard `press return` is allowed strictly when `focused=True`.
7. Fresh search button is preferred when present.
8. Autocomplete menu/popover/query suggestions are never accidentally selected.
9. Wrong target identity (PID / native window ID / host) is rejected.
10. Cancellation and session disconnect terminate the post-typing wait immediately.
11. Search submission occurs at most once.
12. Fresh `/results` verification with matching query and elements remains mandatory.
"""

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


def _brave_app(pid: int = _PID) -> AppIdentity:
    return AppIdentity(_BRAVE, "Brave Browser", pid=pid, running=True, active=True, activation_policy="regular")


def _brave_win(pid: int = _PID, native_id: str = "141") -> WindowInfo:
    return WindowInfo(
        f"{_BRAVE}:{pid}:1",
        _BRAVE,
        "Brave Browser",
        "YouTube - Brave",
        137,
        88,
        1200,
        796,
        pid=pid,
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
    *,
    url: str = "https://www.youtube.com/",
    elements: list[dict[str, Any]],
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
    return {"table": table_id, "frame_seq": frame_seq, "frame": [1200, 796], "elements": [addr, *elements]}


def _pre_type_table(table_id: str = "e1", frame_seq: int = 11) -> dict[str, Any]:
    return _table(
        table_id,
        frame_seq,
        elements=[
            {
                "n": 2,
                "role": "AXComboBox",
                "placeholder": "Search",
                "enabled": True,
                "x": 300,
                "y": 90,
                "w": 360,
                "h": 34,
            },
            {"n": 3, "role": "AXButton", "title": "Search", "x": 670, "y": 90, "w": 60, "h": 34},
        ],
    )


class _FakeWireSession:
    def __init__(self, on_request: Any = None) -> None:
        self.id = "s_p015_test"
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
            return bool(getattr(self, "_confirm_reply", False))
        if kind == "computer.commands":
            self.commands_sent.append(dict(data["cmds"][0]))
        if self._on_request is not None:
            return await self._on_request(key, kind, timeout, **data)
        return {"ok": True, "at": 1.1, "observed": {"open": "url"}}


def _build(
    *,
    on_request: Any,
    settle_timeout_s: float = 0.5,
) -> tuple[_FakeWireSession, ToolRegistry, MockAppBackend, MockWindowAXBackend, WireSinkBrowserCommandRunner]:
    sess = _FakeWireSession(on_request=on_request)
    sess.ring.push(Frame(b"jpeg", 1200, 796, 1.0, seq=10, meta={"display": 1}), seq=10)
    sess.elements.put(parse_table(_table("e0", 10, url="", elements=[])))
    app_b = MockAppBackend([_brave_app()])
    win_b = MockWindowAXBackend([_brave_win()])
    runner = WireSinkBrowserCommandRunner(sess, enabled=True)
    reg = ToolRegistry()
    register_browser_tools(
        reg,
        app_backend=app_b,
        window_backend=win_b,
        element_store=sess.elements,
        command_runner=runner,
        settle_timeout_s=settle_timeout_s,
    )
    return sess, reg, app_b, win_b, runner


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


def _push(sess: _FakeWireSession, payload: dict[str, Any]) -> None:
    seq = int(payload["frame_seq"])
    sess.ring.push(Frame(b"jpeg", 1200, 796, 1.0 + seq * 0.01, seq=seq, meta={"display": 1}), seq=seq)
    sess.elements.put(parse_table(payload))


def test_1_2_3_4_7_8_autocomplete_renumbers_elements_reacquires_fresh_button_once() -> None:
    """After typing, autocomplete opens in `menu` layer and renumbers Search button #3 -> #7."""
    box: dict[str, _FakeWireSession] = {}

    async def _on_req(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess = box["s"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(sess, _pre_type_table("e1", 11))
            return {"ok": True, "at": 1.1, "observed": {"open": "url"}}
        if line.startswith("type "):
            # Simulate YouTube autocomplete opening: new table ID, renumbered search button (#7),
            # and suggestion buttons/links inside `menu` / containing query text.
            async def _autocomplete() -> None:
                await asyncio.sleep(0.03)
                _push(
                    sess,
                    _table(
                        "e_auto",
                        12,
                        elements=[
                            {
                                "n": 4,
                                "role": "AXComboBox",
                                "placeholder": "Search",
                                "value": _QUERY,
                                "enabled": True,
                                "x": 300,
                                "y": 90,
                                "w": 360,
                                "h": 34,
                            },
                            {
                                "n": 5,
                                "role": "AXButton",
                                "title": f"Search {_QUERY} for beginners",
                                "layer": "menu",
                                "x": 300,
                                "y": 130,
                                "w": 360,
                                "h": 30,
                            },
                            {
                                "n": 6,
                                "role": "AXLink",
                                "title": f"Search {_QUERY} crash course",
                                "x": 300,
                                "y": 165,
                                "w": 360,
                                "h": 30,
                            },
                            {"n": 7, "role": "AXButton", "title": "Search", "x": 670, "y": 90, "w": 60, "h": 34},
                        ],
                    ),
                )

            asyncio.create_task(_autocomplete())
            return {"ok": True, "at": 1.2, "observed": {"via": "ax-insert"}}
        if line == "press #7":

            async def _results() -> None:
                await asyncio.sleep(0.03)
                _push(
                    sess,
                    _table(
                        "e_res",
                        13,
                        url="https://www.youtube.com/results?search_query=AI+agent+automation+tutorials",
                        elements=[
                            {
                                "n": 8,
                                "role": "AXLink",
                                "title": "AI Agent Automation Tutorial",
                                "x": 200,
                                "y": 240,
                                "w": 420,
                                "h": 36,
                            }
                        ],
                    ),
                )

            asyncio.create_task(_results())
            return {"ok": True, "at": 1.3, "observed": {"via": "ax-press"}}
        return {"ok": True, "at": 1.4}

    sess, reg, _, _, _ = _build(on_request=_on_req)
    box["s"] = sess
    out = _run(reg, sess)
    assert out["ok"] is True and out["stage"] == "succeeded"
    lines = [c["line"] for c in sess.commands_sent]
    assert lines == ['open "https://www.youtube.com"', f'type #2 "{_QUERY}"', "press #7"]
    # Old button #3 was never reused, suggestions #5/#6 were never clicked, query typed once.
    assert sess.commands_sent[2]["element"]["table"] == "e_auto"
    assert sess.commands_sent[2]["element"]["n"] == 7
    assert sum(1 for ln in lines if ln.startswith("type ")) == 1
    assert sum(1 for ln in lines if ln.startswith("press ")) == 1
    assert sess.status == "Listening"


def test_5_query_mismatch_after_typing_rejects_without_submit_or_retype() -> None:
    box: dict[str, _FakeWireSession] = {}

    async def _on_req(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess = box["s"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(sess, _pre_type_table("e1", 11))
        elif line.startswith("type "):
            _push(
                sess,
                _table(
                    "e_wrong",
                    12,
                    elements=[
                        {
                            "n": 2,
                            "role": "AXComboBox",
                            "placeholder": "Search",
                            "value": "something else",
                            "x": 300,
                            "y": 90,
                            "w": 360,
                            "h": 34,
                        },
                        {"n": 3, "role": "AXButton", "title": "Search", "x": 670, "y": 90, "w": 60, "h": 34},
                    ],
                ),
            )
        return {"ok": True, "at": 1.1}

    sess, reg, _, _, _ = _build(on_request=_on_req)
    box["s"] = sess
    out = _run(reg, sess)
    assert out["ok"] is False and out["stage"] == "submit_search" and out["error_code"] == "search_query_mismatch"
    assert [c["line"] for c in sess.commands_sent] == ['open "https://www.youtube.com"', f'type #2 "{_QUERY}"']


def test_6_return_fallback_requires_verified_focus_and_succeeds_when_focused() -> None:
    box: dict[str, _FakeWireSession] = {}

    async def _on_req(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess = box["s"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(sess, _pre_type_table("e1", 11))
        elif line.startswith("type "):
            _push(
                sess,
                _table(
                    "e_focused",
                    12,
                    elements=[
                        {
                            "n": 2,
                            "role": "AXComboBox",
                            "placeholder": "Search",
                            "value": _QUERY,
                            "focused": True,
                            "x": 300,
                            "y": 90,
                            "w": 360,
                            "h": 34,
                        }
                    ],
                ),
            )
        elif line == "press return":
            _push(
                sess,
                _table(
                    "e_res",
                    13,
                    url="https://www.youtube.com/results?search_query=AI+agent+automation+tutorials",
                    elements=[{"n": 9, "role": "AXLink", "title": "Result 1", "x": 200, "y": 240, "w": 300, "h": 30}],
                ),
            )
        return {"ok": True, "at": 1.1}

    sess, reg, _, _, _ = _build(on_request=_on_req)
    box["s"] = sess
    # Without user confirmation, WireGate still refuses `press return` (unknown focus on wire).
    out_denied = _run(reg, sess)
    assert out_denied["ok"] is False and out_denied["stage"] == "submit_search"
    assert out_denied["error_code"] == "wire_gate_denied"

    # With confirmation, `press return` succeeds strictly against fresh `e_focused` table.
    sess2, reg2, _, _, _ = _build(on_request=_on_req)
    sess2._confirm_reply = True  # type: ignore[attr-defined]
    box["s"] = sess2
    out = _run(reg2, sess2)
    assert out["ok"] is True and out["stage"] == "succeeded"
    assert [c["line"] for c in sess2.commands_sent] == [
        'open "https://www.youtube.com"',
        f'type #2 "{_QUERY}"',
        "press return",
    ]


def test_6b_no_button_without_verified_focus_fails_closed() -> None:
    box: dict[str, _FakeWireSession] = {}

    async def _on_req(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess = box["s"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(sess, _pre_type_table("e1", 11))
        elif line.startswith("type "):
            # Search field has matching query, NO button, and NO `focused=True` evidence.
            _push(
                sess,
                _table(
                    "e_unfocused",
                    12,
                    elements=[
                        {
                            "n": 2,
                            "role": "AXComboBox",
                            "placeholder": "Search",
                            "value": _QUERY,
                            "x": 300,
                            "y": 90,
                            "w": 360,
                            "h": 34,
                        }
                    ],
                ),
            )
        return {"ok": True, "at": 1.1}

    sess, reg, _, _, _ = _build(on_request=_on_req)
    box["s"] = sess
    out = _run(reg, sess)
    assert out["ok"] is False and out["stage"] == "submit_search" and out["error_code"] == "search_focus_unverified"
    assert [c["line"] for c in sess.commands_sent] == ['open "https://www.youtube.com"', f'type #2 "{_QUERY}"']


def test_search_disappeared_or_became_ambiguous_after_typing_fails_closed() -> None:
    for mode, expected_code in (("gone", "search_box_not_found"), ("amb", "ambiguous_search_element")):
        box: dict[str, _FakeWireSession] = {}

        async def _on_req(
            _k: str, _kind: str, _t: float, m: str = mode, b: dict[str, _FakeWireSession] = box, **data: Any
        ) -> dict[str, Any]:
            sess = b["s"]
            line = data["cmds"][0]["line"]
            if line.startswith("open "):
                _push(sess, _pre_type_table("e1", 11))
            elif line.startswith("type "):
                els: list[dict[str, Any]] = []
                if m == "amb":
                    els = [
                        {
                            "n": 2,
                            "role": "AXComboBox",
                            "placeholder": "Search",
                            "value": _QUERY,
                            "x": 300,
                            "y": 90,
                            "w": 360,
                            "h": 34,
                        },
                        {
                            "n": 3,
                            "role": "AXComboBox",
                            "placeholder": "Search",
                            "value": _QUERY,
                            "x": 300,
                            "y": 140,
                            "w": 360,
                            "h": 34,
                        },
                    ]
                _push(sess, _table(f"e_{m}", 12, elements=els))
            return {"ok": True, "at": 1.1}

        sess, reg, _, _, _ = _build(on_request=_on_req)
        box["s"] = sess
        out = _run(reg, sess)
        assert out["ok"] is False and out["stage"] == "submit_search" and out["error_code"] == expected_code
        assert len(sess.commands_sent) == 2


def test_9_wrong_target_identity_after_typing_rejected() -> None:
    box: dict[str, Any] = {}

    async def _on_req(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess: _FakeWireSession = box["s"]
        win_b: MockWindowAXBackend = box["win_b"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(sess, _pre_type_table("e1", 11))
        elif line.startswith("type "):
            # Swap native window ID before post-typing table arrives.
            win_b.add(_brave_win(native_id="999"))
            _push(
                sess,
                _table(
                    "e_typed",
                    12,
                    elements=[
                        {
                            "n": 2,
                            "role": "AXComboBox",
                            "placeholder": "Search",
                            "value": _QUERY,
                            "x": 300,
                            "y": 90,
                            "w": 360,
                            "h": 34,
                        },
                        {"n": 3, "role": "AXButton", "title": "Search", "x": 670, "y": 90, "w": 60, "h": 34},
                    ],
                ),
            )
        return {"ok": True, "at": 1.1}

    sess, reg, _, win_b, _ = _build(on_request=_on_req)
    box["s"] = sess
    box["win_b"] = win_b
    out = _run(reg, sess)
    assert out["ok"] is False and out["stage"] == "submit_search"
    assert out["error_code"] in ("duplicate_native_window_id", "native_window_id_mismatch")
    assert len(sess.commands_sent) == 2


def test_10_disconnect_and_cancel_stop_post_type_wait_immediately() -> None:
    # Disconnect while waiting for post-typing snapshot.
    box: dict[str, Any] = {}

    async def _on_req_disc(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess: _FakeWireSession = box["s"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(sess, _pre_type_table("e1", 11))
        elif line.startswith("type "):

            async def _drop() -> None:
                await asyncio.sleep(0.03)
                sess.ws = None
                sess.elements.wake()

            asyncio.create_task(_drop())
        return {"ok": True, "at": 1.1}

    sess, reg, _, _, _ = _build(on_request=_on_req_disc, settle_timeout_s=2.0)
    box["s"] = sess
    out = _run(reg, sess)
    assert out["ok"] is False and out["stage"] == "submit_search" and out["error_code"] == "wire_disconnected"
    assert len(sess.commands_sent) == 2

    # Cancel while waiting for post-typing snapshot.
    ct = CancellationToken()
    box2: dict[str, Any] = {}

    async def _on_req_cancel(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess2: _FakeWireSession = box2["s"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(sess2, _pre_type_table("e1", 11))
        elif line.startswith("type "):

            async def _cancel() -> None:
                await asyncio.sleep(0.03)
                ct.cancel()

            asyncio.create_task(_cancel())
        return {"ok": True, "at": 1.1}

    sess2, reg2, _, _, _ = _build(on_request=_on_req_cancel, settle_timeout_s=2.0)
    box2["s"] = sess2
    with pytest.raises(CancellationError):
        _run(reg2, sess2, cancel=ct)
    assert len(sess2.commands_sent) == 2


def test_11_12_stale_post_typing_frame_times_out_and_results_must_be_fresh() -> None:
    box: dict[str, _FakeWireSession] = {}

    async def _on_req(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess = box["s"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(sess, _pre_type_table("e1", 11))
        elif line.startswith("type "):
            # Same frame_seq=11 -> must NOT be accepted as fresh post-typing state.
            sess.elements.put(
                parse_table(
                    _table(
                        "e_same_seq",
                        11,
                        elements=[
                            {
                                "n": 2,
                                "role": "AXComboBox",
                                "placeholder": "Search",
                                "value": _QUERY,
                                "x": 300,
                                "y": 90,
                                "w": 360,
                                "h": 34,
                            },
                            {"n": 3, "role": "AXButton", "title": "Search", "x": 670, "y": 90, "w": 60, "h": 34},
                        ],
                    )
                )
            )
        return {"ok": True, "at": 1.1}

    sess, reg, _, _, _ = _build(on_request=_on_req, settle_timeout_s=0.18)
    box["s"] = sess
    out = _run(reg, sess)
    assert (
        out["ok"] is False and out["stage"] == "submit_search" and out["error_code"] == "post_type_verification_timeout"
    )
    assert [c["line"] for c in sess.commands_sent] == ['open "https://www.youtube.com"', f'type #2 "{_QUERY}"']


def test_ambiguous_extra_search_button_without_focus_fails_closed() -> None:
    box: dict[str, _FakeWireSession] = {}

    async def _on_req(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess = box["s"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(sess, _pre_type_table("e1", 11))
        elif line.startswith("type "):
            _push(
                sess,
                _table(
                    "e_dup_btn",
                    12,
                    elements=[
                        {
                            "n": 2,
                            "role": "AXComboBox",
                            "placeholder": "Search",
                            "value": _QUERY,
                            "x": 300,
                            "y": 90,
                            "w": 360,
                            "h": 34,
                        },
                        {"n": 3, "role": "AXButton", "title": "Search", "x": 670, "y": 90, "w": 60, "h": 34},
                        {"n": 4, "role": "AXButton", "title": "Search", "x": 680, "y": 90, "w": 60, "h": 34},
                    ],
                ),
            )
        return {"ok": True, "at": 1.1}

    sess, reg, _, _, _ = _build(on_request=_on_req)
    box["s"] = sess
    out = _run(reg, sess)
    assert out["ok"] is False and out["stage"] == "submit_search" and out["error_code"] == "ambiguous_search_button"
    assert len(sess.commands_sent) == 2
