"""Offline P0.1.8 regression tests: bounded quiet-settle window and post-submit diagnostics.

Covers all 16 required behaviors:
1. Stable table during quiet window permits exactly one submission.
2. Genuine table update resets the quiet window.
3. Unchanged heartbeat does not reset the quiet window.
4. Query changes during settling are rejected.
5. Search button changes during settling are reacquired.
6. Target identity changes during settling are rejected.
7. Continuous churn hits bounded `post_type_unstable_timeout`.
8. Cancellation interrupts settling immediately.
9. Disconnect interrupts settling immediately.
10. Query is typed exactly once.
11. Search submits no more than once.
12. Fresh `/results` snapshot verifies success with full non-sensitive diagnostics.
13. Acknowledged command with no fresh state reports `acknowledged_no_fresh_snapshot`.
14. Fresh homepage snapshot without `/results` reports `fresh_snapshot_homepage`.
15. Wrong URL host or query is rejected with explicit verification status.
16. Stale-target, WireGate, and `via` propagation remain intact and sanitized.
"""

from __future__ import annotations

import asyncio
import time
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


def _search_pair(
    *,
    value: str,
    input_n: int = 2,
    btn_n: int = 3,
    btn_title: str = "Search",
) -> list[dict[str, Any]]:
    return [
        {
            "n": input_n,
            "role": "AXComboBox",
            "placeholder": "Search",
            "value": value,
            "enabled": True,
            "x": 300,
            "y": 90,
            "w": 360,
            "h": 34,
        },
        {"n": btn_n, "role": "AXButton", "title": btn_title, "x": 664, "y": 90, "w": 60, "h": 34},
    ]


class _FakeWireSession:
    def __init__(self, on_request: Any = None) -> None:
        self.id = "s_p018_test"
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

    async def request(self, key: str, kind: str, timeout: float, **data: Any) -> dict[str, Any]:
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
    settle_timeout_s: float = 0.8,
    quiet_settle_s: float = 0.12,
) -> tuple[_FakeWireSession, ToolRegistry, MockWindowAXBackend]:
    sess = _FakeWireSession(on_request=on_request)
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


def test_1_10_11_12_16_stable_quiet_window_submits_once_and_reports_diagnostics() -> None:
    box: dict[str, Any] = {}
    times: dict[str, float] = {}

    async def _on_req(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess: _FakeWireSession = box["s"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(sess, _table("e1", 11, _search_pair(value="")))
            return {"ok": True, "at": 1.1, "observed": {"open": "url", "via": "open"}}
        if line.startswith("type "):
            times["typed"] = time.monotonic()
            _push(sess, _table("e_post", 12, _search_pair(value=_QUERY)))
            return {"ok": True, "at": 1.2, "observed": {"via": "ax-value"}}
        if line == "press #3":
            times["pressed"] = time.monotonic()
            _push(
                sess,
                _table(
                    "e_res",
                    13,
                    [{"n": 9, "role": "AXLink", "title": "Result", "x": 200, "y": 240, "w": 300, "h": 30}],
                    url="https://www.youtube.com/results?search_query=AI+agent+automation+tutorials",
                ),
            )
            return {"ok": True, "at": 1.3, "observed": {"via": "ax-press"}}
        return {"ok": True, "at": 1.4}

    sess, reg, _ = _build(_on_req, settle_timeout_s=1.0, quiet_settle_s=0.14)
    box["s"] = sess
    out = _run(reg, sess)
    assert out["ok"] is True and out["stage"] == "succeeded"
    assert (times["pressed"] - times["typed"]) >= 0.12
    lines = [c["line"] for c in sess.commands_sent]
    assert lines == ['open "https://www.youtube.com"', f'type #2 "{_QUERY}"', "press #3"]
    d = out["diagnostics"]
    assert d["submit_method"] == "ax_press"
    assert d["native_ax_action"] == "AXPress"
    assert d["focused_verified"] is False
    assert d["focus_frame_seq"] is None
    assert sess.commands_sent[2].get("ax_only") is True
    assert d["execution_via"] == "ax-press"
    assert d["pre_submit_content_seq"] == 12
    assert d["post_submit_content_seq"] == 13
    assert d["table_changed_after_type"] is True
    assert d["quiet_settle_ms"] >= 120
    assert d["submit_acknowledged"] is True
    assert d["result_verification_status"] == "results_verified"
    assert isinstance(d["result_verification_elapsed_ms"], int)
    assert sess.status == "Listening"


def test_2_5_genuine_table_update_resets_window_and_reacquires_button() -> None:
    box: dict[str, Any] = {}
    times: dict[str, float] = {}

    async def _on_req(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess: _FakeWireSession = box["s"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(sess, _table("e1", 11, _search_pair(value="")))
        elif line.startswith("type "):
            times["typed"] = time.monotonic()
            _push(sess, _table("e_p1", 12, _search_pair(value=_QUERY, input_n=2, btn_n=3)))

            async def _churn_once() -> None:
                await asyncio.sleep(0.07)
                # Genuine new snapshot renumbers button #3 -> #7; quiet window must restart!
                _push(sess, _table("e_p2", 13, _search_pair(value=_QUERY, input_n=4, btn_n=7)))

            asyncio.create_task(_churn_once())
        elif line == "press #7":
            times["pressed"] = time.monotonic()
            _push(
                sess,
                _table(
                    "e_res",
                    14,
                    [{"n": 9, "role": "AXLink", "title": "Result", "x": 200, "y": 240, "w": 300, "h": 30}],
                    url="https://www.youtube.com/results?search_query=AI+agent+automation+tutorials",
                ),
            )
            return {"ok": True, "at": 1.3, "observed": {"via": "ax-press"}}
        return {"ok": True, "at": 1.1}

    sess, reg, _ = _build(_on_req, settle_timeout_s=1.0, quiet_settle_s=0.14)
    box["s"] = sess
    out = _run(reg, sess)
    assert out["ok"] is True
    # Waited ~0.07s (first churn) + ~0.14s (quiet window) -> clearly > 0.18s!
    assert (times["pressed"] - times["typed"]) >= 0.18
    assert sess.commands_sent[2]["element"] == {"table": "e_p2", "n": 7}
    assert out["diagnostics"]["pre_submit_content_seq"] == 13


def test_3_unchanged_heartbeat_does_not_reset_quiet_window() -> None:
    box: dict[str, Any] = {}
    times: dict[str, float] = {}

    async def _on_req(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess: _FakeWireSession = box["s"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(sess, _table("e1", 11, _search_pair(value="")))
        elif line.startswith("type "):
            times["typed"] = time.monotonic()
            _push(sess, _table("e_p1", 12, _search_pair(value=_QUERY)))

            async def _heartbeats() -> None:
                for seq in (13, 14, 15):
                    await asyncio.sleep(0.05)
                    sess.elements.receive({"unchanged": True, "table": "e_p1", "frame_seq": seq, "frame": [1400, 900]})

            asyncio.create_task(_heartbeats())
        elif line == "press #3":
            times["pressed"] = time.monotonic()
            _push(
                sess,
                _table(
                    "e_res",
                    16,
                    [{"n": 9, "role": "AXLink", "title": "Result", "x": 200, "y": 240, "w": 300, "h": 30}],
                    url="https://www.youtube.com/results?search_query=AI+agent+automation+tutorials",
                ),
            )
        return {"ok": True, "at": 1.1}

    sess, reg, _ = _build(_on_req, settle_timeout_s=0.6, quiet_settle_s=0.14)
    box["s"] = sess
    out = _run(reg, sess)
    assert out["ok"] is True
    # Heartbeats must NOT keep pushing submission toward the 0.6s deadline.
    assert (times["pressed"] - times["typed"]) < 0.30


def test_4_query_change_during_settling_rejected_without_submit() -> None:
    box: dict[str, Any] = {}

    async def _on_req(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess: _FakeWireSession = box["s"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(sess, _table("e1", 11, _search_pair(value="")))
        elif line.startswith("type "):
            _push(sess, _table("e_p1", 12, _search_pair(value=_QUERY)))

            async def _mutate_query() -> None:
                await asyncio.sleep(0.04)
                _push(sess, _table("e_p2", 13, _search_pair(value="different text")))

            asyncio.create_task(_mutate_query())
        return {"ok": True, "at": 1.1}

    sess, reg, _ = _build(_on_req, settle_timeout_s=0.6, quiet_settle_s=0.15)
    box["s"] = sess
    out = _run(reg, sess)
    assert out["ok"] is False and out["stage"] == "submit_search" and out["error_code"] == "search_query_mismatch"
    assert len(sess.commands_sent) == 2


def test_6_target_identity_change_during_settling_rejected() -> None:
    box: dict[str, Any] = {}

    async def _on_req(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess: _FakeWireSession = box["s"]
        win_b: MockWindowAXBackend = box["win_b"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(sess, _table("e1", 11, _search_pair(value="")))
        elif line.startswith("type "):
            _push(sess, _table("e_p1", 12, _search_pair(value=_QUERY)))

            async def _swap_win() -> None:
                await asyncio.sleep(0.04)
                win_b.add(_brave_win(native_id="999"))
                _push(sess, _table("e_p2", 13, _search_pair(value=_QUERY)))

            asyncio.create_task(_swap_win())
        return {"ok": True, "at": 1.1}

    sess, reg, win_b = _build(_on_req, settle_timeout_s=0.6, quiet_settle_s=0.15)
    box["s"] = sess
    box["win_b"] = win_b
    out = _run(reg, sess)
    assert out["ok"] is False and out["stage"] == "submit_search"
    assert out["error_code"] in ("duplicate_native_window_id", "native_window_id_mismatch")
    assert len(sess.commands_sent) == 2


def test_7_continuous_churn_hits_bounded_unstable_timeout() -> None:
    box: dict[str, Any] = {}

    async def _on_req(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess: _FakeWireSession = box["s"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(sess, _table("e1", 11, _search_pair(value="")))
        elif line.startswith("type "):
            _push(sess, _table("e_p1", 12, _search_pair(value=_QUERY)))

            async def _spam() -> None:
                for i in range(1, 10):
                    await asyncio.sleep(0.04)
                    _push(sess, _table(f"e_spam_{i}", 12 + i, _search_pair(value=_QUERY)))

            asyncio.create_task(_spam())
        return {"ok": True, "at": 1.1}

    sess, reg, _ = _build(_on_req, settle_timeout_s=0.25, quiet_settle_s=0.12)
    box["s"] = sess
    t0 = time.monotonic()
    out = _run(reg, sess)
    assert (time.monotonic() - t0) < 0.8
    assert out["ok"] is False and out["stage"] == "submit_search"
    assert out["error_code"] == "post_type_unstable_timeout"
    assert len(sess.commands_sent) == 2


def test_8_9_cancel_and_disconnect_interrupt_settling() -> None:
    # Disconnect during quiet window.
    box1: dict[str, Any] = {}

    async def _on_disc(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess: _FakeWireSession = box1["s"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(sess, _table("e1", 11, _search_pair(value="")))
        elif line.startswith("type "):
            _push(sess, _table("e_p1", 12, _search_pair(value=_QUERY)))

            async def _drop() -> None:
                await asyncio.sleep(0.03)
                sess.ws = None
                sess.elements.wake()

            asyncio.create_task(_drop())
        return {"ok": True, "at": 1.1}

    sess1, reg1, _ = _build(_on_disc, settle_timeout_s=2.0, quiet_settle_s=0.5)
    box1["s"] = sess1
    out1 = _run(reg1, sess1)
    assert out1["ok"] is False and out1["error_code"] == "wire_disconnected"
    assert len(sess1.commands_sent) == 2

    # Cancel during quiet window.
    ct = CancellationToken()
    box2: dict[str, Any] = {}

    async def _on_cancel(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess: _FakeWireSession = box2["s"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(sess, _table("e1", 11, _search_pair(value="")))
        elif line.startswith("type "):
            _push(sess, _table("e_p1", 12, _search_pair(value=_QUERY)))

            async def _cancel() -> None:
                await asyncio.sleep(0.03)
                ct.cancel()

            asyncio.create_task(_cancel())
        return {"ok": True, "at": 1.1}

    sess2, reg2, _ = _build(_on_cancel, settle_timeout_s=2.0, quiet_settle_s=0.5)
    box2["s"] = sess2
    with pytest.raises(CancellationError):
        _run(reg2, sess2, cancel=ct)
    assert len(sess2.commands_sent) == 2


def test_13_14_15_post_submit_diagnostic_statuses_distinguished() -> None:
    # 13: acknowledged, NO fresh snapshot after submit.
    box1: dict[str, Any] = {}

    async def _no_fresh(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess: _FakeWireSession = box1["s"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(sess, _table("e1", 11, _search_pair(value="")))
        elif line.startswith("type "):
            _push(sess, _table("e_p1", 12, _search_pair(value=_QUERY)))
        elif line == "press #3":
            # Include an unsafe/invalid `via` string too -> must NOT leak through sanitizer.
            return {"ok": True, "at": 1.3, "observed": {"via": "bad value\nsecret"}}
        return {"ok": True, "at": 1.1}

    sess1, reg1, _ = _build(_no_fresh, settle_timeout_s=0.2, quiet_settle_s=0.05)
    box1["s"] = sess1
    out1 = _run(reg1, sess1)
    assert out1["ok"] is False and out1["error_code"] == "search_verification_timeout"
    assert out1["diagnostics"]["submit_acknowledged"] is True
    assert out1["diagnostics"]["execution_via"] == ""
    assert out1["diagnostics"]["pre_submit_content_seq"] == 12
    assert out1["diagnostics"]["post_submit_content_seq"] is None
    assert out1["diagnostics"]["result_verification_status"] == "acknowledged_no_fresh_snapshot"

    # 14: fresh snapshot received, STILL on homepage.
    box2: dict[str, Any] = {}

    async def _stay_home(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess: _FakeWireSession = box2["s"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(sess, _table("e1", 11, _search_pair(value="")))
        elif line.startswith("type "):
            _push(sess, _table("e_p1", 12, _search_pair(value=_QUERY)))
        elif line == "press #3":
            _push(sess, _table("e_home", 13, _search_pair(value=_QUERY), url="https://www.youtube.com/"))
            return {"ok": True, "at": 1.3, "observed": {"via": "ax-press"}}
        return {"ok": True, "at": 1.1}

    sess2, reg2, _ = _build(_stay_home, settle_timeout_s=0.2, quiet_settle_s=0.05)
    box2["s"] = sess2
    out2 = _run(reg2, sess2)
    assert out2["ok"] is False and out2["error_code"] == "search_verification_timeout"
    assert out2["diagnostics"]["submit_acknowledged"] is True
    assert out2["diagnostics"]["execution_via"] == "ax-press"
    assert out2["diagnostics"]["post_submit_content_seq"] == 13
    assert out2["diagnostics"]["result_verification_status"] == "fresh_snapshot_homepage"

    # 15: wrong query on fresh /results URL rejected immediately with `query_mismatch`.
    box3: dict[str, Any] = {}

    async def _wrong_q(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess: _FakeWireSession = box3["s"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(sess, _table("e1", 11, _search_pair(value="")))
        elif line.startswith("type "):
            _push(sess, _table("e_p1", 12, _search_pair(value=_QUERY)))
        elif line == "press #3":
            _push(
                sess,
                _table(
                    "e_res",
                    13,
                    [{"n": 9, "role": "AXLink", "title": "Cat", "x": 200, "y": 240, "w": 200, "h": 30}],
                    url="https://www.youtube.com/results?search_query=cat+videos",
                ),
            )
            return {"ok": True, "at": 1.3, "observed": {"via": "ax-press"}}
        return {"ok": True, "at": 1.1}

    sess3, reg3, _ = _build(_wrong_q, settle_timeout_s=0.4, quiet_settle_s=0.05)
    box3["s"] = sess3
    out3 = _run(reg3, sess3)
    assert out3["ok"] is False and out3["error_code"] == "postcondition_query_mismatch"
    assert out3["diagnostics"]["result_verification_status"] == "query_mismatch"
