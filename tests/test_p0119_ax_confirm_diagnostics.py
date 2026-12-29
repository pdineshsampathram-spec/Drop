"""Offline P0.1.19 tests: structured AXConfirm error diagnostics & fail-closed behavior.

Verifies:
1. `WireSink` extracts only allowlisted non-sensitive `AXError` diagnostics on error replies
   and drops sensitive/arbitrary fields (`value`, `title`, `url`, `password`).
2. `WireSinkBrowserCommandRunner` preserves allowlisted diagnostics on `ax_confirm_failed`
   without changing `error_code` or falling back to PID/HID events.
3. `execute_browser_search_slice()` forwards `confirm_failure_reason`, `ax_error_code`,
   `ax_error_name`, `supported_actions`, and `focused_role` into `diagnostics` and stops
   immediately with zero retries, zero retyping, and zero button fallback.
4. `ax_only=True`, `TaskScope`, `WireGate`, and focus validation remain fully intact.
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
from freefall.safety.risk_policy import make_public_search_scope
from freefall.server.dispatch import WireSink
from freefall.types import Frame

_BRAVE = "com.brave.Browser"
_PID = 964
_QUERY = "AI agent automation tutorials"


@pytest.fixture(autouse=True)
def _pin_macos_host(monkeypatch: pytest.MonkeyPatch) -> None:
    brain_host.as_brain_host(monkeypatch, "macos")


def _brave_app() -> AppIdentity:
    return AppIdentity(_BRAVE, "Brave Browser", pid=_PID, running=True, active=True, activation_policy="regular")


def _brave_win() -> WindowInfo:
    return WindowInfo(
        f"{_BRAVE}:{_PID}:1",
        _BRAVE,
        "Brave Browser",
        "YouTube",
        137,
        88,
        1200,
        796,
        pid=_PID,
        ax_role="AXWindow",
        ax_subrole="AXStandardWindow",
        surface_category="standard_window",
        native_window_id="141",
        cg_window_id=141,
        identity_source="cg_window_id_correlated",
        identity_confidence="high",
    )


def _table(table_id: str, seq: int, *, value: str = _QUERY, focused: bool = True) -> dict[str, Any]:
    return {
        "table": table_id,
        "frame_seq": seq,
        "frame": [1200, 796],
        "elements": [
            {
                "n": 1,
                "role": "AXTextField",
                "title": "Address and search bar",
                "value": "https://www.youtube.com/",
                "x": 80,
                "y": 40,
                "w": 600,
                "h": 28,
            },
            {
                "n": 2,
                "role": "AXComboBox",
                "placeholder": "Search",
                "value": value,
                "enabled": True,
                "focused": focused,
                "x": 300,
                "y": 90,
                "w": 360,
                "h": 34,
            },
            {"n": 3, "role": "AXButton", "title": "Search", "enabled": True, "x": 670, "y": 90, "w": 60, "h": 34},
        ],
    }


class _Session:
    def __init__(self, reply_fn: Any, *, task_scope: Any = None) -> None:
        self.id = "s_p0119"
        self.cfg = Config(free_tier_only=True, provider="gemini:gemini-3.5-flash-lite", decider="local")
        self.mode = "background"
        self.modes = {"dry-run", "background"}
        self.local = False
        self.ws: object | None = object()
        self.capture_mode = "app"
        self.target_app = _BRAVE
        self.confirmations = True
        self.consent = False
        self.platform = "macos"
        self.clock = SessionClock()
        self.held: set[str] = set()
        self.typed_line = TypedLine()
        self.state: dict[str, Any] = {"held": [], "page_title": "YouTube"}
        self.status = "Listening"
        self.serial = 0
        self.cmd_id = ""
        self.sent_cmd_id = ""
        self.acted: deque[tuple[Any, ...]] = deque(maxlen=50)
        self.action_times: deque[dict[str, Any]] = deque(maxlen=50)
        self.last_scroll = None
        self.ring = FrameRing()
        self.elements = ElementStore()
        self.sent: list[dict[str, Any]] = []
        self._reply_fn = reply_fn
        self._active_task_scope = task_scope

    def validate_mode(self, mode: str) -> None:
        if mode not in self.modes:
            raise ValueError("bad mode")

    def frame_hold(self, _frame: Any = None) -> None:
        return None

    def scripted_ok(self, mode: str) -> bool:
        return mode == "dry-run"

    def held_message(self) -> str:
        return "frame held"

    async def emit(self, _name: str, **_payload: Any) -> None:
        return None

    async def label(self, text: str) -> None:
        self.status = text

    async def request(self, _key: str, kind: str, _timeout: float, **data: Any) -> Any:
        if kind == "confirm.request":
            return False
        cmd = dict(data["cmds"][0])
        self.sent.append(cmd)
        return self._reply_fn(self, cmd)


def _push(sess: _Session, payload: dict[str, Any]) -> None:
    seq = int(payload["frame_seq"])
    sess.ring.push(Frame(b"jpeg", 1200, 796, 1.0 + seq * 0.01, seq=seq, meta={"display": 1}), seq=seq)
    sess.elements.put(parse_table(payload))


def test_wire_sink_sanitizes_allowlisted_error_detail_only() -> None:
    def _reply(_s: _Session, _cmd: dict[str, Any]) -> dict[str, Any]:
        return {
            "ok": False,
            "error": "ax_confirm_failed",
            "observed": {
                "reason": "ax_perform_failed",
                "requested_action": "AXConfirm",
                "ax_error_code": "-25206",
                "ax_error_name": "kAXErrorActionUnsupported",
                "supported_actions": "AXConfirm,AXShowMenu",
                "focused_role": "AXComboBox",
                "value": "SECRET-MUST-DROP",
                "title": "PRIVATE-TITLE-DROP",
                "url": "https://private.example/",
                "password": "NOPE",
            },
        }

    sess = _Session(_reply)
    frame = Frame(b"jpeg", 1200, 796, 1.0, seq=1, meta={"display": 1})
    sess.ring.push(frame, seq=1)
    sink = WireSink(sess)
    res = asyncio.run(sink.execute(Command("press", {"keys": ["return"], "ax_only": True}, "press return", 0), frame))
    assert res.error == "ax_confirm_failed"
    assert res.error_detail == {
        "reason": "ax_perform_failed",
        "requested_action": "AXConfirm",
        "ax_error_code": "-25206",
        "ax_error_name": "kAXErrorActionUnsupported",
        "supported_actions": "AXConfirm,AXShowMenu",
        "focused_role": "AXComboBox",
    }
    assert "SECRET-MUST-DROP" not in str(res.error_detail)
    assert "PRIVATE-TITLE-DROP" not in str(res.error_detail)


def test_search_slice_forwards_ax_confirm_diagnostics_and_fails_closed() -> None:
    def _reply(s: _Session, cmd: dict[str, Any]) -> dict[str, Any]:
        line = str(cmd.get("line") or "")
        cur = s.ring.newest()
        seq = (cur.seq if cur is not None else 0) + 1
        if line.startswith("open "):
            _push(s, _table(f"t{seq}", seq, value="", focused=False))
            return {"ok": True, "at": 1.1, "observed": {"open": "url"}}
        if line.startswith("type "):
            _push(s, _table(f"t{seq}", seq, value=_QUERY, focused=True))
            return {"ok": True, "at": 1.2, "observed": {"via": "ax-insert"}}
        return {
            "ok": False,
            "error": "ax_confirm_failed",
            "observed": {
                "reason": "action_not_advertised",
                "requested_action": "AXConfirm",
                "supported_actions": "AXShowMenu,AXRaise",
                "focused_role": "AXComboBox",
                "value": "DROP-ME",
            },
        }

    scope = make_public_search_scope(bundle_id=_BRAVE, url="https://www.youtube.com", query=_QUERY, timeout_s=15.0)
    sess = _Session(_reply, task_scope=scope)
    _push(sess, _table("t1", 1, value="", focused=False))
    runner = WireSinkBrowserCommandRunner(sess, enabled=True)
    reg = ToolRegistry()
    register_browser_tools(
        reg,
        app_backend=MockAppBackend([_brave_app()]),
        window_backend=MockWindowAXBackend([_brave_win()]),
        element_store=sess.elements,
        command_runner=runner,
        quiet_settle_s=0.02,
    )
    out = asyncio.run(
        execute_browser_search_slice(
            reg,
            url="https://www.youtube.com",
            query=_QUERY,
            element_store=sess.elements,
            auth=AuthorizationContext(mode="background", dry_run=False, permissions=frozenset({"accessibility"})),
            bundle_id=_BRAVE,
            cancel=CancellationToken(),
        )
    )
    assert out["ok"] is False
    assert out["error_code"] == "ax_confirm_failed"
    diag = out["diagnostics"]
    assert diag["confirm_failure_reason"] == "action_not_advertised"
    assert diag["supported_actions"] == "AXShowMenu,AXRaise"
    assert diag["focused_role"] == "AXComboBox"
    assert diag["submit_acknowledged"] is False
    assert "DROP-ME" not in str(diag)
    assert [c["line"] for c in sess.sent] == [
        'open "https://www.youtube.com"',
        f'type #2 "{_QUERY}"',
        "press return",
    ]
    assert sess.sent[-1].get("ax_only") is True
    assert scope.remaining_submits() == 0
