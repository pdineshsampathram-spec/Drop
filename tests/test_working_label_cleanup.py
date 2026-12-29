"""Offline regression tests ensuring the 'Working' status label never sticks.

Covers `WireSinkBrowserCommandRunner.execute_command()`, `WireGate.confirm()`,
and `Session.browser_search()` (including the P0.1.2 `find_search` failure path
that left the live DROP popover and `BuddyView` stuck on 'Working').
"""

from __future__ import annotations

import asyncio
from collections import deque
from typing import Any

import brain_host
import pytest

from freefall.automation import CancellationToken
from freefall.automation.tools import AppIdentity, MockAppBackend, MockWindowAXBackend, WindowInfo
from freefall.automation.tools.browser_wire import WireSinkBrowserCommandRunner
from freefall.capture.ring import FrameRing
from freefall.clock import SessionClock
from freefall.commands import Command
from freefall.config import Config
from freefall.elements import ElementStore, parse_table
from freefall.safety.gate import TypedLine
from freefall.server.dispatch import WireGate
from freefall.server.session import Session
from freefall.types import Frame

_BRAVE = "com.brave.Browser"
_PID = 964


@pytest.fixture(autouse=True)
def _pin_macos_host(monkeypatch: pytest.MonkeyPatch) -> None:
    brain_host.as_brain_host(monkeypatch, "macos")


class _FakeCfg:
    risk_threshold = 0.7
    risk_timeout_s = 1.0
    risk_check = "mutating"
    risk_fast_path = True


class _FakeWS:
    async def send(self, _payload: str) -> None:
        return None


class _FakeRing:
    def __init__(self, frame: Frame | None) -> None:
        self._frame = frame

    def newest(self) -> Frame | None:
        return self._frame


class _StatefulWireSession:
    """Fake session whose `label()` updates `.status` just like `Session.label()`."""

    def __init__(
        self,
        *,
        on_request: Any = None,
        status: str = "Listening",
        confirm_reply: Any = False,
    ) -> None:
        self.id = "sess_label_cleanup"
        self.cfg = _FakeCfg()
        self.clock = SessionClock()
        self.mode = "background"
        self.modes = {"dry-run", "guide", "background", "drive"}
        self.consent = False
        self.confirmations = True
        self.platform = "macos"
        self.local = False
        self.ws = _FakeWS()
        self.target_app = "Brave Browser"
        self.ring = _FakeRing(Frame(b"jpeg", 1440, 850, 1.0, seq=10, meta={"display": 0}))
        self.elements = ElementStore()
        self.state: dict[str, Any] = {"held": []}
        self.held: set[str] = set()
        self.typed_line = TypedLine()
        self.serial = 0
        self.cmd_id = ""
        self.sent_cmd_id = ""
        self.status = status
        self.acted: deque[tuple[Any, ...]] = deque(maxlen=50)
        self.action_times: deque[dict[str, Any]] = deque(maxlen=50)
        self.last_scroll = None
        self.emitted: list[tuple[str, dict[str, Any]]] = []
        self.labels: list[str] = []
        self._on_request = on_request
        self._confirm_reply = confirm_reply

    async def emit(self, kind: str, **data: Any) -> None:
        self.emitted.append((kind, data))

    async def label(self, value: str) -> None:
        if value != self.status:
            self.status = value
            self.labels.append(value)

    def validate_mode(self, mode: str) -> None:
        if mode not in self.modes:
            raise ValueError("mode unavailable")

    def scripted_ok(self, mode: str) -> bool:
        return mode == "dry-run"

    def frame_hold(self, _frame: Frame) -> str | None:
        return None

    def held_message(self) -> str:
        return "held"

    async def request(self, key: str, kind: str, timeout: float, **data: Any) -> Any:
        if kind == "confirm.request":
            return self._confirm_reply
        if self._on_request is not None:
            return await self._on_request(key, kind, timeout, **data)
        return {"ok": True, "at": 1.0, "observed": {"open": "url"}}


def _make_brave_session(
    monkeypatch: pytest.MonkeyPatch,
    *,
    nav_puts_search_box: bool = False,
    hang_on_open: bool = False,
) -> tuple[Session, list[str]]:
    cfg = Config()
    cfg.provider = "gemini"
    sess = Session(cfg, None)
    sess.ws = _FakeWS()
    sess.local = False
    sess.modes = {"dry-run", "guide", "background", "drive"}
    sess.mode = "background"
    sess.capture_mode = "app"
    sess.target_app = "Brave Browser"
    sess.ring = FrameRing()
    sess.ring.push(Frame(b"jpeg", 1440, 850, 1.0, seq=1, meta={"display": 0}))
    sess.elements = ElementStore()
    sess.elements.put(
        parse_table(
            {
                "table": "t1",
                "frame_seq": 1,
                "frame": [1440, 850],
                "elements": [
                    {
                        "n": 1,
                        "role": "AXTextField",
                        "title": "Address and search bar",
                        "value": "https://example.com/",
                        "x": 80,
                        "y": 40,
                        "w": 600,
                        "h": 28,
                    }
                ],
            }
        )
    )

    labels: list[str] = []
    orig_label = sess.label

    async def _track_label(value: str) -> None:
        labels.append(value)
        await orig_label(value)

    monkeypatch.setattr(sess, "label", _track_label)

    async def _fake_request(key: str, kind: str, timeout: float, **data: Any) -> Any:
        if kind == "confirm.request":
            return False
        if hang_on_open:
            await asyncio.sleep(5.0)
        els: list[dict[str, Any]] = [
            {
                "n": 1,
                "role": "AXTextField",
                "title": "Address and search bar",
                "value": "https://www.youtube.com/",
                "x": 80,
                "y": 40,
                "w": 600,
                "h": 28,
            }
        ]
        if nav_puts_search_box:
            els.append(
                {
                    "n": 2,
                    "role": "AXComboBox",
                    "placeholder": "Search",
                    "enabled": True,
                    "x": 400,
                    "y": 90,
                    "w": 360,
                    "h": 34,
                }
            )

        # Deliver a fresh frame and AX table shortly after `open` returns, matching real transport.
        def _deliver() -> None:
            sess.ring.push(Frame(b"jpeg", 1440, 850, 1.2, seq=2, meta={"display": 0}), seq=2)
            sess.elements.put(parse_table({"table": "t2", "frame_seq": 2, "frame": [1440, 850], "elements": els}))

        asyncio.get_running_loop().call_later(0.01, _deliver)
        return {"ok": True, "at": 1.1, "observed": {"open": "url"}}

    monkeypatch.setattr(sess, "request", _fake_request)

    app_backend = MockAppBackend(
        [AppIdentity(_BRAVE, "Brave Browser", pid=_PID, running=True, active=True, activation_policy="regular")]
    )
    win_backend = MockWindowAXBackend()
    win_backend.add(
        WindowInfo(
            f"{_BRAVE}:{_PID}:1",
            _BRAVE,
            "Brave Browser",
            "YouTube - Brave",
            100,
            80,
            1200,
            800,
            pid=_PID,
            ax_role="AXWindow",
            ax_subrole="AXStandardWindow",
            surface_category="standard_window",
            native_window_id="141",
            cg_window_id=141,
            identity_source="cg_window_id_correlated",
            identity_confidence="high",
        )
    )
    runner = sess.attach_browser_runner(
        enabled=True,
        app_backend=app_backend,
        window_backend=win_backend,
        settle_timeout_s=0.12,
    )
    assert runner is not None
    return sess, labels


def _run_cmd(sess: _StatefulWireSession, *, verb: str = "open", arg: str = "https://www.youtube.com") -> Any:
    runner = WireSinkBrowserCommandRunner(sess, enabled=True, timeout_s=0.2)
    cmd = Command(verb, {"target": arg} if verb == "open" else {"keys": ["return"]}, f"{verb} {arg}")
    return asyncio.run(
        runner.execute_command(
            command=cmd,
            bundle_id=_BRAVE,
            window_id=f"{_BRAVE}:{_PID}:1",
            pid=_PID,
            mode="background",
            confirmed=False,
            cancel=CancellationToken(),
        )
    )


def test_execute_command_resets_working_label_on_success() -> None:
    sess = _StatefulWireSession()
    out = _run_cmd(sess)
    assert out.ok is True
    assert sess.status == "Listening"
    assert sess.labels == ["Working", "Listening"]


def test_execute_command_resets_working_label_on_wire_error() -> None:
    async def _fail_req(*_a: Any, **_kw: Any) -> dict[str, Any]:
        return {"ok": False, "error": "ax_failed"}

    sess = _StatefulWireSession(on_request=_fail_req)
    out = _run_cmd(sess)
    assert out.ok is False and out.error == "ax_failed"
    assert sess.status == "Listening"
    assert sess.labels == ["Working", "Listening"]


def test_execute_command_resets_working_label_on_wire_timeout() -> None:
    async def _slow_req(*_a: Any, **_kw: Any) -> dict[str, Any]:
        await asyncio.sleep(1.0)
        return {"ok": True}

    sess = _StatefulWireSession(on_request=_slow_req)
    out = _run_cmd(sess)
    assert out.ok is False and out.error == "wire_timeout"
    assert sess.status == "Listening"
    assert sess.labels == ["Working", "Listening"]


def test_execute_command_does_not_leak_working_on_gate_denial() -> None:
    sess = _StatefulWireSession(confirm_reply=False)
    runner = WireSinkBrowserCommandRunner(sess, enabled=True, timeout_s=0.2)
    cmd = Command("open", {"target": "https://www.youtube.com"}, 'open "https://www.youtube.com"')

    async def _go() -> Any:
        # Force the gate to ask and be declined.
        class _DenyVerdict:
            action = "deny"
            reason = "blocked"
            confirmed = False

        async def _deny(*_a: Any, **_kw: Any) -> _DenyVerdict:
            await sess.label("Waiting for you")
            return _DenyVerdict()

        runner._gate.check = _deny  # type: ignore[method-assign]
        return await runner.execute_command(
            command=cmd,
            bundle_id=_BRAVE,
            window_id=f"{_BRAVE}:{_PID}:1",
            pid=_PID,
            mode="background",
            confirmed=False,
            cancel=CancellationToken(),
        )

    out = asyncio.run(_go())
    assert out.ok is False and "wire_gate_denied" in (out.error or "")
    assert sess.status == "Listening"


@pytest.mark.parametrize(
    "reply,expected_ok,expected_status",
    [(False, False, "Listening"), (None, False, "Listening"), (True, True, "Working")],
)
def test_wire_gate_confirm_label_matches_decision(reply: Any, expected_ok: bool, expected_status: str) -> None:
    sess = _StatefulWireSession(confirm_reply=reply)
    gate = WireGate(sess, None)
    cmd = Command("open", {"target": "https://www.youtube.com"}, 'open "https://www.youtube.com"')

    class _Verdict:
        reason = "target is browser"
        force = False

    ok = asyncio.run(gate.ask(cmd, _Verdict()))
    assert ok is expected_ok
    assert sess.status == expected_status
    assert sess.labels[0] == "Waiting for you"
    assert sess.labels[-1] == expected_status


def test_browser_search_find_search_failure_resets_working_label(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reproduces the exact P0.1.2 failure sequence and verifies no stuck 'Working'."""
    sess, labels = _make_brave_session(monkeypatch, nav_puts_search_box=False)
    res = asyncio.run(sess.browser_search(query="AI agent automation tutorials", bundle_id=_BRAVE, timeout_s=2.0))
    assert res["ok"] is False
    assert res["stage"] == "navigate"
    assert res["error_code"] == "search_verification_timeout"
    assert sess.status == "Listening"
    assert "Working" in labels and labels[-1] == "Listening"


def test_browser_search_timeout_resets_working_label(monkeypatch: pytest.MonkeyPatch) -> None:
    sess, labels = _make_brave_session(monkeypatch, hang_on_open=True)
    res = asyncio.run(sess.browser_search(query="AI agent automation tutorials", bundle_id=_BRAVE, timeout_s=0.15))
    assert res["ok"] is False and res["error_code"] == "timeout"
    assert sess.status == "Listening"
    assert "Working" in labels and labels[-1] == "Listening"


def test_browser_search_preserves_paused_status_on_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    sess, _labels = _make_brave_session(monkeypatch, hang_on_open=True)

    async def _go() -> dict[str, Any]:
        task = asyncio.create_task(
            sess.browser_search(query="AI agent automation tutorials", bundle_id=_BRAVE, timeout_s=5.0)
        )
        await asyncio.sleep(0.05)
        await sess.stop(notify=True)
        return await task

    res = asyncio.run(_go())
    assert res["ok"] is False and res["error_code"] == "cancelled"
    assert sess.status == "Paused"
