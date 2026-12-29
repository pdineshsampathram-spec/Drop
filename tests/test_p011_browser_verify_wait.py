"""Offline P0.1.1 tests: event-driven bounded settle verification for browser navigate/search."""

from __future__ import annotations

import asyncio
from collections import deque
import time
from typing import Any

import brain_host
import pytest

from freefall.automation import ActionRequest, AuthorizationContext, CancellationToken, ToolRegistry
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
        "Brave",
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


def _page_table(
    *,
    table_id: str,
    frame_seq: int,
    url: str,
    search: bool = True,
    results: bool = False,
    empty_elements: bool = False,
) -> dict[str, Any]:
    if empty_elements:
        return {"table": table_id, "frame_seq": frame_seq, "frame": [1200, 796], "elements": []}
    els: list[dict[str, Any]] = [
        {
            "n": 1,
            "role": "AXTextField",
            "title": "Address and search bar",
            "value": url,
            "x": 80,
            "y": 40,
            "w": 600,
            "h": 28,
        }
    ]
    if search:
        els.append({"n": 2, "role": "AXSearchField", "title": "Search", "x": 300, "y": 90, "w": 360, "h": 34})
        els.append({"n": 3, "role": "AXButton", "title": "Search", "x": 670, "y": 90, "w": 60, "h": 34})
    if results:
        els.append(
            {"n": 4, "role": "AXLink", "title": "AI Agent Automation Tutorial", "x": 150, "y": 200, "w": 420, "h": 30}
        )
    return {"table": table_id, "frame_seq": frame_seq, "frame": [1200, 796], "elements": els}


class _FakeWireSession:
    def __init__(self, on_request: Any = None) -> None:
        self.id = "s_p011_test"
        self.cfg = Config(free_tier_only=True, provider="gemini:gemini-3.5-flash-lite", decider="local")
        self.ws = object()
        self.local = False
        self.mode = "background"
        self.modes = {"dry-run", "background"}
        self.consent = False
        self.platform = "macos"
        self.target_app = "Brave Browser"
        self.capture_mode = "app"
        self.confirmations = True
        self.frames_held = None
        self.serial = 0
        self.cmd_id = ""
        self.sent_cmd_id = ""
        self.held: set[str] = set()
        self.acted: deque[tuple[Any, ...]] = deque(maxlen=50)
        self.action_times: deque[dict[str, Any]] = deque(maxlen=50)
        self.last_scroll = None
        self.typed_line = TypedLine()
        self.state: dict[str, Any] = {"held": []}
        self.clock = SessionClock()
        self.ring = FrameRing()
        self.elements = ElementStore()
        self._on_request = on_request
        self.emitted: list[tuple[str, dict[str, Any]]] = []
        self.commands_sent: list[str] = []

    def validate_mode(self, mode: str) -> None:
        if mode not in self.modes:
            raise ValueError(f"mode {mode} unavailable")

    def frame_hold(self, _frame: Any = None) -> None:
        return None

    async def emit(self, kind: str, **data: Any) -> None:
        self.emitted.append((kind, data))

    async def label(self, text: str) -> None:
        self.emitted.append(("label", {"text": text}))

    def scripted_ok(self, mode: str) -> bool:
        return mode == "dry-run"

    def held_message(self) -> str:
        return "frame held"

    async def request(self, key: str, kind: str, timeout: float, **data: Any) -> dict[str, Any]:
        if kind == "computer.commands":
            self.commands_sent.append(data["cmds"][0]["line"])
        if self._on_request is not None:
            return await self._on_request(key, kind, timeout, **data)
        return {"ok": True, "at": 1.1, "observed": {"open": "url"}}


def _build(
    *,
    on_request: Any = None,
    apps: list[AppIdentity] | None = None,
    windows: list[WindowInfo] | None = None,
    settle_timeout_s: float = 0.5,
) -> tuple[_FakeWireSession, ToolRegistry, MockAppBackend, MockWindowAXBackend, WireSinkBrowserCommandRunner]:
    sess = _FakeWireSession(on_request=on_request)
    sess.ring.push(Frame(b"jpeg", 1200, 796, 1.0, seq=10, meta={"display": 1}), seq=10)
    sess.elements.put(parse_table(_page_table(table_id="e0", frame_seq=10, url="")))
    app_b = MockAppBackend(apps if apps is not None else [_brave_app()])
    win_b = MockWindowAXBackend(windows if windows is not None else [_brave_win()])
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


def _nav_req() -> ActionRequest:
    return ActionRequest(
        tool_id="browser.navigate",
        arguments={
            "url": "https://www.youtube.com",
            "bundle_id": _BRAVE,
            "window_id": f"{_BRAVE}:{_PID}:1",
            "expected_pid": _PID,
            "expected_native_id": "141",
        },
        auth=_bg_auth(),
    )


def test_1_delayed_fresh_snapshot_succeeds() -> None:
    sess, reg, _, _, _ = _build(settle_timeout_s=1.0)

    async def _run() -> Any:
        async def _push_later() -> None:
            await asyncio.sleep(0.08)
            sess.ring.push(Frame(b"jpeg", 1200, 796, 1.1, seq=11, meta={"display": 1}), seq=11)
            sess.elements.put(parse_table(_page_table(table_id="e1", frame_seq=11, url="https://www.youtube.com/")))

        t = asyncio.create_task(_push_later())
        res = await reg.dispatch(_nav_req())
        await t
        return res

    res = asyncio.run(_run())
    assert res.status == "succeeded" and res.verification is not None and res.verification.code == "nav_verified"
    assert res.verification.observed["frame_seq"] == 11


def test_2_wrong_target_identity_rejects_even_with_expected_url() -> None:
    sess, reg, _, win_b, _ = _build(settle_timeout_s=0.5)

    async def _run() -> Any:
        async def _swap_and_push() -> None:
            await asyncio.sleep(0.05)
            win_b.add(_brave_win(native_id="999"))  # window identity changed!
            sess.ring.push(Frame(b"jpeg", 1200, 796, 1.1, seq=11, meta={"display": 1}), seq=11)
            sess.elements.put(parse_table(_page_table(table_id="e1", frame_seq=11, url="https://www.youtube.com/")))

        t = asyncio.create_task(_swap_and_push())
        res = await reg.dispatch(_nav_req())
        await t
        return res

    res = asyncio.run(_run())
    assert res.status == "verification_failed"
    assert res.error is not None and res.error.code == "native_window_id_mismatch"


def test_3_stale_snapshot_and_unchanged_heartbeat_do_not_succeed() -> None:
    sess, reg, _, _, _ = _build(settle_timeout_s=0.25)

    async def _run() -> Any:
        async def _push_stale() -> None:
            await asyncio.sleep(0.03)
            # Same pre-action frame_seq (10) -> must be ignored even if URL is YouTube.
            sess.elements.put(
                parse_table(_page_table(table_id="e_stale", frame_seq=10, url="https://www.youtube.com/"))
            )
            # unchanged: true only bumps frame_seq without replacing contents -> must not count.
            sess.elements.receive({"unchanged": True, "table": "e_stale", "frame_seq": 15, "frame": [1200, 796]})

        t = asyncio.create_task(_push_stale())
        res = await reg.dispatch(_nav_req())
        await t
        return res

    res = asyncio.run(_run())
    assert res.status == "verification_failed"
    assert res.error is not None and res.error.code == "nav_verification_timeout"


def test_4_no_fresh_url_reports_verification_timeout_not_host_mismatch() -> None:
    _sess, reg, _, _, _ = _build(settle_timeout_s=0.2)
    res = asyncio.run(reg.dispatch(_nav_req()))
    assert res.status == "verification_failed"
    assert res.error is not None and res.error.code == "nav_verification_timeout"


def test_5_actual_wrong_host_in_fresh_snapshot_rejects_immediately() -> None:
    sess, reg, _, _, _ = _build(settle_timeout_s=2.0)

    async def _run() -> tuple[Any, float]:
        t0 = time.monotonic()

        async def _push_wrong() -> None:
            await asyncio.sleep(0.04)
            sess.ring.push(Frame(b"jpeg", 1200, 796, 1.1, seq=11, meta={"display": 1}), seq=11)
            sess.elements.put(parse_table(_page_table(table_id="e1", frame_seq=11, url="https://example.org/")))

        t = asyncio.create_task(_push_wrong())
        res = await reg.dispatch(_nav_req())
        await t
        return res, time.monotonic() - t0

    res, elapsed = asyncio.run(_run())
    assert res.status == "verification_failed"
    assert res.error is not None and res.error.code == "nav_host_mismatch"
    assert elapsed < 0.8


def test_6_cancellation_while_waiting_exits_immediately() -> None:
    _sess, reg, _, _, _ = _build(settle_timeout_s=5.0)
    ct = CancellationToken()

    async def _run() -> tuple[Any, float]:
        t0 = time.monotonic()

        async def _cancel_soon() -> None:
            await asyncio.sleep(0.05)
            ct.cancel("user_stop")

        t = asyncio.create_task(_cancel_soon())
        res = await reg.dispatch(_nav_req(), token=ct)
        await t
        return res, time.monotonic() - t0

    res, elapsed = asyncio.run(_run())
    assert res.status == "cancelled"
    assert elapsed < 0.8


def test_7_session_disconnect_while_waiting_fails_closed_immediately() -> None:
    sess, reg, _, _, runner = _build(settle_timeout_s=5.0)

    async def _run() -> tuple[Any, float]:
        t0 = time.monotonic()

        async def _disconnect_soon() -> None:
            await asyncio.sleep(0.05)
            sess.ws = None
            runner.invalidate()

        t = asyncio.create_task(_disconnect_soon())
        res = await reg.dispatch(_nav_req())
        await t
        return res, time.monotonic() - t0

    res, elapsed = asyncio.run(_run())
    assert res.status == "verification_failed"
    assert res.error is not None and res.error.code in ("runner_invalidated", "wire_disconnected")
    assert elapsed < 0.8


def test_8_delayed_search_results_verified_once_and_submitted_once() -> None:
    box: dict[str, Any] = {}

    async def _on_req(_key: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        line = data["cmds"][0]["line"]
        sess: _FakeWireSession = box["s"]
        if line.startswith("open "):

            async def _load_home() -> None:
                await asyncio.sleep(0.04)
                sess.ring.push(Frame(b"jpeg", 1200, 796, 1.1, seq=11, meta={"display": 1}), seq=11)
                sess.elements.put(
                    parse_table(_page_table(table_id="e1", frame_seq=11, url="https://www.youtube.com/", results=False))
                )

            asyncio.create_task(_load_home())
            return {"ok": True, "observed": {"open": "url"}}
        if line.startswith("type "):
            sess.ring.push(Frame(b"jpeg", 1200, 796, 1.2, seq=12, meta={"display": 1}), seq=12)
            typed = _page_table(table_id="e_typed", frame_seq=12, url="https://www.youtube.com/", results=False)
            typed["elements"][1]["value"] = _QUERY
            sess.elements.put(parse_table(typed))
            return {"ok": True, "observed": {"via": "ax-insert"}}
        if line == "press #3":

            async def _load_results() -> None:
                # First an intermediate homepage animation frame, then real results!
                await asyncio.sleep(0.04)
                sess.ring.push(Frame(b"jpeg", 1200, 796, 1.25, seq=13, meta={"display": 1}), seq=13)
                sess.elements.put(
                    parse_table(_page_table(table_id="e2", frame_seq=13, url="https://www.youtube.com/", results=False))
                )
                await asyncio.sleep(0.05)
                sess.ring.push(Frame(b"jpeg", 1200, 796, 1.3, seq=14, meta={"display": 1}), seq=14)
                sess.elements.put(
                    parse_table(
                        _page_table(
                            table_id="e3",
                            frame_seq=14,
                            url="https://www.youtube.com/results?search_query=AI+agent+automation+tutorials",
                            results=True,
                        )
                    )
                )

            asyncio.create_task(_load_results())
            return {"ok": True, "observed": {"via": "ax-press"}}
        return {"ok": True, "observed": {"via": "ax-insert"}}

    sess, reg, _, _, _ = _build(on_request=_on_req, settle_timeout_s=1.0)
    box["s"] = sess
    out = asyncio.run(
        execute_browser_search_slice(
            reg,
            url="https://www.youtube.com",
            query=_QUERY,
            element_store=sess.elements,
            auth=_bg_auth(),
            bundle_id=_BRAVE,
        )
    )
    assert out["ok"] is True and out["stage"] == "succeeded"
    assert sess.commands_sent.count("press #3") == 1
    assert sess.commands_sent == ['open "https://www.youtube.com"', f'type #2 "{_QUERY}"', "press #3"]


def test_9_old_result_elements_without_newer_frame_seq_rejected() -> None:
    box: dict[str, Any] = {}

    async def _on_req(_key: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        line = data["cmds"][0]["line"]
        sess: _FakeWireSession = box["s"]
        if line.startswith("open "):
            sess.ring.push(Frame(b"jpeg", 1200, 796, 1.1, seq=11, meta={"display": 1}), seq=11)
            sess.elements.put(
                parse_table(_page_table(table_id="e1", frame_seq=11, url="https://www.youtube.com/", results=True))
            )
        elif line.startswith("type "):
            sess.ring.push(Frame(b"jpeg", 1200, 796, 1.15, seq=12, meta={"display": 1}), seq=12)
            typed = _page_table(table_id="e_typed", frame_seq=12, url="https://www.youtube.com/", results=True)
            typed["elements"][1]["value"] = _QUERY
            sess.elements.put(parse_table(typed))
        elif line == "press #3":
            # Same frame_seq=12 (old results, NOT a newer frame!).
            sess.elements.put(
                parse_table(
                    _page_table(
                        table_id="e_old",
                        frame_seq=12,
                        url="https://www.youtube.com/results?search_query=AI+agent+automation+tutorials",
                        results=True,
                    )
                )
            )
        return {"ok": True, "observed": {"open": "url"}}

    sess, reg, _, _, _ = _build(on_request=_on_req, settle_timeout_s=0.25)
    box["s"] = sess
    out = asyncio.run(
        execute_browser_search_slice(
            reg,
            url="https://www.youtube.com",
            query=_QUERY,
            element_store=sess.elements,
            auth=_bg_auth(),
            bundle_id=_BRAVE,
        )
    )
    assert out["ok"] is False and out["stage"] == "submit_search" and out["error_code"] == "search_verification_timeout"
    assert sess.commands_sent.count("press #3") == 1


def test_10_query_mismatch_in_fresh_results_rejected() -> None:
    box: dict[str, Any] = {}

    async def _on_req(_key: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        line = data["cmds"][0]["line"]
        sess: _FakeWireSession = box["s"]
        if line.startswith("open "):
            sess.ring.push(Frame(b"jpeg", 1200, 796, 1.1, seq=11, meta={"display": 1}), seq=11)
            sess.elements.put(parse_table(_page_table(table_id="e1", frame_seq=11, url="https://www.youtube.com/")))
        elif line.startswith("type "):
            sess.ring.push(Frame(b"jpeg", 1200, 796, 1.15, seq=12, meta={"display": 1}), seq=12)
            typed = _page_table(table_id="e_typed", frame_seq=12, url="https://www.youtube.com/")
            typed["elements"][1]["value"] = _QUERY
            sess.elements.put(parse_table(typed))
        elif line == "press #3":
            sess.ring.push(Frame(b"jpeg", 1200, 796, 1.2, seq=13, meta={"display": 1}), seq=13)
            sess.elements.put(
                parse_table(
                    _page_table(
                        table_id="e2",
                        frame_seq=13,
                        url="https://www.youtube.com/results?search_query=cat+videos",
                        results=True,
                    )
                )
            )
        return {"ok": True, "observed": {"open": "url"}}

    sess, reg, _, _, _ = _build(on_request=_on_req, settle_timeout_s=0.5)
    box["s"] = sess
    out = asyncio.run(
        execute_browser_search_slice(
            reg,
            url="https://www.youtube.com",
            query=_QUERY,
            element_store=sess.elements,
            auth=_bg_auth(),
            bundle_id=_BRAVE,
        )
    )
    assert (
        out["ok"] is False and out["stage"] == "submit_search" and out["error_code"] == "postcondition_query_mismatch"
    )
    assert sess.commands_sent.count("press #3") == 1
