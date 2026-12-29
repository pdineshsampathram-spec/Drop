"""Offline P0.1.3 tests: dynamic search-field readiness, AXComboBox+placeholder, and edge failures."""

from __future__ import annotations

import asyncio
from collections import deque
import time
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


def _yt_table(
    *,
    table_id: str,
    frame_seq: int,
    url: str = "https://www.youtube.com/",
    combobox_search: bool = False,
    disabled_search: bool = False,
    ambiguous: bool = False,
    truncated: bool = False,
    results: bool = False,
) -> dict[str, Any]:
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
    n = 2
    if combobox_search:
        els.append(
            {
                "n": n,
                "role": "AXComboBox",
                "placeholder": "Search",
                "enabled": not disabled_search,
                "x": 300,
                "y": 90,
                "w": 360,
                "h": 34,
            }
        )
        n += 1
        if ambiguous:
            els.append(
                {
                    "n": n,
                    "role": "AXComboBox",
                    "placeholder": "Search",
                    "enabled": True,
                    "x": 300,
                    "y": 140,
                    "w": 360,
                    "h": 34,
                }
            )
            n += 1
        els.append({"n": n, "role": "AXButton", "title": "Search", "x": 670, "y": 90, "w": 60, "h": 34})
        n += 1
    if results:
        els.append(
            {"n": n, "role": "AXLink", "title": "AI Agent Automation Tutorial", "x": 150, "y": 200, "w": 420, "h": 30}
        )
    out: dict[str, Any] = {"table": table_id, "frame_seq": frame_seq, "frame": [1200, 796], "elements": els}
    if truncated:
        out["truncated"] = True
    return out


class _FakeSession:
    def __init__(self, on_request: Any = None) -> None:
        self.id = "s_p013_test"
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
        self.commands_sent: list[str] = []

    def validate_mode(self, mode: str) -> None:
        if mode not in self.modes:
            raise ValueError(f"mode {mode} unavailable")

    def frame_hold(self, _frame: Any = None) -> None:
        return None

    def scripted_ok(self, mode: str) -> bool:
        return mode == "dry-run"

    def held_message(self) -> str:
        return "frame held"

    async def emit(self, _kind: str, **_data: Any) -> None:
        return None

    async def label(self, _text: str) -> None:
        return None

    async def request(self, key: str, kind: str, timeout: float, **data: Any) -> dict[str, Any]:
        if kind == "computer.commands":
            self.commands_sent.append(data["cmds"][0]["line"])
        if self._on_request is not None:
            return await self._on_request(key, kind, timeout, **data)
        return {"ok": True, "at": 1.1, "observed": {"open": "url"}}


def _build(
    *,
    initial_table: dict[str, Any] | None = None,
    on_request: Any = None,
    settle_timeout_s: float = 0.5,
) -> tuple[_FakeSession, ToolRegistry, MockWindowAXBackend, WireSinkBrowserCommandRunner]:
    sess = _FakeSession(on_request=on_request)
    sess.ring.push(Frame(b"jpeg", 1200, 796, 1.0, seq=10, meta={"display": 1}), seq=10)
    sess.elements.put(
        parse_table(initial_table if initial_table is not None else _yt_table(table_id="e0", frame_seq=10, url=""))
    )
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
    )
    return sess, reg, win_b, runner


def _run_slice(reg: ToolRegistry, sess: _FakeSession, cancel: CancellationToken | None = None) -> dict[str, Any]:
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


def test_1_2_3_12_delayed_combobox_search_recognized_address_bar_excluded_submitted_once() -> None:
    box: dict[str, _FakeSession] = {}

    async def _on_req(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        line = data["cmds"][0]["line"]
        sess = box["s"]
        if line.startswith("open "):
            # First post-nav table has ONLY the YouTube address bar (no SPA search box yet).
            sess.ring.push(Frame(b"jpeg", 1200, 796, 1.1, seq=11, meta={"display": 1}), seq=11)
            sess.elements.put(parse_table(_yt_table(table_id="e1", frame_seq=11, combobox_search=False)))

            async def _spa_ready() -> None:
                await asyncio.sleep(0.06)
                sess.ring.push(Frame(b"jpeg", 1200, 796, 1.2, seq=12, meta={"display": 1}), seq=12)
                sess.elements.put(parse_table(_yt_table(table_id="e2", frame_seq=12, combobox_search=True)))

            asyncio.create_task(_spa_ready())
            return {"ok": True, "at": 1.1, "observed": {"open": "url"}}
        if line.startswith("type "):
            sess.ring.push(Frame(b"jpeg", 1200, 796, 1.25, seq=13, meta={"display": 1}), seq=13)
            typed = _yt_table(table_id="e_typed", frame_seq=13, combobox_search=True)
            typed["elements"][1]["value"] = _QUERY
            sess.elements.put(parse_table(typed))
            return {"ok": True, "at": 1.25, "observed": {"via": "ax-insert"}}
        if line == "press #3":

            async def _results_ready() -> None:
                await asyncio.sleep(0.05)
                sess.ring.push(Frame(b"jpeg", 1200, 796, 1.3, seq=14, meta={"display": 1}), seq=14)
                sess.elements.put(
                    parse_table(
                        _yt_table(
                            table_id="e3",
                            frame_seq=14,
                            url="https://www.youtube.com/results?search_query=AI+agent+automation+tutorials",
                            combobox_search=True,
                            results=True,
                        )
                    )
                )

            asyncio.create_task(_results_ready())
            return {"ok": True, "at": 1.3, "observed": {"via": "ax-press"}}
        return {"ok": True, "at": 1.2, "observed": {"via": "ax-insert"}}

    sess, reg, _, _ = _build(on_request=_on_req, settle_timeout_s=1.0)
    box["s"] = sess
    out = _run_slice(reg, sess)
    assert out["ok"] is True and out["stage"] == "succeeded"
    # Address bar is #1; AXComboBox placeholder="Search" is #2; Search button is #3.
    assert sess.commands_sent == ['open "https://www.youtube.com"', f'type #2 "{_QUERY}"', "press #3"]
    assert sess.commands_sent.count("press #3") == 1


def test_4_heartbeat_or_unchanged_frame_does_not_count_as_new_snapshot() -> None:
    box: dict[str, _FakeSession] = {}

    async def _on_req(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess = box["s"]
        if data["cmds"][0]["line"].startswith("open "):
            sess.ring.push(Frame(b"jpeg", 1200, 796, 1.1, seq=11, meta={"display": 1}), seq=11)
            sess.elements.put(parse_table(_yt_table(table_id="e1", frame_seq=11, combobox_search=False)))

            async def _heartbeat() -> None:
                await asyncio.sleep(0.03)
                sess.elements.receive({"unchanged": True, "table": "e1", "frame_seq": 15, "frame": [1200, 796]})

            asyncio.create_task(_heartbeat())
        return {"ok": True, "at": 1.1, "observed": {"open": "url"}}

    sess, reg, _, _ = _build(on_request=_on_req, settle_timeout_s=0.25)
    box["s"] = sess
    out = _run_slice(reg, sess)
    assert out["ok"] is False and out["stage"] == "find_search"
    assert out["error_code"] == "search_box_verification_timeout"


def test_5_old_pre_navigation_search_field_is_not_reused() -> None:
    box: dict[str, _FakeSession] = {}

    async def _on_req(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess = box["s"]
        if data["cmds"][0]["line"].startswith("open "):
            # Same seq=10 as pre-navigation table -> must never be accepted.
            sess.elements.put(parse_table(_yt_table(table_id="e_old", frame_seq=10, combobox_search=True)))
        return {"ok": True, "at": 1.1, "observed": {"open": "url"}}

    sess, reg, _, _ = _build(
        initial_table=_yt_table(table_id="e0", frame_seq=10, url="", combobox_search=True),
        on_request=_on_req,
        settle_timeout_s=0.2,
    )
    box["s"] = sess
    out = _run_slice(reg, sess)
    assert out["ok"] is False and out["stage"] == "navigate" and out["error_code"] == "nav_verification_timeout"
    assert len(sess.commands_sent) == 1  # Never typed into old search box!


def test_6_11_truncated_table_and_address_bar_only_timeout_honestly() -> None:
    box_t: dict[str, _FakeSession] = {}

    async def _on_req_trunc(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess = box_t["s"]
        if data["cmds"][0]["line"].startswith("open "):
            sess.ring.push(Frame(b"jpeg", 1200, 796, 1.1, seq=11, meta={"display": 1}), seq=11)
            sess.elements.put(
                parse_table(_yt_table(table_id="e1", frame_seq=11, combobox_search=False, truncated=True))
            )
        return {"ok": True, "at": 1.1, "observed": {"open": "url"}}

    s_trunc, r_trunc, _, _ = _build(on_request=_on_req_trunc, settle_timeout_s=0.2)
    box_t["s"] = s_trunc
    out_trunc = _run_slice(r_trunc, s_trunc)
    assert out_trunc["ok"] is False and out_trunc["error_code"] == "search_box_verification_timeout"
    assert "truncated" in out_trunc["message"]

    box_a: dict[str, _FakeSession] = {}

    async def _on_req_addr(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess = box_a["s"]
        if data["cmds"][0]["line"].startswith("open "):
            sess.ring.push(Frame(b"jpeg", 1200, 796, 1.1, seq=11, meta={"display": 1}), seq=11)
            sess.elements.put(parse_table(_yt_table(table_id="e1", frame_seq=11, combobox_search=False)))
        return {"ok": True, "at": 1.1, "observed": {"open": "url"}}

    s_addr, r_addr, _, _ = _build(on_request=_on_req_addr, settle_timeout_s=0.2)
    box_a["s"] = s_addr
    out_addr = _run_slice(r_addr, s_addr)
    assert out_addr["ok"] is False and out_addr["error_code"] == "search_box_verification_timeout"
    assert "address bar" in out_addr["message"]


def test_7_disabled_and_ambiguous_search_field_reject() -> None:
    box_d: dict[str, _FakeSession] = {}

    async def _on_req_dis(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess = box_d["s"]
        if data["cmds"][0]["line"].startswith("open "):
            sess.ring.push(Frame(b"jpeg", 1200, 796, 1.1, seq=11, meta={"display": 1}), seq=11)
            sess.elements.put(
                parse_table(_yt_table(table_id="e1", frame_seq=11, combobox_search=True, disabled_search=True))
            )
        return {"ok": True, "at": 1.1, "observed": {"open": "url"}}

    s_dis, r_dis, _, _ = _build(on_request=_on_req_dis, settle_timeout_s=0.5)
    box_d["s"] = s_dis
    out_dis = _run_slice(r_dis, s_dis)
    assert (
        out_dis["ok"] is False and out_dis["stage"] == "find_search" and out_dis["error_code"] == "search_box_disabled"
    )

    box_m: dict[str, _FakeSession] = {}

    async def _on_req_amb(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess = box_m["s"]
        if data["cmds"][0]["line"].startswith("open "):
            sess.ring.push(Frame(b"jpeg", 1200, 796, 1.1, seq=11, meta={"display": 1}), seq=11)
            sess.elements.put(parse_table(_yt_table(table_id="e1", frame_seq=11, combobox_search=True, ambiguous=True)))
        return {"ok": True, "at": 1.1, "observed": {"open": "url"}}

    s_amb, r_amb, _, _ = _build(on_request=_on_req_amb, settle_timeout_s=0.5)
    box_m["s"] = s_amb
    out_amb = _run_slice(r_amb, s_amb)
    assert out_amb["ok"] is False and out_amb["stage"] == "find_search"
    assert out_amb["error_code"] == "ambiguous_search_element"


def test_8_9_10_wrong_target_disconnect_and_cancel_during_search_wait() -> None:
    # 8. Wrong target identity while waiting for search field.
    box_w: dict[str, Any] = {}

    async def _on_req_w(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess, win_b = box_w["s"], box_w["w"]
        if data["cmds"][0]["line"].startswith("open "):
            sess.ring.push(Frame(b"jpeg", 1200, 796, 1.1, seq=11, meta={"display": 1}), seq=11)
            sess.elements.put(parse_table(_yt_table(table_id="e1", frame_seq=11, combobox_search=False)))

            async def _swap() -> None:
                await asyncio.sleep(0.04)
                win_b.add(_brave_win(native_id="999"))
                sess.ring.push(Frame(b"jpeg", 1200, 796, 1.2, seq=12, meta={"display": 1}), seq=12)
                sess.elements.put(parse_table(_yt_table(table_id="e2", frame_seq=12, combobox_search=True)))

            asyncio.create_task(_swap())
        return {"ok": True, "at": 1.1, "observed": {"open": "url"}}

    s_w, r_w, w_w, _ = _build(on_request=_on_req_w, settle_timeout_s=0.8)
    box_w["s"], box_w["w"] = s_w, w_w
    out_w = _run_slice(r_w, s_w)
    assert out_w["ok"] is False and out_w["error_code"] == "native_window_id_mismatch"

    # 9. Session disconnect while waiting for search field.
    box_dc: dict[str, Any] = {}

    async def _on_req_dc(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess, runner = box_dc["s"], box_dc["r"]
        if data["cmds"][0]["line"].startswith("open "):
            sess.ring.push(Frame(b"jpeg", 1200, 796, 1.1, seq=11, meta={"display": 1}), seq=11)
            sess.elements.put(parse_table(_yt_table(table_id="e1", frame_seq=11, combobox_search=False)))

            async def _dc() -> None:
                await asyncio.sleep(0.04)
                sess.ws = None
                runner.invalidate()

            asyncio.create_task(_dc())
        return {"ok": True, "at": 1.1, "observed": {"open": "url"}}

    s_dc, r_dc, _, run_dc = _build(on_request=_on_req_dc, settle_timeout_s=5.0)
    box_dc["s"], box_dc["r"] = s_dc, run_dc
    t0 = time.monotonic()
    out_dc = _run_slice(r_dc, s_dc)
    assert out_dc["ok"] is False and out_dc["error_code"] in ("runner_invalidated", "wire_disconnected")
    assert time.monotonic() - t0 < 0.8

    # 10. Cancellation while waiting for search field.
    box_c: dict[str, Any] = {}
    ct = CancellationToken()

    async def _on_req_c(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess = box_c["s"]
        if data["cmds"][0]["line"].startswith("open "):
            sess.ring.push(Frame(b"jpeg", 1200, 796, 1.1, seq=11, meta={"display": 1}), seq=11)
            sess.elements.put(parse_table(_yt_table(table_id="e1", frame_seq=11, combobox_search=False)))

            async def _cancel() -> None:
                await asyncio.sleep(0.04)
                ct.cancel("user_stop")

            asyncio.create_task(_cancel())
        return {"ok": True, "at": 1.1, "observed": {"open": "url"}}

    s_c, r_c, _, _ = _build(on_request=_on_req_c, settle_timeout_s=5.0)
    box_c["s"] = s_c
    t1 = time.monotonic()
    with pytest.raises(CancellationError):
        _run_slice(r_c, s_c, cancel=ct)
    assert time.monotonic() - t1 < 0.8
