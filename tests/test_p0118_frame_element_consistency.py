"""Offline P0.1.18 regression tests: atomic FrameRing / ElementStore consistency.

Covers all 15 required scenarios:
1. Frame and table sequences match (immediate pass, 0 waits).
2. Frame advances and paired AX table publication follows shortly afterward.
3. Unchanged heartbeat updates `frame_seq` association without changing `content_gen` or `content_seq`.
4. Actual AX content update increments `content_gen` and `content_seq`.
5. Focus change forces updated AX evidence and invalidates stale focus grant.
6. Frame advances with no AX publication arriving -> `focus_frame_pair_timeout`.
7. Stale focus evidence (wrong table / stale seq / unfocused) rejected immediately.
8. Query changes during synchronization -> rejected before WireGate.
9. Target app / mode changes during synchronization -> rejected before WireGate.
10. Cancellation while awaiting paired state stops immediately.
11. Disconnect / runner invalidation while awaiting paired state wakes immediately via `ElementStore.wake()`.
12. Concurrent frame/AX publication race converges cleanly on matching pair.
13. Valid pair reaches WireGate (and autonomous TaskScope Tier 1 executes once with `ax_only=True`).
14. Invalid pairs never reach WireGate.
15. No additional typing or submission is performed.
"""

from __future__ import annotations

import asyncio
from collections import deque
from typing import Any

import brain_host
import pytest

from freefall.automation.contracts import CancellationError, CancellationToken
from freefall.automation.tools.browser_wire import WireSinkBrowserCommandRunner
from freefall.capture.ring import FrameRing
from freefall.clock import SessionClock
from freefall.commands import Command
from freefall.config import Config
from freefall.elements import ElementStore
from freefall.safety.gate import TypedLine
from freefall.safety.risk_policy import make_public_search_scope
from freefall.types import Frame

_BRAVE = "com.brave.Browser"
_PID = 964
_QUERY = "AI agent automation tutorials"


@pytest.fixture(autouse=True)
def _pin_macos_host(monkeypatch: pytest.MonkeyPatch) -> None:
    brain_host.as_brain_host(monkeypatch, "macos")


def _table(
    table_id: str,
    frame_seq: int,
    *,
    value: str = _QUERY,
    focused: Any = True,
    width: int = 1400,
    height: int = 900,
    url: str = "https://www.youtube.com/",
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
        },
        {
            "n": 2,
            "role": "AXComboBox",
            "placeholder": "Search",
            "value": value,
            "enabled": True,
            "x": 300,
            "y": 90,
            "w": 360,
            "h": 34,
            **({"focused": focused} if focused is not None else {}),
        },
    ]
    return {"table": table_id, "frame_seq": frame_seq, "frame": [width, height], "elements": els}


def _press_cmd(table_id: str = "t36", focus_seq: int = 36, query: str = _QUERY) -> Command:
    return Command(
        "press",
        {
            "keys": ["return"],
            "ax_only": True,
            "focus_table": table_id,
            "focus_frame_seq": focus_seq,
            "focus_element_id": 2,
            "focus_query": query,
            "confirm_summary": "submit verified focused YouTube search input",
        },
        "press return",
        0,
    )


class _Session:
    def __init__(self, *, task_scope: Any = None, confirm_reply: bool = False) -> None:
        self.id = "s_p0118"
        self.cfg = Config(free_tier_only=True, provider="gemini:gemini-3.5-flash-lite", decider="local")
        self.mode = "background"
        self.modes = {"dry-run", "guide", "background", "drive"}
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
        self.gate_calls = 0
        self.executed: list[dict[str, Any]] = []
        self.confirm_reply = confirm_reply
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
            return self.confirm_reply
        cmd = dict(data["cmds"][0])
        self.executed.append(cmd)
        return {"ok": True, "at": 1.2, "observed": {"via": "ax-confirm"}}


def _counting_runner(sess: _Session, *, pair_timeout_s: float = 0.25) -> WireSinkBrowserCommandRunner:
    runner = WireSinkBrowserCommandRunner(sess, enabled=True, focus_pair_timeout_s=pair_timeout_s)
    orig_assess = runner.wire_gate.assess

    async def _wrapped_assess(*args: Any, **kwargs: Any) -> Any:
        sess.gate_calls += 1
        return await orig_assess(*args, **kwargs)

    runner.wire_gate.assess = _wrapped_assess  # type: ignore[method-assign]
    return runner


def _push(sess: _Session, table_dict: dict[str, Any]) -> None:
    seq = int(table_dict["frame_seq"])
    w, h = table_dict["frame"]
    sess.ring.push(Frame(b"jpeg", w, h, 1.0 + seq * 0.01, seq=seq, meta={"display": 1}), seq=seq)
    sess.elements.receive(table_dict)


def _exec(
    runner: WireSinkBrowserCommandRunner, cmd: Command | None = None, cancel: CancellationToken | None = None
) -> Any:
    return runner.execute_command(
        command=cmd or _press_cmd(),
        bundle_id=_BRAVE,
        window_id=f"{_BRAVE}:{_PID}:1",
        pid=_PID,
        mode="background",
        confirmed=False,
        cancel=cancel or CancellationToken(),
    )


# 1. Matching frame and table sequences pass immediately with 0 waits.
def test_1_matching_pair_immediate_pass() -> None:
    scope = make_public_search_scope(bundle_id=_BRAVE, url="https://www.youtube.com", query=_QUERY, timeout_s=15.0)
    sess = _Session(task_scope=scope)
    _push(sess, _table("t36", 36))
    runner = _counting_runner(sess)
    out = asyncio.run(_exec(runner))
    assert out.ok is True
    assert sess.gate_calls == 1
    assert len(sess.executed) == 1
    assert out.observed["focus_pair_waits"] == 0
    assert out.observed["focus_pair_frame_seq"] == 36
    assert out.observed["focus_pair_table_seq"] == 36
    assert out.observed["via"] == "ax-confirm"


# 2 & 3. Frame advances 36 -> 37, then unchanged heartbeat arrives; content_gen & content_seq stay at 36.
def test_2_3_frame_advances_then_unchanged_heartbeat() -> None:
    scope = make_public_search_scope(bundle_id=_BRAVE, url="https://www.youtube.com", query=_QUERY, timeout_s=15.0)
    sess = _Session(task_scope=scope)
    _push(sess, _table("t36", 36))
    gen_before = sess.elements.content_gen
    cseq_before = sess.elements.content_seq
    sess.ring.push(Frame(b"jpeg", 1400, 900, 1.4, seq=37, meta={"display": 1}), seq=37)
    runner = _counting_runner(sess, pair_timeout_s=0.4)

    async def _run() -> Any:
        task = asyncio.create_task(_exec(runner))
        await asyncio.sleep(0.03)
        sess.elements.receive({"unchanged": True, "table": "t36", "frame_seq": 37, "frame": [1400, 900]})
        return await task

    out = asyncio.run(_run())
    assert out.ok is True
    assert sess.elements.content_gen == gen_before
    assert sess.elements.content_seq == cseq_before == 36
    assert out.observed["focus_pair_waits"] >= 1
    assert out.observed["focus_pair_frame_seq"] == 37
    assert out.observed["focus_pair_table_seq"] == 37
    assert out.observed["focus_pair_heartbeat_advanced"] is True
    assert out.observed["focus_pair_table_changed"] is False
    assert sess.gate_calls == 1
    assert len(sess.executed) == 1


# 4. Actual AX content update increments content_gen and content_seq.
def test_4_content_update_increments_gen_and_cseq() -> None:
    sess = _Session()
    _push(sess, _table("t36", 36))
    g1, c1 = sess.elements.content_gen, sess.elements.content_seq
    _push(sess, _table("t37", 37))
    assert sess.elements.content_gen == g1 + 1
    assert sess.elements.content_seq == 37 and c1 == 36


# 5. Focus change arriving with frame 37 forces rejection (never reuses stale focus=True).
def test_5_focus_change_during_wait_rejected() -> None:
    scope = make_public_search_scope(bundle_id=_BRAVE, url="https://www.youtube.com", query=_QUERY, timeout_s=15.0)
    sess = _Session(task_scope=scope)
    _push(sess, _table("t36", 36, focused=True))
    sess.ring.push(Frame(b"jpeg", 1400, 900, 1.4, seq=37, meta={"display": 1}), seq=37)
    runner = _counting_runner(sess, pair_timeout_s=0.4)

    async def _run() -> Any:
        task = asyncio.create_task(_exec(runner))
        await asyncio.sleep(0.03)
        sess.elements.receive(_table("t36", 37, focused=False))
        return await task

    out = asyncio.run(_run())
    assert out.ok is False
    assert out.error.startswith("untrusted_focus:")
    assert sess.gate_calls == 0
    assert sess.executed == []


# 6. Frame advances and NO paired AX arrives -> focus_frame_pair_timeout.
def test_6_frame_advances_without_ax_times_out() -> None:
    scope = make_public_search_scope(bundle_id=_BRAVE, url="https://www.youtube.com", query=_QUERY, timeout_s=15.0)
    sess = _Session(task_scope=scope)
    _push(sess, _table("t36", 36))
    sess.ring.push(Frame(b"jpeg", 1400, 900, 1.4, seq=37, meta={"display": 1}), seq=37)
    runner = _counting_runner(sess, pair_timeout_s=0.06)
    out = asyncio.run(_exec(runner))
    assert out.ok is False
    assert "focus_frame_pair_timeout" in out.error
    assert sess.gate_calls == 0
    assert sess.executed == []


# 7. Stale focus evidence (wrong table / stale seq / missing focus / dimension mismatch) rejected immediately.
@pytest.mark.parametrize("kind", ["wrong_table", "stale_seq", "dim_mismatch", "missing_focus"])
def test_7_stale_focus_evidence_rejected_immediately(kind: str) -> None:
    scope = make_public_search_scope(bundle_id=_BRAVE, url="https://www.youtube.com", query=_QUERY, timeout_s=15.0)
    sess = _Session(task_scope=scope)
    if kind == "wrong_table":
        _push(sess, _table("t99", 36))
    elif kind == "stale_seq":
        _push(sess, _table("t36", 35))
        cmd = _press_cmd("t36", 36)
        runner = _counting_runner(sess, pair_timeout_s=0.4)
        out = asyncio.run(_exec(runner, cmd))
        assert out.ok is False and out.error.startswith("untrusted_focus:")
        assert sess.gate_calls == 0
        return
    elif kind == "dim_mismatch":
        sess.ring.push(Frame(b"jpeg", 1280, 720, 1.4, seq=36, meta={"display": 1}), seq=36)
        sess.elements.receive(_table("t36", 36, width=1400, height=900))
    else:
        _push(sess, _table("t36", 36, focused=None))

    runner = _counting_runner(sess, pair_timeout_s=0.4)
    out = asyncio.run(_exec(runner))
    assert out.ok is False
    assert out.error.startswith("untrusted_focus:")
    assert sess.gate_calls == 0
    assert sess.executed == []


# 8. Query changing during synchronization -> rejected before WireGate.
def test_8_query_change_during_wait_rejected() -> None:
    scope = make_public_search_scope(bundle_id=_BRAVE, url="https://www.youtube.com", query=_QUERY, timeout_s=15.0)
    sess = _Session(task_scope=scope)
    _push(sess, _table("t36", 36, value=_QUERY, focused=True))
    sess.ring.push(Frame(b"jpeg", 1400, 900, 1.4, seq=37, meta={"display": 1}), seq=37)
    runner = _counting_runner(sess, pair_timeout_s=0.4)

    async def _run() -> Any:
        task = asyncio.create_task(_exec(runner))
        await asyncio.sleep(0.03)
        sess.elements.receive(_table("t36", 37, value="tampered query", focused=True))
        return await task

    out = asyncio.run(_run())
    assert out.ok is False
    assert out.error.startswith("untrusted_focus:")
    assert sess.gate_calls == 0
    assert sess.executed == []


# 9. Target app / mode change during synchronization -> rejected before WireGate.
def test_9_target_change_during_wait_rejected() -> None:
    scope = make_public_search_scope(bundle_id=_BRAVE, url="https://www.youtube.com", query=_QUERY, timeout_s=15.0)
    sess = _Session(task_scope=scope)
    _push(sess, _table("t36", 36))
    sess.ring.push(Frame(b"jpeg", 1400, 900, 1.4, seq=37, meta={"display": 1}), seq=37)
    runner = _counting_runner(sess, pair_timeout_s=0.4)

    async def _run() -> Any:
        task = asyncio.create_task(_exec(runner))
        await asyncio.sleep(0.03)
        sess.target_app = "Google Chrome"
        sess.elements.receive({"unchanged": True, "table": "t36", "frame_seq": 37, "frame": [1400, 900]})
        return await task

    out = asyncio.run(_run())
    assert out.ok is False
    assert out.error.startswith("off_target_app:")
    assert sess.gate_calls == 0
    assert sess.executed == []


# 10. Cancellation while awaiting paired state propagates immediately.
def test_10_cancel_while_waiting_stops_immediately() -> None:
    scope = make_public_search_scope(bundle_id=_BRAVE, url="https://www.youtube.com", query=_QUERY, timeout_s=15.0)
    sess = _Session(task_scope=scope)
    _push(sess, _table("t36", 36))
    sess.ring.push(Frame(b"jpeg", 1400, 900, 1.4, seq=37, meta={"display": 1}), seq=37)
    runner = _counting_runner(sess, pair_timeout_s=1.0)
    ct = CancellationToken()

    async def _run() -> None:
        task = asyncio.create_task(_exec(runner, cancel=ct))
        await asyncio.sleep(0.03)
        ct.cancel()
        sess.elements.wake()
        with pytest.raises(CancellationError):
            await task

    asyncio.run(_run())
    assert sess.gate_calls == 0
    assert sess.executed == []


# 11. Disconnect / runner invalidation wakes waiter immediately via ElementStore.wake().
def test_11_disconnect_and_invalidation_stop_immediately() -> None:
    scope = make_public_search_scope(bundle_id=_BRAVE, url="https://www.youtube.com", query=_QUERY, timeout_s=15.0)
    sess = _Session(task_scope=scope)
    _push(sess, _table("t36", 36))
    sess.ring.push(Frame(b"jpeg", 1400, 900, 1.4, seq=37, meta={"display": 1}), seq=37)
    runner = _counting_runner(sess, pair_timeout_s=1.0)

    async def _run() -> Any:
        task = asyncio.create_task(_exec(runner))
        await asyncio.sleep(0.03)
        sess.ws = None
        sess.elements.wake()
        return await task

    out = asyncio.run(_run())
    assert out.ok is False
    assert out.error == "wire_disconnected"
    assert sess.gate_calls == 0
    assert sess.executed == []


# 12 & 13 & 15. Concurrent burst 36 -> 37 -> 38 converges cleanly; single WireGate pass, single submit, 0 extra typing.
def test_12_13_15_concurrent_burst_converges_single_submit() -> None:
    scope = make_public_search_scope(bundle_id=_BRAVE, url="https://www.youtube.com", query=_QUERY, timeout_s=15.0)
    sess = _Session(task_scope=scope)
    _push(sess, _table("t36", 36))
    sess.ring.push(Frame(b"jpeg", 1400, 900, 1.4, seq=37, meta={"display": 1}), seq=37)
    runner = _counting_runner(sess, pair_timeout_s=0.5)

    async def _run() -> Any:
        task = asyncio.create_task(_exec(runner))
        await asyncio.sleep(0.02)
        sess.elements.receive({"unchanged": True, "table": "t36", "frame_seq": 37, "frame": [1400, 900]})
        sess.ring.push(Frame(b"jpeg", 1400, 900, 1.42, seq=38, meta={"display": 1}), seq=38)
        await asyncio.sleep(0.02)
        sess.elements.receive({"unchanged": True, "table": "t36", "frame_seq": 38, "frame": [1400, 900]})
        return await task

    out = asyncio.run(_run())
    assert out.ok is True
    assert sess.gate_calls == 1
    assert len(sess.executed) == 1
    assert sess.executed[0]["line"] == "press return"
    assert sess.executed[0]["ax_only"] is True
    assert scope.remaining_submits() == 0
    assert out.observed["risk_tier"] == 1
    assert out.observed["authorization_source"] == "task_scope"


# 14. Frame advancing during WireGate finalize is caught by final synchronous check (never dispatched).
def test_14_post_finalize_race_never_dispatches() -> None:
    scope = make_public_search_scope(bundle_id=_BRAVE, url="https://www.youtube.com", query=_QUERY, timeout_s=15.0)
    sess = _Session(task_scope=scope)
    _push(sess, _table("t36", 36))
    runner = _counting_runner(sess)
    orig_finalize = runner.wire_gate.finalize

    async def _race_finalize(cmd: Command, v: Any) -> Any:
        res = await orig_finalize(cmd, v)
        sess.ring.push(Frame(b"jpeg", 1400, 900, 1.5, seq=37, meta={"display": 1}), seq=37)
        sess.elements.receive(_table("t37", 37, focused=False))
        return res

    runner.wire_gate.finalize = _race_finalize  # type: ignore[method-assign]
    out = asyncio.run(_exec(runner))
    assert out.ok is False
    assert "focus_frame_mismatch" in out.error
    assert sess.executed == []
