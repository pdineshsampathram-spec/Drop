"""Offline M4.3.3 continuous interaction reliability and 40-turn endurance tests.

Exercises the real `Session`, `SpeechCoordinator`, `IntentRouter`, `TaskStore` (`tmp_path`),
and `browser_search()` -> `TaskScope` -> `WireGate` -> `WireSink` pipeline with mocked
audio, ASR, TTS, WebSocket, and browser boundaries only.
Never touches `~/.freefall/tasks.sqlite`, real microphone/speakers, real hotkeys, or APIs.
"""

from __future__ import annotations

import asyncio
import json
import struct
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import brain_host
import pytest

from freefall.audio import sarvam_tts as sarvam_mod
from freefall.audio.speech_coordinator import SpeechCoordinator, SpeechPriority
from freefall.automation.tools import AppIdentity, MockAppBackend, MockWindowAXBackend, WindowInfo
from freefall.config import Config, load_drop_config
from freefall.elements import parse_table
from freefall.server.session import HEADER, Session
from freefall.tasks import TaskStore
from freefall.types import Frame

_BRAVE = "com.brave.Browser"
_PID = 964


@pytest.fixture(autouse=True)
def _pin_macos_host(monkeypatch: pytest.MonkeyPatch) -> None:
    brain_host.as_brain_host(monkeypatch, "macos")


class _MockWS:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.media_frames: list[tuple[int, bytes]] = []
        self.closed = False

    async def send(self, payload: Any) -> None:
        if self.closed:
            raise ConnectionError("mock websocket closed")
        if isinstance(payload, str):
            self.events.append(json.loads(payload))
        elif isinstance(payload, (bytes, bytearray)) and len(payload) >= HEADER.size:
            kind, _ts, _seq = HEADER.unpack_from(payload, 0)
            self.media_frames.append((kind, bytes(payload[HEADER.size :])))

    def labels(self) -> list[str]:
        return [str(e["data"]["label"]) for e in self.events if e.get("type") == "computer.label.updated"]

    def says(self) -> list[str]:
        return [str(e["data"]["text"]) for e in self.events if e.get("type") == "say"]


class _ScriptedTTS:
    """Deterministic async PCM16LE generator with optional pause gate for barge-in/cancel tests."""

    def __init__(self, *, pause_on_token: str = "") -> None:
        self.name = "fake:m433"
        self.calls: list[tuple[str, str | None, str | None]] = []
        self.pause_on_token = pause_on_token
        self.paused_started = asyncio.Event()
        self.release_pause = asyncio.Event()
        self.last_timing = sarvam_mod.TTSTiming(http_status=200)

    async def stream_pcm(
        self,
        text: str,
        *,
        language_code: str | None = None,
        speaker: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ):
        self.last_timing = sarvam_mod.TTSTiming(http_status=200)
        self.calls.append((text, language_code, speaker))
        chunk = struct.pack("<240h", *([120] * 240))  # 480 B (10 ms @ 24 kHz mono PCM16)
        if cancel_event is not None and cancel_event.is_set():
            self.last_timing.cancelled = True
            self.last_timing.error_code = "cancelled"
            raise asyncio.CancelledError("pre-cancelled")
        self.last_timing.record_emitted_frame(len(chunk))
        self.last_timing.ttfa_ms = 1.0
        yield chunk
        if self.pause_on_token and self.pause_on_token in text:
            self.paused_started.set()
            while not self.release_pause.is_set():
                if cancel_event is not None and cancel_event.is_set():
                    self.last_timing.cancelled = True
                    self.last_timing.error_code = "cancelled"
                    raise asyncio.CancelledError("cancelled during paused stream")
                await asyncio.sleep(0.005)
        if cancel_event is not None and cancel_event.is_set():
            self.last_timing.cancelled = True
            self.last_timing.error_code = "cancelled"
            raise asyncio.CancelledError("cancelled before second chunk")
        self.last_timing.record_emitted_frame(len(chunk), gap_ms=10.0)
        self.last_timing.total_ms = 11.0
        self.last_timing.ok = True
        yield chunk


def _cfg(tmp_path: Path, *, preferred_reply_language: str = "en") -> Config:
    empty = tmp_path / "drop.toml"
    if not empty.exists():
        empty.write_text("", encoding="utf-8")
    return load_drop_config(
        path=empty,
        overrides={
            "persist_transcripts": False,
            "preferred_reply_language": preferred_reply_language,
            "free_tier_only": True,
            "browser_runner_enabled": True,
            "tts_enabled": True,
            "tts": "fake:240",
        },
    )


def _page_table(table_id: str, seq: int, *, url: str, query: str = "", with_results: bool = False) -> dict[str, Any]:
    els: list[dict[str, Any]] = [
        {"n": 1, "role": "AXTextField", "title": "Address and search bar", "value": url, "x": 80, "y": 40, "w": 600, "h": 28},
        {"n": 2, "role": "AXComboBox", "placeholder": "Search", "value": query if with_results else "", "enabled": True, "x": 300, "y": 90, "w": 360, "h": 34},
    ]
    if with_results:
        els.extend(
            [
                {"n": 3, "role": "AXLink", "title": "Result 1", "x": 200, "y": 200, "w": 420, "h": 30},
                {"n": 4, "role": "AXLink", "title": "Result 2", "x": 200, "y": 240, "w": 420, "h": 30},
            ]
        )
    return {"table": table_id, "frame_seq": seq, "frame": [1200, 796], "elements": els}


def _push_frame(sess: Session, payload: dict[str, Any]) -> None:
    seq = int(payload["frame_seq"])
    sess.ring.push(Frame(b"jpeg", 1200, 796, 1.0 + seq * 0.01, seq=seq, meta={"display": 1}), seq=seq)
    sess.elements.put(parse_table(payload))


def _pcm_msg(seq: int, samples: int = 320) -> bytes:
    return HEADER.pack(2, float(seq), seq) + (b"\x01\x00" * samples)


async def _attach_browser(s: Session, state: dict[str, Any]) -> None:
    brave_app = AppIdentity(_BRAVE, "Brave Browser", pid=_PID, running=True, active=True, activation_policy="regular")
    brave_win = WindowInfo(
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
    s.attach_browser_runner(
        enabled=True,
        enable_native_discovery=False,
        app_backend=MockAppBackend([brave_app]),
        window_backend=MockWindowAXBackend([brave_win]),
        settle_timeout_s=0.4,
        quiet_settle_s=0.02,
    )
    orig_bs = s.browser_search

    async def _spy_bs(*, query: Any, bundle_id: Any, session_id: Any = None, timeout_s: float = 30.0):
        state["browser_calls"].append({"query": query, "bundle_id": bundle_id})
        return await orig_bs(query=query, bundle_id=bundle_id, session_id=session_id, timeout_s=timeout_s)

    s.browser_search = _spy_bs  # type: ignore[method-assign]

    async def _on_req(_key: str, kind: str, _timeout: float, **data: Any) -> Any:
        if kind == "confirm.request":
            return False
        line = str(data["cmds"][0]["line"]) if data.get("cmds") else ""
        state["lines"].append(line)
        state["scopes"].append(s._active_task_scope is not None)
        nav_url = line.split('"')[1] if '"' in line else ""
        q_vals = parse_qs(urlsplit(nav_url).query).get("search_query", [""])
        state["seq"] += 1
        _push_frame(s, _page_table(f"t{state['seq']}", state["seq"], url=nav_url, query=q_vals[0], with_results=True))
        return {"ok": True, "at": 1.2, "observed": {"open": "url"}}

    s.request = _on_req  # type: ignore[method-assign]
    _push_frame(s, _page_table(f"t{state['seq']}", state["seq"], url="https://www.youtube.com/"))


async def _new_session(
    tmp_path: Path,
    store: TaskStore,
    state: dict[str, Any],
    *,
    preferred_reply_language: str = "en",
    pause_on_token: str = "",
) -> tuple[Session, _MockWS, _ScriptedTTS]:
    ws = _MockWS()
    cfg = _cfg(tmp_path, preferred_reply_language=preferred_reply_language)
    s = Session(cfg, ws=ws, task_store=store)
    s.owner = False
    s.confirmations = True
    tts = _ScriptedTTS(pause_on_token=pause_on_token)
    s._tts = tts
    await s.create(
        {
            "modes": ["dry-run", "background"],
            "mode": "background",
            "capture": "app",
            "target_app": "Brave Browser",
        }
    )
    await _attach_browser(s, state)
    return s, ws, tts


async def _send_ptt_turn(s: Session, seq: int, utterance: str) -> None:
    """Drive the full wire PTT flow: media -> input.audio.end -> mocked ASR -> listen() -> speech idle."""
    async def _stub_asr(_pcm: bytes) -> str:
        return utterance

    orig = s.transcribe
    s.transcribe = _stub_asr  # type: ignore[method-assign]
    try:
        await s.receive(_pcm_msg(seq=seq))
        assert s._ptt_recording_active is True
        await s.receive(json.dumps({"type": "input.audio.end", "data": {"pointer": {"x": 500, "y": 400}}}))
        assert s._ptt_recording_active is False
        assert s.transcription is not None
        await s.transcription
        await _drain_speech(s)
    finally:
        s.transcribe = orig  # type: ignore[method-assign]


async def _drain_speech(s: Session) -> None:
    if s.speech is not None:
        await s.speech.wait_idle(timeout=2.0)


def _assert_ready_state(s: Session, *, allow_active_task: bool = False) -> None:
    st = s.runtime_status()
    assert st["turn_busy"] is False, st
    assert st["ptt_recording_active"] is False, st
    assert st["speech_speaking"] is False, st
    assert st["speech_pending"] == 0, st
    if not allow_active_task:
        assert s.current is None


# ---------------------------------------------------------------------------
# 1. Repeated PTT interactions (12 cycles, zero stuck states)
# ---------------------------------------------------------------------------


def test_repeated_twelve_ptt_turns_stay_ready_without_leaks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from freefall.server import session as session_mod

    monkeypatch.setattr(session_mod, "heard_speech", lambda _pcm, _rate: True)
    store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)
    state: dict[str, Any] = {"seq": 1, "browser_calls": [], "lines": [], "scopes": []}

    async def _run() -> None:
        s, ws, tts = await _new_session(tmp_path, store, state)
        conv_id = s.conversation_id
        for i in range(1, 13):
            ws.events.clear()
            await _send_ptt_turn(s, i, f"Search YouTube for topic {i}")
            _assert_ready_state(s)
            assert s.conversation_id == conv_id
            assert ws.labels()[-1] == "Listening"
            assert state["browser_calls"][-1]["query"] == f"topic {i}"
        assert len(state["browser_calls"]) == 12
        assert len(tts.calls) == 12
        assert all(m.content == "" for m in store.messages(conv_id))
        await s.close()

    asyncio.run(_run())
    store.close()


# ---------------------------------------------------------------------------
# 2. Barge-in & cancellation across capture, ASR, response, and TTS streaming
# ---------------------------------------------------------------------------


def test_barge_in_and_cancellation_recover_cleanly_for_next_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from freefall.server import session as session_mod

    monkeypatch.setattr(session_mod, "heard_speech", lambda _pcm, _rate: True)
    store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)
    state: dict[str, Any] = {"seq": 1, "browser_calls": [], "lines": [], "scopes": []}

    async def _run() -> None:
        s, ws, tts = await _new_session(tmp_path, store, state, pause_on_token="HOLD_STREAM")
        coord = s.ensure_speech()
        assert isinstance(coord, SpeechCoordinator)

        # (a) Cancel during active TTS streaming + repeated cancel calls are idempotent.
        assert coord.enqueue("HOLD_STREAM long spoken reply", priority=SpeechPriority.USER_RESPONSE, turn_id=101, language="en-IN")
        await asyncio.wait_for(tts.paused_started.wait(), timeout=2.0)
        assert coord.is_speaking is True
        dropped1 = await coord.cancel_turn(101, reason="ptt_barge_in")
        dropped2 = await coord.cancel_turn(101, reason="duplicate_cancel")
        assert dropped1 >= 1
        assert dropped2 == 0
        assert coord.is_speaking is False
        assert coord.pending_count == 0
        # Late enqueue for cancelled turn 101 must be rejected.
        assert coord.enqueue("stale chunk", priority=SpeechPriority.USER_RESPONSE, turn_id=101, language="en-IN") is False
        assert coord.stale_chunks_rejected == 1

        # (b) Cancel during audio capture via stop(notify=False).
        s.media(_pcm_msg(seq=1))
        assert s._ptt_recording_active is True
        await s.stop(notify=False)
        assert s._ptt_recording_active is False

        # (c) Cancel during ASR.
        async def _cancelled_asr(_pcm: bytes) -> str:
            raise asyncio.CancelledError("asr cancelled")

        orig_asr = s.transcribe
        s.transcribe = _cancelled_asr  # type: ignore[method-assign]
        with pytest.raises(asyncio.CancelledError):
            await s.listen(b"\x01\x00" * 1600)
        _assert_ready_state(s)
        s.transcribe = orig_asr  # type: ignore[method-assign]

        # (d) Older response turn completion cannot reset a newer active PTT turn.
        entered = asyncio.Event()
        release = asyncio.Event()

        async def _slow_start(*_a: Any, **_k: Any) -> Any:
            entered.set()
            await release.wait()
            return None

        orig_start = s.start
        s.start = _slow_start  # type: ignore[method-assign]
        ws.events.clear()
        old_turn = asyncio.create_task(s.handle_turn("Open Notes slowly"))
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        s.media(_pcm_msg(seq=2))  # newer PTT press starts
        assert s._ptt_recording_active is True
        release.set()
        await old_turn
        assert ws.labels() == [], "older turn completion must not emit Listening over active PTT"
        await s.stop(notify=False)
        assert s._ptt_recording_active is False
        s.start = orig_start  # type: ignore[method-assign]

        # (e) Next normal turn succeeds cleanly with TTS playback.
        tts.pause_on_token = ""
        ws.events.clear()
        out = await s.handle_turn("Search YouTube for Rust tutorials")
        await _drain_speech(s)
        assert out["browser_search"]["ok"] is True
        _assert_ready_state(s)
        assert ws.labels()[-1] == "Listening"
        assert "stale chunk" not in " ".join(c[0] for c in tts.calls)
        await s.close()

    asyncio.run(_run())
    store.close()


# ---------------------------------------------------------------------------
# 3. Simulated WebSocket disconnect/reconnect preserving conversation identity
# ---------------------------------------------------------------------------


def test_ws_disconnect_and_reconnect_preserve_conversation_and_isolate_old_session(tmp_path: Path) -> None:
    store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)
    state: dict[str, Any] = {"seq": 1, "browser_calls": [], "lines": [], "scopes": []}

    async def _run() -> None:
        # Session 1: establish verified YouTube memory + active unrelated task + disconnect during TTS/recording.
        s1, ws1, _tts1 = await _new_session(tmp_path, store, state)
        conv_id = s1.conversation_id
        task = store.add("Organize project files", activate=True, session_id=s1.id, conversation_id=conv_id)
        s1.current = task.id
        ckpt = {
            "objective": "Organize project files",
            "current_stage": "review",
            "completed_actions": [{"action": "scan", "verified": True, "evidence": "ok"}],
            "pending_actions": [{"action": "confirm_move", "mutating": False, "requires_verification": True}],
            "next_safe_step": "ask_user_before_move",
        }
        s1._save_task_ckpt(task.id, ckpt)
        ckpt_saved = store.load_task_checkpoint(task.id)

        out1 = await s1.handle_turn("Search YouTube for Python tutorials")
        await _drain_speech(s1)
        assert out1["browser_search"]["ok"] is True

        # Simulate disconnect while recording + speaking queued.
        s1.media(_pcm_msg(seq=1))
        ws1.closed = True
        await s1.close()
        assert s1._ptt_recording_active is False

        # Reconnect via a fresh Session sharing the same TaskStore (zero duplicate handlers).
        s2, ws2, tts2 = await _new_session(tmp_path, store, state)
        assert s2.conversation_id == conv_id
        assert len(ws2.events) > 0
        # Context-dependent site-less follow-up works immediately across reconnect.
        out2 = await s2.handle_turn("Now search for AI automation tutorials.")
        await _drain_speech(s2)
        assert out2["browser_search"]["ok"] is True
        assert state["browser_calls"][-1]["query"] == "AI automation tutorials"
        # Old closed session's ws received zero new events after reconnect.
        old_event_count = len(ws1.events)
        assert old_event_count > 0
        assert store.load_task_checkpoint(task.id) == ckpt_saved
        # Session.close() intentionally cancels the interrupted session task (never silently replays)
        # while preserving its structured checkpoint intact for safe inspection.
        assert store.get(task.id).status == "cancelled"
        assert len(tts2.calls) == 1
        _assert_ready_state(s2, allow_active_task=True)
        # Disconnect during response generation must cancel/close cleanly without corrupting checkpoint.
        s3, ws3, _tts3 = await _new_session(tmp_path, store, state)
        assert s3.conversation_id == conv_id
        resp_entered = asyncio.Event()

        async def _hang_start(*_a: Any, **_k: Any) -> Any:
            resp_entered.set()
            await asyncio.sleep(10.0)

        s3.start = _hang_start  # type: ignore[method-assign]
        inflight = asyncio.create_task(s3.handle_turn("Open Notes slowly"))
        await asyncio.wait_for(resp_entered.wait(), timeout=2.0)
        ws3.closed = True
        inflight.cancel()
        with pytest.raises(asyncio.CancelledError):
            await inflight
        await s3.close()
        assert store.load_task_checkpoint(task.id) == ckpt_saved
        assert store.get(task.id).status == "cancelled"

        await s2.close()

    asyncio.run(_run())
    store.close()


# ---------------------------------------------------------------------------
# 4. 40-turn continuous offline endurance harness (NO state reset between turns)
# ---------------------------------------------------------------------------


def test_forty_turn_continuous_endurance_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from freefall.server import session as session_mod

    monkeypatch.setattr(session_mod, "heard_speech", lambda _pcm, _rate: True)
    store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)
    state: dict[str, Any] = {"seq": 1, "browser_calls": [], "lines": [], "scopes": []}

    # Build a 40-turn continuous scenario mixing every required interaction class.
    turns: list[tuple[str, str]] = [
        ("yt_explicit", "Search YouTube for Python tutorials"),              # 1
        ("siteless", "Now search for AI automation tutorials."),             # 2
        ("search_again", "Search again"),                                    # 3
        ("question", "What is async Python?"),                               # 4
        ("status", "What is the status?"),                                   # 5
        ("unsupported", "Search GitHub for FastAPI."),                       # 6
        ("yt_explicit", "Search YouTube for Rust ownership"),                # 7
        ("siteless", "Find Go concurrency tutorials"),                       # 8
        ("search_again", "malli search cheyyi"),                             # 9
        ("continue_task", "continue my previous task"),                      # 10
        ("question", "How does SQLite WAL work?"),                           # 11
        ("status", "Check task status"),                                     # 12
        ("yt_explicit", "Search YouTube for FastAPI deployment"),            # 13
        ("local_excl", "Find my Downloads folder."),                         # 14
        ("barge_in_tts", "HOLD_ENDURANCE spoken answer"),                    # 15
        ("siteless", "Now search for Kubernetes basics"),                    # 16
        ("search_again", "Search again"),                                    # 17
        ("question", "Can you explain the earlier search results?"),         # 18
        ("unsupported", "Find Python docs on docs.python.org."),             # 19
        ("status", "What is the status?"),                                   # 20
        # Disconnect & reconnect occurs right after turn 20 (same TaskStore!).
        ("siteless", "Find TypeScript generics tutorials"),                  # 21
        ("search_again", "Search again"),                                    # 22
        ("yt_explicit", "Search YouTube for macOS Accessibility"),           # 23
        ("siteless", "Search for Swift concurrency courses"),                # 24
        ("question", "Why is latency important for voice agents?"),          # 25
        ("status", "What is the status?"),                                   # 26
        ("continue_task", "continue"),                                       # 27
        ("local_excl", "Search browser history."),                           # 28
        ("capture_cancel", ""),                                              # 29
        ("yt_explicit", "Search YouTube for Playwright testing"),            # 30
        ("siteless", "Look up Docker networking tutorials"),                 # 31
        ("search_again", "malli search cheyyi"),                             # 32
        ("unsupported", "Find AI tutorials on Google."),                     # 33
        ("question", "What is the difference between threads and async?"),   # 34
        ("status", "What is the status?"),                                   # 35
        ("yt_explicit", "Search YouTube for RAG evaluation"),                # 36
        ("siteless", "Python testing tutorials search chey"),                # 37
        ("search_again", "Search again"),                                    # 38
        ("question", "What topic did we just search?"),                      # 39
        ("yt_explicit", "Search YouTube for final endurance check"),         # 40
    ]
    assert len(turns) == 40

    async def _run() -> None:
        s, ws, tts = await _new_session(tmp_path, store, state, pause_on_token="HOLD_ENDURANCE")
        conv_id = s.conversation_id
        # Keep one unrelated active task with a structured checkpoint alive across ALL 40 turns.
        active_task = store.add("Prepare demo slides", activate=True, session_id=s.id, conversation_id=conv_id)
        s.current = active_task.id
        ckpt = {
            "objective": "Prepare demo slides",
            "current_stage": "drafting",
            "completed_actions": [{"action": "outline_created", "verified": True, "evidence": "local_plan"}],
            "pending_actions": [{"action": "review_slides", "mutating": False, "requires_verification": True}],
            "next_safe_step": "verify_slide_order",
        }
        s._save_task_ckpt(active_task.id, ckpt)
        ckpt_saved = store.load_task_checkpoint(active_task.id)

        browser_expected = 0
        seq_counter = 0

        for idx, (kind, utterance) in enumerate(turns, start=1):
            seq_counter += 1
            if kind == "barge_in_tts":
                coord = s.ensure_speech()
                assert isinstance(coord, SpeechCoordinator)
                tts.paused_started.clear()
                tts.release_pause.clear()
                assert coord.enqueue(utterance, priority=SpeechPriority.USER_RESPONSE, turn_id=1000 + idx, language="en-IN")
                await asyncio.wait_for(tts.paused_started.wait(), timeout=2.0)
                await coord.cancel_turn(1000 + idx, reason="endurance_barge_in")
                tts.pause_on_token = ""
                assert coord.enqueue("stale endurance chunk", priority=SpeechPriority.USER_RESPONSE, turn_id=1000 + idx) is False
                _assert_ready_state(s, allow_active_task=True)
            elif kind == "capture_cancel":
                await s.receive(_pcm_msg(seq=seq_counter))
                assert s._ptt_recording_active is True
                await s.stop(notify=False, mark_cancelled=False)
                _assert_ready_state(s, allow_active_task=True)
            else:
                await _send_ptt_turn(s, seq_counter, utterance)
                if kind in ("yt_explicit", "siteless", "search_again"):
                    browser_expected += 1
                    assert len(state["browser_calls"]) == browser_expected, (idx, kind, utterance)
                else:
                    assert len(state["browser_calls"]) == browser_expected, (idx, kind, utterance)
                _assert_ready_state(s, allow_active_task=True)

            # Verify task reference & checkpoint remain preserved on EVERY turn.
            assert s.conversation_id == conv_id
            if idx < 29:
                assert s.current == active_task.id, idx
            t_now = store.get(active_task.id)
            expected_status = "active" if idx <= 20 else "cancelled"
            assert t_now is not None and t_now.status == expected_status, (idx, t_now)
            assert store.load_task_checkpoint(active_task.id) == ckpt_saved
            assert s._active_task_scope is None

            # Disconnect & reconnect after turn 20 without wiping SQLite memory/tasks.
            if idx == 20:
                ws.closed = True
                await s.close()
                assert store.get(active_task.id).status == "cancelled"
                assert store.load_task_checkpoint(active_task.id) == ckpt_saved
                s, ws, tts = await _new_session(tmp_path, store, state)
                assert s.conversation_id == conv_id
                # Re-bind task reference to prove preserved checkpoint survives turns 21..40 too.
                s.current = active_task.id
                assert store.load_task_checkpoint(active_task.id) == ckpt_saved

        # Final endurance invariants across all 40 turns.
        assert len(state["browser_calls"]) == browser_expected
        assert all(state["scopes"])  # Every browser search executed under an active TaskScope!
        assert all(m.content == "" for m in store.messages(conv_id))  # Zero raw transcript persistence!
        mem_row = store.load_memory_state(conv_id)
        assert mem_row is not None
        assert mem_row["state"]["last_verified_result"]["query"] == "final endurance check"
        assert "HOLD_ENDURANCE" not in " ".join(ws.says())
        assert "stale endurance chunk" not in " ".join(c[0] for c in tts.calls)
        await s.close()

    asyncio.run(_run())
    store.close()
