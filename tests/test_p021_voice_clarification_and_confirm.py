"""Offline P0.2.1 tests: voice-first clarification, spoken confirmation, and safety invariants.

Mocks audio playback / TTS transport (`Session.speak` / `emit_media`) and ASR
metadata (`SarvamTranscript`). Never claims physical speaker or microphone
verification; proves real production `Session.handle_turn()`, `Session._say_reply()`,
`SpeechCoordinator`, `WireGate.ask()`, and `Session.resolve_voice_confirmation()`
callbacks are wired end-to-end.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any
from urllib.parse import parse_qs, urlsplit

import brain_host
import pytest

from freefall.audio.speech_coordinator import SpeechCoordinator
from freefall.automation.tools import AppIdentity, MockAppBackend, MockWindowAXBackend, WindowInfo
from freefall.commands import Command, parse_line
from freefall.config import Config, load_drop_config
from freefall.elements import parse_table
from freefall.safety.gate import Verdict
from freefall.server import session as session_mod
from freefall.server.dispatch import WireGate
from freefall.server.session import Session
from freefall.types import Frame

_BRAVE = "com.brave.Browser"
_PID = 964
_QUERY = "AI agent automation tutorials"


@pytest.fixture(autouse=True)
def _pin_macos_host(monkeypatch: pytest.MonkeyPatch) -> None:
    brain_host.as_brain_host(monkeypatch, "macos")


class _MockWS:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.media: list[bytes] = []

    async def send(self, payload: Any) -> None:
        if isinstance(payload, bytes):
            self.media.append(payload)
        else:
            self.events.append(json.loads(payload))

    def events_of(self, kind: str) -> list[dict[str, Any]]:
        return [e["data"] for e in self.events if e["type"] == kind]


@dataclass(frozen=True)
class _FakeTranscriptMeta:
    text: str
    language_code: str = "en-IN"
    language_probability: float | None = 0.95
    confidence: float | None = 0.95
    script_hint: str | None = None


def _cfg(tmp_path: Any, **overrides: Any) -> Config:
    empty = tmp_path / "drop.toml"
    if not empty.exists():
        empty.write_text("", encoding="utf-8")
    return load_drop_config(
        path=empty,
        overrides={
            "persist_transcripts": False,
            "browser_runner_enabled": True,
            "tts_enabled": True,
            "tts": "sarvam:bulbul:v4-flash",
            **overrides,
        },
    )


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


def _push(sess: Session, payload: dict[str, Any]) -> None:
    seq = int(payload["frame_seq"])
    sess.ring.push(Frame(b"jpeg", 1200, 796, 1.0 + seq * 0.01, seq=seq, meta={"display": 1}), seq=seq)
    sess.elements.put(parse_table(payload))


class _FakeTTS:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.cancelled: list[str] = []

    async def stream_pcm(self, text: str, *, language_code: str, speaker: str, cancel_event: asyncio.Event):
        self.calls.append({"text": text, "language_code": language_code, "speaker": speaker})
        if cancel_event.is_set():
            self.cancelled.append(text)
            return
        yield b"\x00\x01" * 160


async def _make_session(
    tmp_path: Any,
    *,
    preferred_reply_language: str = "auto",
    target_app: str | None = "Brave Browser",
    tts_delay_s: float = 0.0,
) -> tuple[Session, _MockWS, dict[str, Any]]:
    ws = _MockWS()
    s = Session(_cfg(tmp_path, preferred_reply_language=preferred_reply_language), ws=ws)
    s.owner = False
    s.confirmations = True
    create_data: dict[str, Any] = {"modes": ["dry-run", "background"], "mode": "background", "capture": "app"}
    if target_app is not None:
        create_data["target_app"] = target_app
    await s.create(create_data)
    s.attach_browser_runner(
        enabled=True,
        enable_native_discovery=False,
        app_backend=MockAppBackend([_brave_app()]),
        window_backend=MockWindowAXBackend([_brave_win()]),
        settle_timeout_s=0.4,
        quiet_settle_s=0.02,
    )

    state: dict[str, Any] = {
        "tts_calls": [],
        "tts_cancelled": [],
        "browser_search_calls": [],
        "lines": [],
        "seq": 1,
    }

    async def _speak_fn(text: str, lang: str, cancel_event: asyncio.Event) -> bool:
        state["tts_calls"].append({"text": text, "lang": lang})
        if tts_delay_s > 0:
            try:
                await asyncio.sleep(tts_delay_s)
            except asyncio.CancelledError:
                state["tts_cancelled"].append(text)
                raise
        if cancel_event.is_set():
            state["tts_cancelled"].append(text)
            return False
        return True

    s.speech = SpeechCoordinator(_speak_fn)
    s._tts = _FakeTTS()

    orig_bs = s.browser_search

    async def _spy_bs(*, query: Any, bundle_id: Any, session_id: Any = None, timeout_s: float = 30.0):
        state["browser_search_calls"].append({"query": query, "bundle_id": bundle_id})
        return await orig_bs(query=query, bundle_id=bundle_id, session_id=session_id, timeout_s=timeout_s)

    s.browser_search = _spy_bs  # type: ignore[method-assign]

    orig_request = s.request

    async def _on_req(key: str, kind: str, timeout: float, **data: Any) -> Any:
        if kind == "confirm.request":
            return await orig_request(key, kind, timeout, **data)
        line = str(data["cmds"][0]["line"]) if data.get("cmds") else ""
        state["lines"].append(line)
        nav_url = line.split('"')[1] if '"' in line else ""
        q_vals = parse_qs(urlsplit(nav_url).query).get("search_query", [""])
        state["seq"] += 1
        _push(s, _page_table(f"t{state['seq']}", state["seq"], url=nav_url, query=q_vals[0], with_results=True))
        return {"ok": True, "at": 1.2, "observed": {"open": "url"}}

    s.request = _on_req  # type: ignore[method-assign]
    _push(s, _page_table("t1", 1, url="https://www.youtube.com/"))
    return s, ws, state


async def _drain_speech(s: Session) -> None:
    if s.speech is None:
        return
    await asyncio.sleep(0.05)
    await s.speech.wait_until_stopped(timeout=1.0)
    await asyncio.sleep(0.02)


# 1. EN / Telugu / Tenglish clarification speaks through TTS and continues the pending YouTube search.
@pytest.mark.parametrize(
    ("first", "expected_lang", "expected_tts_lang"),
    [
        ("Search YouTube.", "en", "en-IN"),
        ("యూట్యూబ్‌లో వెతుకు.", "te", "te-IN"),
        ("YouTube lo search cheyyi.", "mixed", "te-IN"),
    ],
)
def test_clarification_speaks_via_tts_and_continues_pending_search(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    first: str,
    expected_lang: str,
    expected_tts_lang: str,
) -> None:
    monkeypatch.setattr(session_mod, "get_provider", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("no LLM")))

    async def _run() -> None:
        s, ws, st = await _make_session(tmp_path)
        r1 = await s.handle_turn(first)
        await _drain_speech(s)

        assert r1["decision"]["category"] == "clarification_required"
        assert r1["pending_clarification"] is True
        assert r1["expects_reply"] is True
        assert r1["reply_language"] == expected_lang
        assert r1["tts_language"] == expected_tts_lang
        # Real TTS callback invoked with the exact synchronized prompt.
        assert len(st["tts_calls"]) == 1
        assert st["tts_calls"][0]["lang"] == expected_tts_lang
        assert st["tts_calls"][0]["text"] == r1["reply"]
        assert ws.events_of("say")[-1]["text"] == r1["reply"]
        assert st["browser_search_calls"] == []

        # User answers with the query; original pending search continues exactly once.
        r2 = await s.handle_turn(f"{_QUERY}.")
        await _drain_speech(s)

        assert r2["reply_language"] == expected_lang
        assert r2["browser_search"]["ok"] is True
        assert r2["browser_search"]["results_verified"] is True
        assert len(st["browser_search_calls"]) == 1
        assert st["browser_search_calls"][0]["query"] == _QUERY
        assert len(st["lines"]) == 1
        assert len(st["tts_calls"]) == 2
        assert _QUERY in st["tts_calls"][1]["text"]
        assert s._pending_clarification is None
        await s.close()

    asyncio.run(_run())


def test_ambiguous_clarification_reasks_once_then_safely_cancels(tmp_path: Any) -> None:
    async def _run() -> None:
        s, _ws, st = await _make_session(tmp_path)
        r1 = await s.handle_turn("YouTube lo search cheyyi.")
        assert r1["pending_clarification"] is True
        r2 = await s.handle_turn("something")
        assert r2["pending_clarification"] is True
        r3 = await s.handle_turn("it")
        await _drain_speech(s)
        assert r3["pending_clarification"] is False
        assert r3["decision"]["routing_reason"] == "clarification_cancelled_ambiguous"
        assert s._pending_clarification is None
        assert st["browser_search_calls"] == []
        assert len(st["tts_calls"]) == 3
        await s.close()

    asyncio.run(_run())


def test_status_question_does_not_cancel_pending_clarification_or_task(tmp_path: Any) -> None:
    async def _run() -> None:
        s, _ws, st = await _make_session(tmp_path)
        active = s.tasks.add("Research AI", activate=True)
        await s.handle_turn("YouTube lo search cheyyi.")
        assert s._pending_clarification is not None
        r_status = await s.handle_turn("What is the status of my YouTube search?")
        assert r_status["decision"]["category"] == "task_control"
        assert s._pending_clarification is not None
        assert s.tasks.get(active.id).status != "cancelled"
        assert st["browser_search_calls"] == []
        await s.close()

    asyncio.run(_run())


# 2. WireGate.ask() speaks concise prompt AND emits confirm.request UI card without duplicating.
@pytest.mark.parametrize(
    ("pref_lang", "approve_phrase", "expected_tts_lang"),
    [
        ("en", "Yes, proceed.", "en-IN"),
        ("mixed", "Avunu, continue cheyyi.", "te-IN"),
        ("te", "అవును, కొనసాగించు.", "te-IN"),
    ],
)
def test_wire_gate_ask_speaks_and_allows_explicit_tier2_voice_approval(
    tmp_path: Any,
    pref_lang: str,
    approve_phrase: str,
    expected_tts_lang: str,
) -> None:
    async def _run() -> None:
        s, ws, st = await _make_session(tmp_path, preferred_reply_language=pref_lang)
        s.cmd_id = "cmd_t2_1"
        gate = WireGate(s, None)
        cmd = Command(verb="el_press", args={"element": {"n": 2, "role": "AXButton", "title": "Help"}}, raw="press #2")
        verdict = Verdict("confirm", "open public help panel", 0.5, 1, "test", force=False)

        ask_task = asyncio.create_task(gate.ask(cmd, verdict))
        await asyncio.sleep(0.08)

        confirms = ws.events_of("confirm.request")
        assert len(confirms) == 1
        says = ws.events_of("say")
        assert len(says) == 1
        assert len(st["tts_calls"]) == 1
        assert st["tts_calls"][0]["lang"] == expected_tts_lang
        assert st["tts_calls"][0]["text"] == says[0]["text"]

        # Approve explicitly through handle_turn() -> resolve_voice_confirmation().
        r = await s.handle_turn(approve_phrase, transcript_meta=_FakeTranscriptMeta(approve_phrase, confidence=0.96))
        approved = await ask_task
        await _drain_speech(s)

        assert approved is True
        assert r["voice_confirmation"]["authorized"] is True
        assert r["voice_confirmation"]["confirm_id"] == confirms[0]["confirm_id"]
        assert s._pending_confirmations[confirms[0]["confirm_id"]]["source"] == "voice"
        assert s.active_pending_confirmations() == []
        await s.close()

    asyncio.run(_run())


@pytest.mark.parametrize(
    "deny_phrase",
    ["No, cancel.", "Vaddu, cancel cheyyi.", "లేదు, ఆపేయి."],
)
def test_wire_gate_ask_denies_on_explicit_voice_no(tmp_path: Any, deny_phrase: str) -> None:
    async def _run() -> None:
        s, ws, st = await _make_session(tmp_path, preferred_reply_language="mixed")
        s.cmd_id = "cmd_deny"
        gate = WireGate(s, None)
        ask_task = asyncio.create_task(
            gate.ask(
                Command(verb="el_press", args={"element": {"n": 2, "role": "AXButton", "title": "Tab"}}, raw="press #2"),
                Verdict("confirm", "navigate tab", 0.5, 1, "test", force=False),
            )
        )
        await asyncio.sleep(0.08)
        assert len(ws.events_of("confirm.request")) == 1
        assert len(st["tts_calls"]) == 1

        r = await s.handle_turn(deny_phrase)
        approved = await ask_task
        assert approved is False
        assert r["voice_confirmation"]["decision"] == "deny"
        assert r["voice_confirmation"]["authorized"] is False
        await s.close()

    asyncio.run(_run())


# 3. Tier 3 destructive/financial/security confirmations MUST NOT accept spoken approval.
@pytest.mark.parametrize(
    ("cmd_line", "reason", "force"),
    [
        ("press cmd+delete", "Move selected file to Trash", False),
        ("press return", "credential password submission", True),
        ("press return", "confirm bank payment transfer", False),
    ],
)
def test_tier3_confirmation_rejects_spoken_approval_and_allows_voice_deny(
    tmp_path: Any,
    cmd_line: str,
    reason: str,
    force: bool,
) -> None:
    async def _run() -> None:
        s, ws, _st = await _make_session(tmp_path, preferred_reply_language="en")
        s.cmd_id = "cmd_t3"
        gate = WireGate(s, None)
        ask_task = asyncio.create_task(
            gate.ask(parse_line(cmd_line), Verdict("confirm", reason, 0.9, 1, "test", force=force))
        )
        await asyncio.sleep(0.08)

        cid = ws.events_of("confirm.request")[0]["confirm_id"]
        assert s._pending_confirmations[cid]["risk_tier"] == 3
        assert s._pending_confirmations[cid]["voice_approval_allowed"] is False

        # Spoken affirmative MUST be rejected; confirmation stays pending!
        r_yes = await s.handle_turn("Yes, proceed.")
        assert r_yes["voice_confirmation"]["ok"] is False
        assert r_yes["voice_confirmation"]["authorized"] is False
        assert r_yes["voice_confirmation"]["reason"] == "tier3_requires_ui_confirmation"
        assert not ask_task.done()

        # Spoken negative may still safely cancel/deny!
        r_no = await s.handle_turn("No, cancel.")
        assert r_no["voice_confirmation"]["decision"] == "deny"
        assert await ask_task is False
        await s.close()

    asyncio.run(_run())


# 4. Reject low-confidence, ambiguous, expired, unauthorized, cross-session, and stale confirmations.
def test_voice_confirmation_security_rejections(tmp_path: Any) -> None:
    async def _run() -> None:
        s, ws, _st = await _make_session(tmp_path, preferred_reply_language="en")

        # Unauthorized response with NO pending confirmation.
        no_pending = s.resolve_voice_confirmation("Yes, proceed.")
        assert no_pending["ok"] is False and no_pending["authorized"] is False
        assert no_pending["reason"] == "no_pending_confirmation"

        s.cmd_id = "cmd_sec"
        gate = WireGate(s, None)
        ask_task = asyncio.create_task(
            gate.ask(
                Command(verb="el_press", args={"element": {"n": 2, "role": "AXButton", "title": "Settings"}}, raw="press #2"),
                Verdict("confirm", "open settings view", 0.5, 1, "test", force=False),
            )
        )
        await asyncio.sleep(0.08)
        cid = ws.events_of("confirm.request")[0]["confirm_id"]

        # Cross-session rejection.
        cross = s.resolve_voice_confirmation("Yes, proceed.", session_id="s_other_session", confirm_id=cid)
        assert cross["authorized"] is False and cross["reason"] == "session_mismatch"

        # Ambiguous / unrelated speech / question never authorizes.
        for phrase in ("maybe later", "yes what is this?", "hello there", "avunu kani vaddu"):
            amb = s.resolve_voice_confirmation(phrase)
            assert amb["authorized"] is False
            assert not ask_task.done()

        # Low-confidence ASR rejected.
        low = s.resolve_voice_confirmation(
            "Yes, proceed.",
            transcript_meta=_FakeTranscriptMeta("Yes, proceed.", confidence=0.42, language_probability=0.42),
        )
        assert low["authorized"] is False and low["reason"] == "low_confidence"
        assert not ask_task.done()

        # Stale action cmd_id mismatch rejected.
        s.cmd_id = "cmd_newer_action"
        stale = s.resolve_voice_confirmation("Yes, proceed.", confirm_id=cid)
        assert stale["authorized"] is False and stale["reason"] == "stale_action"
        s.cmd_id = "cmd_sec"

        # Expired confirmation rejected and resolved to None/False.
        s._pending_confirmations[cid]["expires_at"] = s.clock.now() - 1.0
        exp = s.resolve_voice_confirmation("Yes, proceed.", confirm_id=cid)
        assert exp["authorized"] is False and exp["reason"] == "expired"
        assert await ask_task is False
        await s.close()

    asyncio.run(_run())


# 5. Cancellation during spoken confirmation stops speech cleanly and resolves to False (no overlap).
def test_cancellation_during_confirmation_speech_stops_prompt(tmp_path: Any) -> None:
    async def _run() -> None:
        s, _ws, st = await _make_session(tmp_path, preferred_reply_language="en", tts_delay_s=2.0)
        s.cmd_id = "cmd_cancel_speech"
        gate = WireGate(s, None)
        ask_task = asyncio.create_task(
            gate.ask(
                Command(verb="el_press", args={"element": {"n": 2, "role": "AXButton", "title": "Helper"}}, raw="press #2"),
                Verdict("confirm", "open helper view", 0.5, 1, "test", force=False),
            )
        )
        await asyncio.sleep(0.08)
        assert len(st["tts_calls"]) == 1

        # Stopping the session interrupts speech AND cancels the pending confirmation cleanly.
        await s.stop(notify=False)
        assert await ask_task is False
        assert s.active_pending_confirmations() == []
        assert len(st["tts_cancelled"]) >= 1
        await s.close()

    asyncio.run(_run())


# 6. Sarvam codemix regression tests: hybrid EN-verb + Telugu-aux, cheyyandi, comma after lo/లో, trailing please.
@pytest.mark.parametrize(
    "utterance",
    [
        "YouTube lo search చేయండి.",
        "YouTube lo search చేయి.",
        "YouTube lo search చెయ్.",
        "YouTube లో search చెయ్యి.",
        "YouTubeలో search చేయి",
        "యూట్యూబ్‌లో search చేయి.",
        "యూట్యూబ్ లో search చేయి.",
        "YouTube lo search cheyyi please",
        "YouTube lo search cheyyandi",
        "YouTube lo search cheyyandi please.",
        "YouTube lo, search cheyyi.",
        "YouTube లో, search చేయి.",
    ],
)
def test_sarvam_codemix_ambiguous_youtube_variants_clarify_and_speak(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    utterance: str,
) -> None:
    monkeypatch.setattr(session_mod, "get_provider", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("no LLM")))

    async def _run() -> None:
        s, _ws, st = await _make_session(tmp_path, preferred_reply_language="mixed")
        r = await s.handle_turn(utterance)
        await _drain_speech(s)
        assert r["decision"]["category"] == "clarification_required"
        assert r["pending_clarification"] is True
        assert r["expects_reply"] is True
        assert st["browser_search_calls"] == []
        assert len(st["tts_calls"]) == 1
        assert st["tts_calls"][0]["lang"] == "te-IN"
        await s.close()

    asyncio.run(_run())


@pytest.mark.parametrize(
    ("utterance", "expected_query"),
    [
        ("YouTube lo AI agents search చేయి.", "AI agents"),
        ("YouTube లో, Python 3.12 search చెయ్యి.", "Python 3.12"),
        ("YouTube lo Node.js search చేయండి please.", "Node.js"),
        ("యూట్యూబ్‌లో AI agent automation tutorials search cheyyandi.", "AI agent automation tutorials"),
    ],
)
def test_sarvam_codemix_query_variants_preserve_query(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    utterance: str,
    expected_query: str,
) -> None:
    monkeypatch.setattr(session_mod, "get_provider", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("no LLM")))

    async def _run() -> None:
        s, _ws, st = await _make_session(tmp_path, preferred_reply_language="mixed")
        r = await s.handle_turn(utterance)
        await _drain_speech(s)
        assert len(st["browser_search_calls"]) == 1
        assert st["browser_search_calls"][0]["query"] == expected_query
        assert r["browser_search"]["ok"] is True
        await s.close()

    asyncio.run(_run())


@pytest.mark.parametrize(
    "question",
    [
        "YouTube lo search cheyyi?",
        "YouTube lo search ela cheyyali?",
        "YouTube ante enti?",
        "YouTube gurinchi cheppu.",
        "యూట్యూబ్‌లో ఎలా వెతకాలి?",
    ],
)
def test_sarvam_codemix_questions_stay_rejected_from_browser(question: str) -> None:
    from freefall.automation.voice_map import parse_youtube_search_request

    assert parse_youtube_search_request(question) is None


def test_non_sensitive_telemetry_excludes_transcripts_and_logs_tts_status(
    tmp_path: Any,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from freefall.audio.sarvam_tts import SarvamTTSError

    async def _run() -> None:
        s, _ws, _st = await _make_session(tmp_path, preferred_reply_language="mixed")
        secret_like = "YouTube lo search చేయి."
        await s.handle_turn(secret_like)
        err_coord = SpeechCoordinator(
            lambda _t, _l, _c: (_ for _ in ()).throw(SarvamTTSError("secret body text", code="tts_http", status=429)),
            on_error=lambda kind, cls, status: session_mod.log(
                f"tts_error: kind={kind} cls={cls} status={status if status is not None else 'none'}"
            ),
        )
        err_coord.enqueue("hello")
        await asyncio.sleep(0.05)
        await err_coord.close()
        await s.close()

    asyncio.run(_run())
    err_out = capsys.readouterr().err
    assert "turn: category=clarification_required lang=mixed yt=ambiguous clarification=True exc=none" in err_out
    assert "tts_error: kind=progress cls=SarvamTTSError status=429" in err_out
    assert "YouTube lo search" not in err_out
    assert "secret body text" not in err_out


# 7. Order-independent slot-based codemix YouTube search coverage (zero fallthrough to MissingKey).
@pytest.mark.parametrize(
    "utterance",
    [
        "YouTube lo search cheyyi",
        "YouTube lo search cheyi",
        "YouTube lo search cheyyandi",
        "YouTube lo search cheyu.",
        "YouTube lo search chesey",
        "YouTube లో search చేయు.",
        "YouTube lo search చేయి",
        "YouTube లో search చేయి",
        "YouTubeలో search చెయ్యి",
        "YouTube lo search చెయ్యండి",
        "YouTube search cheyyi",
        "YouTube search చేయి",
        "Open YouTube search cheyyi",
        "Search cheyyi YouTube lo",
        "యూట్యూబ్‌లో శోధించు.",
        "యుట్యూబ్‌లో search చేయి.",
        "you tube lo search cheyyi",
        "YouTube\u00a0lo, search\u200c చెయ్యి please!",
        "Hey DROP, can you search YouTube please",
    ],
)
def test_slot_based_incomplete_youtube_commands_never_fall_through_to_missing_key(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    utterance: str,
) -> None:
    monkeypatch.setattr(session_mod, "get_provider", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("no LLM")))

    async def _run() -> None:
        s, _ws, st = await _make_session(tmp_path, preferred_reply_language="mixed")

        async def _forbid_start(*_a: Any, **_k: Any) -> Any:
            raise AssertionError("incomplete YouTube search must never fall through to start()/MissingKey")

        s.start = _forbid_start  # type: ignore[method-assign]
        r = await s.handle_turn(utterance)
        await _drain_speech(s)
        assert r["decision"]["category"] == "clarification_required"
        assert r["decision"]["routing_reason"] == "youtube_search_missing_query"
        assert r["pending_clarification"] is True
        assert st["browser_search_calls"] == []
        assert len(st["tts_calls"]) == 1
        await s.close()

    asyncio.run(_run())


@pytest.mark.parametrize(
    ("utterance", "expected_query"),
    [
        ("YouTube lo Python 3.12 search cheyu.", "Python 3.12"),
        ("YouTube లో Node.js search చెయ్యండి please.", "Node.js"),
        ("YouTube lo AI/ML tutorials search chesey.", "AI/ML tutorials"),
        ("యూట్యూబ్‌లో C++ tutorials శోధించు.", "C++ tutorials"),
    ],
)
def test_expanded_aux_verbs_preserve_exact_query(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    utterance: str,
    expected_query: str,
) -> None:
    monkeypatch.setattr(session_mod, "get_provider", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("no LLM")))

    async def _run() -> None:
        s, _ws, st = await _make_session(tmp_path, preferred_reply_language="mixed")
        r = await s.handle_turn(utterance)
        await _drain_speech(s)
        assert len(st["browser_search_calls"]) == 1
        assert st["browser_search_calls"][0]["query"] == expected_query
        assert r["browser_search"]["ok"] is True
        await s.close()

    asyncio.run(_run())


@pytest.mark.parametrize(
    "utterance",
    [
        "How do I search YouTube?",
        "What is YouTube?",
        "Explain YouTube search algorithm.",
        "Tell me about YouTube Premium.",
        "Open YouTube.",
        "YouTube search history",
        "YouTube search settings",
        "What is the status of my YouTube search?",
        "YouTube gurinchi cheppu.",
        "YouTube lo search ela cheyyali?",
        "యూట్యూబ్‌లో ఎలా వెతకాలి?",
    ],
)
def test_negative_questions_bare_open_and_status_never_clarify_or_search(utterance: str) -> None:
    from freefall.automation.voice_map import parse_youtube_search_request

    assert parse_youtube_search_request(utterance) is None


def test_finally_telemetry_logs_structural_metadata_on_missing_key(
    tmp_path: Any,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from freefall.server.dispatch import MissingKey

    out: dict[str, Any] = {}

    async def _run() -> None:
        nonlocal out
        s, _ws, _st = await _make_session(tmp_path, preferred_reply_language="mixed")

        async def _raise_missing(*_a: Any, **_k: Any) -> Any:
            raise MissingKey("gemini", "GEMINI_API_KEY")

        s.start = _raise_missing  # type: ignore[method-assign]
        out = await s.handle_turn("Open Notes secretly")
        await s.close()

    asyncio.run(_run())
    err_out = capsys.readouterr().err
    assert "missing_key: vendor=gemini" in err_out
    assert "turn: category=desktop_action lang=mixed yt=none clarification=False exc=MissingKey" in err_out
    assert "tok=3 te=0 en=1 q=0 has_yt=0 has_sv=0 has_aux=0" in err_out
    assert "Open Notes" not in err_out
    assert "secretly" not in err_out
    assert out["task"] is None
    assert "MissingKey" not in out["reply"]
    assert "GEMINI_API_KEY" not in out["reply"]
    assert "That did not work" not in out["reply"]


# 8. Clean user-facing/spoken YouTube search failure messages & continuation telemetry (no raw codes or query leaks).
@pytest.mark.parametrize(
    ("stage", "code"),
    [
        ("frame", "no_frame_available"),
        ("frame", "element_table_missing"),
        ("frame", "stale_frame"),
        ("frame", "frames_held"),
        ("discover", "window_not_found"),
        ("authorize", "off_target_app"),
        ("authorize", "no_target_app"),
        ("authorize", "confirmation_required"),
        ("authorize", "user_denied"),
        ("authorize", "sensitive_query_refused"),
        ("authorize", "wire_gate_denied"),
        ("authorize", "browser_runner_disabled"),
        ("authorize", "voice_only_refused"),
        ("authorize", "guide_mode_refused"),
        ("authorize", "drive_consent_required"),
        ("authorize", "mode_refused"),
        ("authorize", "session_mismatch"),
        ("authorize", "session_busy"),
        ("navigate", "nav_redirect_rejected"),
        ("navigate", "search_verification_timeout"),
        ("verify", "verification_failed"),
        ("timeout", "timeout"),
        ("cancelled", "cancelled"),
        ("weird_stage", "some_unknown_internal_code"),
        ("", ""),
    ],
)
@pytest.mark.parametrize("lang", ["en", "te", "mixed"])
def test_youtube_search_failure_messages_hide_raw_codes_and_never_claim_success(
    stage: str,
    code: str,
    lang: str,
) -> None:
    from freefall.automation.feedback import format_youtube_search_reply

    msg = format_youtube_search_reply(
        _QUERY,
        {"ok": False, "stage": stage, "error_code": code},
        lang=lang,  # type: ignore[arg-type]
    )
    assert msg.strip() != ""
    assert "(" not in msg and ")" not in msg  # no raw `(stage: code)` wrapper
    if code and code != "cancelled":
        assert code not in msg
    elif code == "cancelled":
        assert f": {code}" not in msg and f"({code}" not in msg
    if stage:
        assert f"{stage}:" not in msg
        assert f"({stage}" not in msg
    assert "Searched YouTube for" not in msg
    assert "verified the results page" not in msg
    assert "results page verify chesanu" not in msg
    assert "ఫలితాల పేజీని నిర్ధారించాను" not in msg
    if code in ("frames_held", "window_not_found"):
        assert "Brave" in msg
        assert "Desktop Space" in msg
    elif code in ("no_frame_available", "element_table_missing", "stale_frame"):
        assert "Brave" in msg
        assert "Desktop Space" not in msg


def test_continuation_frame_failure_speaks_friendly_message_and_logs_code_without_query(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(session_mod, "get_provider", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("no LLM")))

    async def _run() -> None:
        s, ws, st = await _make_session(tmp_path, preferred_reply_language="mixed")
        r1 = await s.handle_turn("YouTube lo search cheyyi.")
        assert r1["pending_clarification"] is True
        # Clear ElementStore so Session.browser_search() hits preflight `element_table_missing`.
        s.elements.clear()
        r2 = await s.handle_turn(f"{_QUERY}.")
        await _drain_speech(s)

        # Structured return retains diagnostics for callers/debugging.
        assert r2["browser_search"]["ok"] is False
        assert r2["browser_search"]["stage"] == "frame"
        assert r2["browser_search"]["error_code"] == "element_table_missing"
        # UI + TTS receive only the friendly Tenglish guidance — never raw stage/code tokens
        # and never tell the user to switch Desktop Spaces for an Accessibility-table issue.
        assert "Brave" in r2["reply"]
        assert "Accessibility" in r2["reply"]
        assert "Desktop Space" not in r2["reply"]
        assert "element_table_missing" not in r2["reply"]
        assert "frame:" not in r2["reply"]
        assert ws.events_of("say")[-1]["text"] == r2["reply"]
        assert st["tts_calls"][-1]["text"] == r2["reply"]
        assert st["lines"] == []
        await s.close()

    asyncio.run(_run())
    err_out = capsys.readouterr().err
    assert (
        "turn: category=desktop_action lang=mixed yt=continuation ok=false "
        "stage=frame code=element_table_missing exc=none" in err_out
    )
    assert _QUERY not in err_out


def test_continuation_success_and_exception_telemetry_exclude_query(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(session_mod, "get_provider", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("no LLM")))

    async def _run() -> None:
        s, _ws, st = await _make_session(tmp_path, preferred_reply_language="mixed")
        await s.handle_turn("YouTube lo search cheyyi.")
        r_ok = await s.handle_turn(f"{_QUERY}.")
        await _drain_speech(s)
        assert r_ok["browser_search"]["ok"] is True
        assert r_ok["browser_search"]["results_verified"] is True
        assert len(st["browser_search_calls"]) == 1

        # Exception during continuation still emits finally telemetry without swallowing or leaking query.
        await s.handle_turn("YouTube lo search cheyyi.")

        async def _boom(**_kw: Any) -> Any:
            raise RuntimeError(f"boom {_QUERY}")

        s.browser_search = _boom  # type: ignore[method-assign]
        with pytest.raises(RuntimeError):
            await s.handle_turn(f"{_QUERY}.")
        await s.close()

    asyncio.run(_run())
    err_out = capsys.readouterr().err
    assert (
        "turn: category=desktop_action lang=mixed yt=continuation ok=true stage=succeeded code=none exc=none" in err_out
    )
    assert (
        "turn: category=clarification_required lang=mixed yt=continuation ok=false stage=none code=none exc=RuntimeError"
        in err_out
    )
    assert _QUERY not in err_out

