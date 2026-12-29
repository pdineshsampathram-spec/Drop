"""Offline M4.1 reliability tests:
1. Vague YouTube query detection, Unicode/punctuation normalization, concrete-topic preservation,
   and trailing-site word order (`voice_map.py` + `Session.handle_turn()`).
2. Friendly localized `MissingKey` fallback (`feedback.py` + `Session.handle_turn()`).
3. `Session.stop()` guaranteed PTT recording state reset without racing subsequent recordings.
4. `TaskStore.delete_session()` explicit ownership-based cleanup without assuming FK cascades.
"""

from __future__ import annotations

import asyncio
import sqlite3
import unicodedata
from pathlib import Path
from typing import Any

import brain_host
import pytest
from test_p021_voice_clarification_and_confirm import _drain_speech, _make_session

from freefall.automation.feedback import format_missing_provider_reply
from freefall.automation.voice_map import parse_youtube_search_request
from freefall.config import Config, load_drop_config
from freefall.intent_router import IntentDecision, IntentRouter
from freefall.server.dispatch import MissingKey
from freefall.server.session import HEADER, Session
from freefall.tasks import TaskStore


@pytest.fixture(autouse=True)
def _pin_macos_host(monkeypatch: pytest.MonkeyPatch) -> None:
    brain_host.as_brain_host(monkeypatch, "macos")


def _pcm_msg(samples: int = 160, ts: float = 1.0, seq: int = 1) -> bytes:
    return HEADER.pack(2, ts, seq) + (b"\x01\x00" * samples)


# ---------------------------------------------------------------------------
# 1. Vague YouTube query detection & trailing-site word order
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "utterance",
    [
        # English vague
        "Search YouTube for any video.",
        "Search YouTube for some video.",
        "Search YouTube for random video.",
        "Search YouTube for whatever.",
        "Search YouTube for one video.",
        "Open YouTube and search for any video",
        # Telugu vague
        "యూట్యూబ్‌లో ఏదైనా వీడియో వెతుకు.",
        "యూట్యూబ్‌లో ఏదో వెతుకు.",
        "యూట్యూబ్‌లో ఒక వీడియో వెతుకు.",
        "యూట్యూబ్‌లో ఒకటి వెతుకు.",
        "యూట్యూబ్‌లో ఏదో ఒక వీడియో వెతుకు.",
        # Tenglish & phonetic variants
        "YouTube lo oka video search chey.",
        "YouTube lo okati search chey.",
        "YouTube lo edho search cheyyi.",
        "YouTube lo edina video search chey.",
        "YouTube lo edainaa video search chey.",
        "YouTube lo ediya video search chey.",
        "YouTube lo ediyna video search chey.",
        "YouTube lo edhi search chey.",
        "YouTube lo edi search chey.",
        "YouTube lo edaina video gurinchi search chey.",
        "YouTube lo search chey edaina video gurinchi.",
        # Trailing-site word order (vague)
        "ఏదైనా video search chey YouTube lo",
        "edho okati search chey YouTube lo",
        "ediya video search chey YouTube lo",
        # Punctuation, extra spacing, glued YouTubeలో, zero-width chars, curly quotes, ellipsis
        "YouTube\u200cలో,   ediyna   video…  search chey!",
        "“YouTube lo”   edho   okati,  search chey.",
        unicodedata.normalize("NFD", "యూట్యూబ్‌లో ఏదైనా వీడియో వెతుకు."),
    ],
)
def test_vague_youtube_queries_return_vague_clarification(utterance: str) -> None:
    parsed = parse_youtube_search_request(utterance)
    assert parsed is not None, utterance
    assert parsed.status == "ambiguous", (utterance, parsed)
    assert parsed.ambiguous_reason == "vague_query", (utterance, parsed)


@pytest.mark.parametrize(
    ("utterance", "expected_query"),
    [
        ("Search YouTube for any video about Python.", "Python"),
        ("YouTube lo any video about Python search chey.", "Python"),
        ("YouTube lo random video about FastAPI search chey.", "FastAPI"),
        ("YouTube lo edaina video about Python 3.12 search chey.", "Python 3.12"),
        ("Python tutorials search chey YouTube lo", "Python tutorials"),
        ("Python tutorials search cheyyi YouTube lo.", "Python tutorials"),
        ("YouTube lo oka Python tutorial search chey.", "oka Python tutorial"),
        ("YouTube lo EDI integration tutorials search chey.", "EDI integration tutorials"),
        # Misspelled real topic must never be fuzzy-discarded.
        ("YouTube lo FasAPI tutorials search chey.", "FasAPI tutorials"),
        # Existing supported English / Telugu / Tenglish commands.
        ("Open YouTube and search for AI agent automation tutorials.", "AI agent automation tutorials"),
        ("యూట్యూబ్‌లో AI agent automation tutorials వెతుకు.", "AI agent automation tutorials"),
        ("YouTube lo AI agent automation tutorials search cheyyi.", "AI agent automation tutorials"),
    ],
)
def test_concrete_topics_and_word_orders_are_preserved(utterance: str, expected_query: str) -> None:
    parsed = parse_youtube_search_request(utterance)
    assert parsed is not None, utterance
    assert parsed.status == "search", (utterance, parsed)
    assert parsed.query == expected_query, (utterance, parsed)


def test_missing_query_youtube_command_still_clarifies() -> None:
    parsed = parse_youtube_search_request("YouTube lo search cheyyi.")
    assert parsed is not None
    assert parsed.status == "ambiguous"
    assert parsed.ambiguous_reason == "missing_query"


@pytest.mark.parametrize(
    "utterance",
    [
        "YouTube lo edaina video search cheyyali?",
        "How do I search YouTube?",
        "What is YouTube?",
        "యూట్యూబ్‌లో ఎలా వెతకాలి?",
        "YouTube lo search ela cheyyali?",
        "What is edina video on YouTube",
        "YouTube gurinchi cheppu.",
    ],
)
def test_negative_questions_remain_ignored(utterance: str) -> None:
    assert parse_youtube_search_request(utterance) is None


@pytest.mark.parametrize(
    "utterance",
    [
        "YouTube lo ediya video search chey.",
        "ఏదైనా video search chey YouTube lo",
    ],
)
def test_handle_turn_clarifies_vague_youtube_without_searching(tmp_path: Path, utterance: str) -> None:
    async def _run() -> None:
        s, _ws, state = await _make_session(tmp_path, preferred_reply_language="mixed")
        out = await s.handle_turn(utterance)
        await _drain_speech(s)
        assert state["browser_search_calls"] == []
        assert out["task"] is None
        assert out.get("pending_clarification") is True
        assert out["reply"]
        assert state["tts_calls"]
        await s.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 2. Friendly MissingKey fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lang", ["en", "te", "mixed"])
def test_format_missing_provider_reply_is_safe_and_localized(lang: str) -> None:
    msg = format_missing_provider_reply(lang=lang)  # type: ignore[arg-type]
    assert msg.strip()
    lower = msg.lower()
    for forbidden in ("missingkey", "gemini_api_key", "traceback", "that did not work", "exception"):
        assert forbidden not in lower
    assert "youtube" in lower or "యూట్యూబ్" in msg


@pytest.mark.parametrize("lang", ["en", "te", "mixed"])
def test_handle_turn_missing_key_returns_friendly_reply_without_leaks(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    lang: str,
) -> None:
    secret = "AIzaFAKE_SECRET_DO_NOT_LEAK_12345"

    async def _run() -> None:
        s, ws, state = await _make_session(tmp_path, preferred_reply_language=lang)

        async def _raise_missing(*_a: Any, **_k: Any) -> Any:
            raise MissingKey("gemini", f"GEMINI_API_KEY={secret}")

        s.start = _raise_missing  # type: ignore[method-assign]
        out = await s.handle_turn("Open Notes privately")
        await _drain_speech(s)
        assert out["task"] is None
        assert out["reply"] == format_missing_provider_reply(lang=lang)  # type: ignore[arg-type]
        assert state["tts_calls"] and state["tts_calls"][-1]["text"] == out["reply"]
        serialized = repr(out) + repr(ws.events) + repr(state["tts_calls"])
        for forbidden in ("MissingKey", "GEMINI_API_KEY", secret, "That did not work", "Traceback"):
            assert forbidden not in serialized
        await s.close()

    asyncio.run(_run())
    err_out = capsys.readouterr().err
    assert "missing_key: vendor=gemini" in err_out
    assert f"turn: category=desktop_action lang={lang} yt=none clarification=False exc=MissingKey" in err_out
    assert secret not in err_out
    assert "GEMINI_API_KEY" not in err_out
    assert "Open Notes" not in err_out
    assert "privately" not in err_out


def test_handle_turn_compound_missing_key_preserves_reply_and_does_not_claim_action(tmp_path: Path) -> None:
    class _CompoundRouter(IntentRouter):
        async def route(self, text: str, **_kw: Any) -> IntentDecision:
            return IntentDecision(
                category="compound_conversation_action",
                original_text=text,
                language="en",
                conversation_text="What is done so far?",
                action_text="Open Notes",
                routing_reason="test_compound",
                source="deterministic",
            )

    async def _run() -> None:
        s, _ws, state = await _make_session(tmp_path, preferred_reply_language="en")
        s.intent_router = _CompoundRouter(None, allow_classifier=False)

        async def _raise_missing(*_a: Any, **_k: Any) -> Any:
            raise MissingKey("gemini", "GEMINI_API_KEY")

        s.start = _raise_missing  # type: ignore[method-assign]
        out = await s.handle_turn("What is done so far and open Notes")
        await _drain_speech(s)
        fb = format_missing_provider_reply(lang="en")
        assert out["task"] is None
        assert fb in out["reply"]
        assert "MissingKey" not in out["reply"]
        assert "GEMINI_API_KEY" not in out["reply"]
        assert "That did not work" not in out["reply"]
        assert state["tts_calls"] and state["tts_calls"][-1]["text"] == fb
        await s.close()

    asyncio.run(_run())


def test_handle_turn_non_missing_key_exception_still_propagates(tmp_path: Path) -> None:
    async def _run() -> None:
        s, _ws, _state = await _make_session(tmp_path, preferred_reply_language="en")

        async def _boom(*_a: Any, **_k: Any) -> Any:
            raise RuntimeError("unexpected_failure")

        s.start = _boom  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="unexpected_failure"):
            await s.handle_turn("Open Notes")
        await s.close()

    asyncio.run(_run())


def test_direct_start_still_raises_missing_key(tmp_path: Path) -> None:
    async def _run() -> None:
        empty = tmp_path / "drop.toml"
        empty.write_text("", encoding="utf-8")
        cfg: Config = load_drop_config(
            path=empty,
            overrides={"persist_transcripts": False, "provider": "gemini:gemini-3.5-flash-lite"},
        )
        s = Session(cfg)
        s.cfg.api_key = lambda _vendor: None  # type: ignore[method-assign]
        with pytest.raises(MissingKey):
            await s.start("Summarize the first item visible in Notes", user=True)
        await s.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 3. Session.stop() PTT recording state reset
# ---------------------------------------------------------------------------


def test_session_stop_normal_and_repeated_reset_ptt_state(tmp_path: Path) -> None:
    async def _run() -> None:
        s, _ws, _state = await _make_session(tmp_path)
        s.media(_pcm_msg(seq=1))
        assert s._ptt_recording_active is True
        assert len(s.audio) > 0

        await s.stop(notify=False)
        assert s._ptt_recording_active is False
        assert s.audio_overflow is False
        assert s.stopping is False
        assert len(s.audio) == 0

        # Repeated stop is safe and idempotent.
        await s.stop(notify=False)
        assert s._ptt_recording_active is False
        assert s.audio_overflow is False
        assert s.stopping is False
        await s.close()

    asyncio.run(_run())


def test_session_stop_interrupted_and_overflow_recording_reset_ptt_state(tmp_path: Path) -> None:
    async def _run() -> None:
        s, _ws, _state = await _make_session(tmp_path)
        s.media(_pcm_msg(seq=1))
        s.audio_overflow = True

        started = asyncio.Event()

        async def _stuck_job() -> None:
            started.set()
            await asyncio.sleep(30)

        s.job = asyncio.create_task(_stuck_job())
        await started.wait()

        # Cancel stop() mid-await to simulate interrupted shutdown before input.audio.end.
        stopper = asyncio.create_task(s.stop(notify=False))
        await asyncio.sleep(0)
        stopper.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stopper

        assert s._ptt_recording_active is False
        assert s.audio_overflow is False
        assert s.stopping is False
        assert len(s.audio) == 0
        await s.close()

    asyncio.run(_run())


def test_session_new_recording_after_stop_and_mid_stop_race(tmp_path: Path) -> None:
    async def _run() -> None:
        s, _ws, _state = await _make_session(tmp_path)
        barge_calls = 0

        def _fake_barge() -> None:
            nonlocal barge_calls
            barge_calls += 1

        s._trigger_barge_in_sync = _fake_barge  # type: ignore[method-assign]

        # 1. Start recording, stop before input.audio.end, then start a new recording.
        s.media(_pcm_msg(seq=1))
        assert s._ptt_recording_active is True
        assert barge_calls == 1
        await s.stop(notify=False)
        assert s._ptt_recording_active is False

        s.media(_pcm_msg(seq=2))
        assert s._ptt_recording_active is True
        assert barge_calls == 2
        assert len(s.audio) > 0

        # 2. If new PCM arrives while stop() is awaiting task teardown, finally must not clobber it.
        entered = asyncio.Event()
        release = asyncio.Event()

        async def _slow_speech_interrupt(_reason: str) -> None:
            entered.set()
            await release.wait()

        assert s.speech is not None
        orig_interrupt = s.speech.interrupt
        s.speech.interrupt = _slow_speech_interrupt  # type: ignore[method-assign]
        try:
            stopper = asyncio.create_task(s.stop(notify=False))
            await entered.wait()
            assert s._ptt_recording_active is False
            s.media(_pcm_msg(seq=3))
            assert s._ptt_recording_active is True
            release.set()
            await stopper
            assert s._ptt_recording_active is True
            assert len(s.audio) > 0
        finally:
            s.speech.interrupt = orig_interrupt  # type: ignore[method-assign]
        await s.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. TaskStore.delete_session() explicit ownership cleanup
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("foreign_keys", [False, True])
def test_task_store_delete_session_cleans_owned_rows_without_touching_others(
    tmp_path: Path,
    foreign_keys: bool,
) -> None:
    db_path = tmp_path / f"tasks_fk_{int(foreign_keys)}.db"
    store = TaskStore(
        db_path,
        session="sess_a",
        persist_transcripts=True,
        persist_goals=False,
    )
    store.db.execute(f"PRAGMA foreign_keys={'ON' if foreign_keys else 'OFF'}")

    # Session A owned records
    t_a = store.add("Secret goal A", session_id="sess_a")
    store.note_for(t_a.id, "Note A linked")
    store.log("event_a", "History A linked", task_id=t_a.id)
    store.log("session_a", "History A session-only", task_id=None)
    store.ensure_conversation("conv_a", session_id="sess_a", title="Conv A")
    store.append_message("conv_a", role="user", content="hello A", task_id=t_a.id)
    store.save_session_summary("sess_a", "Summary A", conversation_id="conv_a")

    # Session B owned records
    store.session = "sess_b"
    t_b = store.add("Secret goal B", session_id="sess_b")
    store.note_for(t_b.id, "Note B linked")
    store.log("event_b", "History B linked", task_id=t_b.id)
    store.log("session_b", "History B session-only", task_id=None)
    store.ensure_conversation("conv_b", session_id="sess_b", title="Conv B")
    store.append_message("conv_b", role="user", content="hello B", task_id=t_b.id)
    store.save_session_summary("sess_b", "Summary B", conversation_id="conv_b")

    # Unowned / global records (must survive delete_session("sess_a"))
    store.session = ""
    store.note_for(None, "Global note")
    store.log("global", "Global history", task_id=None)

    assert t_a.id in store._raw_titles
    assert t_b.id in store._raw_titles
    note_a_ids = [r[0] for r in store.db.execute("SELECT id FROM notes WHERE task_id=?", (t_a.id,)).fetchall()]
    note_b_ids = [r[0] for r in store.db.execute("SELECT id FROM notes WHERE task_id=?", (t_b.id,)).fetchall()]
    assert note_a_ids and note_b_ids
    store._raw_notes[note_a_ids[0]] = "raw note A"
    store._raw_notes[note_b_ids[0]] = "raw note B"

    deleted_convs = store.delete_session("sess_a")
    assert deleted_convs == 1

    # Verify fresh SQLite inspection: zero rows left for session A in any owned table.
    raw = sqlite3.connect(db_path)
    try:
        assert raw.execute("SELECT COUNT(*) FROM tasks WHERE session_id='sess_a'").fetchone()[0] == 0
        assert raw.execute("SELECT COUNT(*) FROM notes WHERE task_id=?", (t_a.id,)).fetchone()[0] == 0
        assert (
            raw.execute("SELECT COUNT(*) FROM history WHERE session='sess_a' OR task_id=?", (t_a.id,)).fetchone()[0]
            == 0
        )
        assert (
            raw.execute(
                "SELECT COUNT(*) FROM task_events WHERE session_id='sess_a' OR task_id=?", (t_a.id,)
            ).fetchone()[0]
            == 0
        )
        assert raw.execute("SELECT COUNT(*) FROM conversations WHERE session_id='sess_a'").fetchone()[0] == 0
        assert (
            raw.execute("SELECT COUNT(*) FROM conversation_messages WHERE conversation_id='conv_a'").fetchone()[0] == 0
        )
        assert raw.execute("SELECT COUNT(*) FROM session_summaries WHERE session_id='sess_a'").fetchone()[0] == 0

        # Session B and unowned rows remain completely intact.
        assert raw.execute("SELECT COUNT(*) FROM tasks WHERE session_id='sess_b'").fetchone()[0] == 1
        assert raw.execute("SELECT COUNT(*) FROM notes WHERE task_id=?", (t_b.id,)).fetchone()[0] == 1
        assert raw.execute("SELECT COUNT(*) FROM notes WHERE task_id IS NULL").fetchone()[0] == 1
        assert raw.execute("SELECT COUNT(*) FROM history WHERE session='sess_b'").fetchone()[0] == 3
        assert raw.execute("SELECT COUNT(*) FROM history WHERE task_id IS NULL AND session=''").fetchone()[0] == 1
        assert raw.execute("SELECT COUNT(*) FROM task_events WHERE task_id=?", (t_b.id,)).fetchone()[0] >= 1
        assert raw.execute("SELECT COUNT(*) FROM conversations WHERE session_id='sess_b'").fetchone()[0] == 1
        assert (
            raw.execute("SELECT COUNT(*) FROM conversation_messages WHERE conversation_id='conv_b'").fetchone()[0] == 1
        )
        assert raw.execute("SELECT COUNT(*) FROM session_summaries WHERE session_id='sess_b'").fetchone()[0] == 1
    finally:
        raw.close()

    # In-memory raw redaction maps cleared only for A.
    assert t_a.id not in store._raw_titles
    assert t_b.id in store._raw_titles
    assert note_a_ids[0] not in store._raw_notes
    assert note_b_ids[0] in store._raw_notes

    # Repeat deletion is a safe no-op returning 0 and preserving B.
    assert store.delete_session("sess_a") == 0
    assert store.db.execute("SELECT COUNT(*) FROM tasks WHERE session_id='sess_b'").fetchone()[0] == 1
    assert store.db.execute("SELECT COUNT(*) FROM conversations WHERE session_id='sess_b'").fetchone()[0] == 1
    store.close()
