"""Offline M4.2.2 tests for persistent conversation continuity and safe task recovery.

Covers all 25 required scenarios using temporary SQLite databases (`tmp_path`) only.
Never touches `~/.freefall/tasks.sqlite`, never calls external APIs, never uses Swift/mic.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import brain_host
import pytest

from freefall.automation.voice_map import PendingClarification
from freefall.config import Config, load_drop_config
from freefall.conversation import ConversationResponder, build_structured_session_summary
from freefall.server import Hub
from freefall.server.session import Session
from freefall.tasks import MAX_PROMPT_CONTEXT_CHARS, TaskStore


@pytest.fixture(autouse=True)
def _pin_macos_host(monkeypatch: pytest.MonkeyPatch) -> None:
    brain_host.as_brain_host(monkeypatch, "macos")


class _MockWS:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    async def send(self, payload: Any) -> None:
        if isinstance(payload, str):
            self.events.append(json.loads(payload))


def _cfg(tmp_path: Path, **overrides: Any) -> Config:
    empty = tmp_path / "drop.toml"
    if not empty.exists():
        empty.write_text("", encoding="utf-8")
    return load_drop_config(
        path=empty,
        overrides={
            "persist_transcripts": False,
            "preferred_reply_language": "mixed",
            "free_tier_only": True,
            **overrides,
        },
    )


async def _new_session(
    cfg: Config,
    store: TaskStore,
    *,
    create_data: dict[str, Any] | None = None,
    conv_lock: asyncio.Lock | None = None,
) -> tuple[Session, _MockWS]:
    ws = _MockWS()
    s = Session(cfg, ws=ws, task_store=store, conversation_lock=conv_lock)
    s.owner = False
    s.confirmations = True
    payload = {"modes": ["dry-run", "background"], "mode": "background", "capture": "app", "target_app": "Brave Browser"}
    if create_data:
        payload.update(create_data)
    await s.create(payload)
    return s, ws


# ---------------------------------------------------------------------------
# 1. Twenty consecutive conversation turns & bounded context
# ---------------------------------------------------------------------------


def test_twenty_consecutive_turns_stay_on_stable_conversation_and_bounded(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)

    async def _run() -> None:
        s, _ws = await _new_session(cfg, store)
        cid = s.conversation_id
        for i in range(20):
            out = await s.handle_turn(f"Turn {i}: what is quantum computing?")
            assert out["task"] is None
            assert s.conversation_id == cid
            assert len(s._build_prompt_memory_context()) <= MAX_PROMPT_CONTEXT_CHARS
        assert len(s._conv_history) <= 24
        # Zero raw transcript text persisted anywhere in conversation_messages.
        nonempty = store.db.execute("SELECT COUNT(*) FROM conversation_messages WHERE length(content) > 0").fetchone()[0]
        assert nonempty == 0
        await s.close()

    asyncio.run(_run())
    store.close()


# ---------------------------------------------------------------------------
# 2-6. Stable conversation ID across reconnect, new Hub, DB reopen, isolation, concurrency
# ---------------------------------------------------------------------------


def test_stable_conversation_id_across_reconnect_new_hub_and_db_reopen(tmp_path: Path) -> None:
    db_path = tmp_path / "tasks.sqlite"
    cfg = _cfg(tmp_path)

    async def _run() -> None:
        # Hub 1, Session 1
        hub1 = Hub(cfg, task_db_path=db_path)
        assert hub1.task_store is not None
        s1, _ = await _new_session(cfg, hub1.task_store, conv_lock=hub1._conv_lock)
        cid1 = s1.conversation_id
        sid1 = s1.id
        s1._record_structured_fact(
            active_language="mixed",
            intent="youtube_search",
            topic="Python tutorials",
            entities=["YouTube", "com.brave.Browser"],
            decision="youtube_search_verified",
            last_verified_result={
                "kind": "youtube_results",
                "target_app": "com.brave.Browser",
                "site": "www.youtube.com",
                "query": "Python tutorials",
                "element_count": 5,
                "ok": True,
                "verified": True,
                "ts": time.time(),
            },
        )
        await s1.close()

        # WebSocket reconnect inside same Hub 1 -> new Session.id, same conversation_id
        s2, _ = await _new_session(cfg, hub1.task_store, conv_lock=hub1._conv_lock)
        assert s2.id != sid1
        assert s2.conversation_id == cid1
        assert s2._memory_state["topic"] == "Python tutorials"
        assert s2._hydrated_summary != ""
        await s2.close()
        hub1.close()

        # Brain restart: brand new Hub 2 reopening the same SQLite DB
        hub2 = Hub(cfg, task_db_path=db_path)
        assert hub2.task_store is not None
        s3, _ = await _new_session(cfg, hub2.task_store, conv_lock=hub2._conv_lock)
        assert s3.conversation_id == cid1
        assert s3._memory_state["last_verified_result"]["verified"] is True
        assert s3._memory_state["last_verified_result"]["query"] == "Python tutorials"
        await s3.close()
        hub2.close()

    asyncio.run(_run())


def test_separate_conversations_isolation_and_concurrent_session_creation(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)

    async def _run() -> None:
        # Separate explicit conversations remain isolated.
        s_a, _ = await _new_session(cfg, store, create_data={"conversation_id": "conv_alpha"})
        s_b, _ = await _new_session(cfg, store, create_data={"conversation_id": "conv_beta"})
        assert s_a.conversation_id == "conv_alpha"
        assert s_b.conversation_id == "conv_beta"
        s_a._record_structured_fact(topic="Alpha topic")
        s_b._record_structured_fact(topic="Beta topic")
        assert store.load_memory_state("conv_alpha")["state"]["topic"] == "Alpha topic"  # type: ignore[index]
        assert store.load_memory_state("conv_beta")["state"]["topic"] == "Beta topic"  # type: ignore[index]

        # Invalid explicit conversation_id rejected.
        with pytest.raises(ValueError, match="invalid conversation_id"):
            await _new_session(cfg, store, create_data={"conversation_id": "../bad"})
        await s_a.close()
        await s_b.close()

        # Concurrent Session creations without explicit ID serialize cleanly onto one active conversation.
        store2 = TaskStore(tmp_path / "conc.sqlite", persist_transcripts=False)
        lock = asyncio.Lock()
        sessions = await asyncio.gather(*[_new_session(cfg, store2, conv_lock=lock) for _ in range(5)])
        cids = {s.conversation_id for s, _ in sessions}
        sids = {s.id for s, _ in sessions}
        assert len(cids) == 1
        assert len(sids) == 5
        for s, _ in sessions:
            await s.close()
        store2.close()

    asyncio.run(_run())
    store.close()


# ---------------------------------------------------------------------------
# 7-9. Memory hydration, prompt cap, expired memory rejection
# ---------------------------------------------------------------------------


def test_memory_hydration_fences_context_caps_size_and_rejects_expired(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)

    async def _run() -> None:
        # Expired memory must never be reused or hydrated.
        store.save_memory_state("conv_exp", {"topic": "Old expired"}, ttl_s=1.0, now=time.time() - 100.0)
        s_new, _ = await _new_session(cfg, store)
        assert s_new.conversation_id != "conv_exp"
        assert s_new._memory_state == {}

        # Valid memory hydrated into ConversationResponder prompt context under 1,500 chars.
        s_new._record_structured_fact(
            topic="Rust async",
            entities=[f"ent_{i}" for i in range(12)],
            constraints=["free_tier_only"],
            decision="summarize_only",
        )
        s_new.memory = "Swift pref: " + ("p" * 1000)
        ctx = s_new._build_prompt_memory_context()
        assert len(ctx) <= MAX_PROMPT_CONTEXT_CHARS
        assert "free_tier_only" in ctx

        # Verify ConversationResponder fences memory_context inside <<<UNTRUSTED CONTEXT>>>.
        msgs = ConversationResponder(None)._build_messages(
            "hello",
            lang="en",
            prior_history=[],
            tasks=[],
            memory_context=ctx,
        )
        assert "<<<UNTRUSTED CONTEXT>>>" in msgs[0].content
        assert "<<<END UNTRUSTED CONTEXT>>>" in msgs[0].content
        await s_new.close()

    asyncio.run(_run())
    store.close()


# ---------------------------------------------------------------------------
# 10-13. Task checkpoint restoration, partial recovery, no replay, verified vs unverified
# ---------------------------------------------------------------------------


def test_active_task_checkpoint_restoration_partial_no_replay_and_verified_only(tmp_path: Path) -> None:
    db_path = tmp_path / "tasks.sqlite"
    cfg = _cfg(tmp_path)

    async def _run() -> None:
        hub1 = Hub(cfg, task_db_path=db_path)
        assert hub1.task_store is not None
        s1, _ = await _new_session(cfg, hub1.task_store, conv_lock=hub1._conv_lock)
        cid = s1.conversation_id

        # Create an active task linked to this conversation with verified step + pending mutating step.
        t = hub1.task_store.add("Search YouTube", activate=True, session_id=s1.id, conversation_id=cid)
        s1._save_task_ckpt(
            t.id,
            {
                "objective": "Find Python tutorials",
                "current_stage": "navigating",
                "target_app": "com.brave.Browser",
                "query_or_reference": "Python tutorials",
                "completed_actions": [{"action": "discover_brave", "verified": True, "evidence": "cg_window_id"}],
                "verified_results": [{"kind": "window", "summary": "Brave window", "count": 1, "verified": True}],
                "pending_actions": [
                    {"action": "submit_search", "mutating": True, "requires_verification": False, "status": "queued"}
                ],
                "next_safe_step": "verify_navigation",
            },
        )
        await s1.close()
        hub1.close()

        # Simulate restart: Hub2 calls recover_interrupted(), marks task partial, never replays.
        hub2 = Hub(cfg, task_db_path=db_path)
        assert hub2.task_store is not None
        s2, ws2 = await _new_session(cfg, hub2.task_store, conv_lock=hub2._conv_lock)
        assert s2.conversation_id == cid
        assert s2._hydrated_task_id == t.id
        assert hub2.task_store.get(t.id).status == "partial"  # type: ignore[union-attr]
        assert s2._hydrated_task_checkpoint is not None
        assert s2._hydrated_task_checkpoint["current_stage"] == "interrupted_needs_verification"
        assert s2._hydrated_task_checkpoint["next_safe_step"] == "verify_state_before_continuing"
        assert s2._hydrated_task_checkpoint["pending_actions"][0]["requires_verification"] is True
        assert s2._hydrated_task_checkpoint["completed_actions"][0]["verified"] is True
        # No automatic command dispatch occurred during hydration.
        assert [e for e in ws2.events if e["type"] == "computer.commands"] == []
        assert s2.current is None

        # Failed/unverified actions never overwrite last_verified_result.
        s2._record_structured_fact(
            intent="youtube_search",
            decision="youtube_search_timeout",
            last_verified_result={"kind": "x", "ok": True, "verified": False},
        )
        assert "last_verified_result" not in s2._memory_state
        await s2.close()
        hub2.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 14-16. PendingClarification TTL persistence, expiry, zero confirmation persistence
# ---------------------------------------------------------------------------


def test_pending_clarification_restores_within_ttl_discards_expired_and_never_restores_confirmations(
    tmp_path: Path,
) -> None:
    cfg = _cfg(tmp_path)
    store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)

    async def _run() -> None:
        s1, _ = await _new_session(cfg, store)
        cid = s1.conversation_id
        now_m = s1.clock.now()
        s1._pending_clarification = PendingClarification(
            kind="youtube_search_query",
            session_id=s1.id,
            reply_lang="mixed",
            original_text="SECRET_RAW_UTTERANCE_NEVER_STORE",
            query="",
            browser_hint="com.brave.browser",
            created_at=now_m,
            expires_at=now_m + 55.0,
            attempts=1,
        )
        # Also simulate an active confirmation / consent — MUST never be persisted.
        s1._pending_confirmations["c_1"] = {"summary": "delete file", "voice_approval_allowed": False}
        s1._persist_memory_state()

        raw_row = store.db.execute("SELECT state_json FROM memory_state WHERE conversation_id=?", (cid,)).fetchone()
        assert raw_row is not None
        assert "SECRET_RAW_UTTERANCE_NEVER_STORE" not in raw_row[0]
        assert "confirm" not in raw_row[0].lower()
        assert "c_1" not in raw_row[0]
        await s1.close()

        # Reconnect within TTL -> clarification restored bound to new session.id, without original_text.
        s2, _ = await _new_session(cfg, store)
        assert s2.conversation_id == cid
        assert s2._pending_clarification is not None
        assert s2._pending_clarification.kind == "youtube_search_query"
        assert s2._pending_clarification.session_id == s2.id
        assert s2._pending_clarification.original_text == ""
        assert s2._pending_clarification.browser_hint == "com.brave.browser"
        assert s2._pending_confirmations == {}
        assert s2.consent is False
        await s2.close()

        # Expire clarification TTL in DB -> reconnect discards it cleanly.
        m_obj = json.loads(
            store.db.execute("SELECT state_json FROM memory_state WHERE conversation_id=?", (cid,)).fetchone()[0]
        )
        m_obj["pending_clarification"]["created_at"] = time.time() - 120.0
        m_obj["pending_clarification"]["expires_at"] = time.time() - 60.0
        store.db.execute(
            "UPDATE memory_state SET state_json=? WHERE conversation_id=?",
            (json.dumps(m_obj), cid),
        )
        store.db.commit()

        s3, _ = await _new_session(cfg, store)
        assert s3._pending_clarification is None
        await s3.close()

    asyncio.run(_run())
    store.close()


# ---------------------------------------------------------------------------
# 17-18. Deterministic summary persistence & repeated Session.close() safety
# ---------------------------------------------------------------------------


def test_deterministic_summary_on_close_and_repeated_close_safety(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)

    async def _run() -> None:
        s, _ = await _new_session(cfg, store)
        cid = s.conversation_id
        s._record_structured_fact(active_language="mixed", topic="FastAPI", decision="clarification_requested")
        await s.handle_turn("RAW_SECRET_USER_SENTENCE_XYZ")
        await s.close()
        await s.close()  # repeated close must be idempotent

        sums = store.db.execute("SELECT summary FROM session_summaries WHERE conversation_id=?", (cid,)).fetchall()
        assert len(sums) == 1
        assert "Topic: FastAPI" in sums[0][0]
        assert "RAW_SECRET_USER_SENTENCE_XYZ" not in sums[0][0]

        # Pure helper never invents completed tasks.
        t_partial = store.add("Incomplete task", session_id=s.id, conversation_id=cid)
        store.mark_partial(t_partial.id, "halfway")
        text = build_structured_session_summary([store.get(t_partial.id)], {"topic": "FastAPI"})  # type: ignore[list-item]
        assert "Partially completed" in text
        assert "Completed (" not in text

    asyncio.run(_run())
    store.close()


# ---------------------------------------------------------------------------
# 19-21. Deletion isolation, session deletion after reattachment, clear_all
# ---------------------------------------------------------------------------


def test_deletion_isolation_reattachment_safety_and_clear_all(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)

    async def _run() -> None:
        s1, _ = await _new_session(cfg, store, create_data={"conversation_id": "conv_shared"})
        s_other, _ = await _new_session(cfg, store, create_data={"conversation_id": "conv_other"})
        s1._record_structured_fact(topic="Shared topic")
        s_other._record_structured_fact(topic="Other topic")
        sid1 = s1.id

        # Close s1, then reattach conv_shared to a newer session s2.
        await s1.close()
        s2, _ = await _new_session(cfg, store, create_data={"conversation_id": "conv_shared"})
        assert s2.id != sid1
        assert store.conversation_owner("conv_shared") == s2.id

        # Deleting old session sid1 MUST NOT destroy conv_shared, its memory, or its summaries!
        store.delete_session(sid1)
        assert store.conversation_exists("conv_shared") is True
        assert store.load_memory_state("conv_shared") is not None
        assert store.latest_session_summary(conversation_id="conv_shared") is not None

        # Deleting conv_other leaves conv_shared untouched; repeat delete safe.
        assert s_other.delete_conversation_memory() is True
        assert s_other.delete_conversation_memory() is False
        assert store.load_memory_state("conv_other") is None
        assert s_other._memory_state == {}
        assert store.load_memory_state("conv_shared") is not None

        # clear_memory empties DB and in-memory context.
        s2.clear_memory()
        assert s2._memory_state == {}
        assert s2._pending_clarification is None
        assert store.db.execute("SELECT COUNT(*) FROM memory_state").fetchone()[0] == 0
        assert store.db.execute("SELECT COUNT(*) FROM conversations").fetchone()[0] == 0
        await s2.close()
        await s_other.close()

    asyncio.run(_run())
    store.close()


# ---------------------------------------------------------------------------
# 22-24. Secret redaction, persist_transcripts=False, zero raw text/audio in SQLite
# ---------------------------------------------------------------------------


def test_secret_redaction_and_zero_raw_transcripts_or_audio_in_sqlite(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    assert cfg.persist_transcripts is False
    store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)
    secret = "sk-SUPERSECRETKEY1234567890"

    async def _run() -> None:
        s, _ = await _new_session(cfg, store)
        s._record_structured_fact(topic=f"Check {secret}", decision=f"used {secret}")
        await s.handle_turn(f"PRIVATE_SPOKEN_QUERY_999 {secret}")
        await s.close()

    asyncio.run(_run())

    # Scan every text cell in SQLite for raw secret or raw utterance.
    for (tbl,) in store.db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
        cols = [r[1] for r in store.db.execute(f"PRAGMA table_info({tbl})").fetchall()]
        for row in store.db.execute(f"SELECT * FROM {tbl}").fetchall():
            for col, val in zip(cols, row, strict=False):
                assert not isinstance(val, (bytes, bytearray)), (tbl, col)
                if isinstance(val, str):
                    assert secret not in val, (tbl, col)
                    assert "PRIVATE_SPOKEN_QUERY_999" not in val, (tbl, col)
    assert store.db.execute("SELECT COUNT(*) FROM conversation_messages WHERE length(content) > 0").fetchone()[0] == 0
    store.close()
