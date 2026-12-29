"""Offline M4.2.1 tests for SQLite Schema V3 and structured memory storage APIs.

Uses temporary SQLite databases only (`tmp_path`). Never touches `~/.freefall/tasks.sqlite`.
"""

from __future__ import annotations

import json
import sqlite3
import stat
import sys
from pathlib import Path
from typing import Any

import pytest

from freefall.tasks import (
    DEFAULT_CONVERSATION_MEMORY_TTL_S,
    DEFAULT_PENDING_CLARIFICATION_TTL_S,
    DEFAULT_TASK_RETENTION_TTL_S,
    MAX_MEMORY_RECORD_BYTES,
    MAX_PROMPT_CONTEXT_CHARS,
    SCHEMA_V2,
    SCHEMA_VERSION,
    TaskStore,
    format_memory_context,
)


def _create_v2_db(db_path: Path) -> None:
    con = sqlite3.connect(db_path)
    try:
        con.executescript(SCHEMA_V2)
        con.execute("PRAGMA user_version = 2")
        con.execute(
            "INSERT INTO tasks (id, title, status, created, updated, session_id, summary, error, parent_task_id, phase) "
            "VALUES (10, 'Existing V2 task', 'done', 100.0, 120.0, 'sess_v2', 'ok', '', NULL, 'done')"
        )
        con.execute("INSERT INTO notes (task_id, text, created) VALUES (10, 'V2 note', 110.0)")
        con.execute(
            "INSERT INTO history (task_id, session, kind, text, created) VALUES (10, 'sess_v2', 'task_done', 'done', 120.0)"
        )
        con.execute(
            "INSERT INTO conversations (id, session_id, title, language, transcript_storage_enabled, created, updated) "
            "VALUES ('conv_v2', 'sess_v2', 'V2 conv', 'mixed', 0, 100.0, 120.0)"
        )
        con.execute(
            "INSERT INTO conversation_messages (id, conversation_id, task_id, role, content, language, route, created) "
            "VALUES ('m_v2', 'conv_v2', 10, 'user', '', 'mixed', 'conversation', 115.0)"
        )
        con.execute(
            "INSERT INTO task_events (task_id, session_id, kind, status, detail, created) "
            "VALUES (10, 'sess_v2', 'task_done', 'done', 'verified', 120.0)"
        )
        con.execute(
            "INSERT INTO session_summaries (session_id, conversation_id, summary, language, created) "
            "VALUES ('sess_v2', 'conv_v2', 'V2 summary', 'mixed', 120.0)"
        )
        con.execute("INSERT INTO operation_durations (phase, duration_s, created) VALUES ('search', 1.25, 120.0)")
        con.commit()
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 1-5. Fresh DB, V2->V3 migration, idempotency, partial recovery, rollback
# ---------------------------------------------------------------------------


def test_fresh_db_creates_schema_v3_and_safe_permissions(tmp_path: Path) -> None:
    db_path = tmp_path / "private" / "tasks.sqlite"
    store = TaskStore(db_path, persist_transcripts=False)
    try:
        assert SCHEMA_VERSION == 3
        assert DEFAULT_CONVERSATION_MEMORY_TTL_S == 7 * 24 * 3600
        assert DEFAULT_TASK_RETENTION_TTL_S == 30 * 24 * 3600
        assert DEFAULT_PENDING_CLARIFICATION_TTL_S == 60
        assert store.db.execute("PRAGMA user_version").fetchone()[0] == 3
        assert store._table_exists("memory_state")
        task_cols = store._column_names("tasks")
        assert {"conversation_id", "checkpoint_json"}.issubset(task_cols)
        idx_names = {r[0] for r in store.db.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()}
        assert "idx_memory_state_expires" in idx_names
        assert "idx_tasks_conversation" in idx_names
        if sys.platform != "win32":
            assert stat.S_IMODE(db_path.stat().st_mode) == 0o600
            assert stat.S_IMODE(db_path.parent.stat().st_mode) == 0o700
    finally:
        store.close()


def test_v2_to_v3_migration_preserves_all_records_and_is_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "v2.sqlite"
    _create_v2_db(db_path)

    # First migration V2 -> V3
    store = TaskStore(db_path, persist_transcripts=False)
    try:
        assert store.db.execute("PRAGMA user_version").fetchone()[0] == 3
        t = store.get(10)
        assert t is not None and t.title == "Existing V2 task" and t.status == "done"
        assert t.conversation_id == "" and t.checkpoint_json == "{}"
        assert store.notes(10) == ["V2 note"]
        assert store.db.execute("SELECT COUNT(*) FROM history WHERE task_id=10").fetchone()[0] == 1
        assert store.db.execute("SELECT COUNT(*) FROM conversations WHERE id='conv_v2'").fetchone()[0] == 1
        assert store.db.execute("SELECT COUNT(*) FROM conversation_messages WHERE id='m_v2'").fetchone()[0] == 1
        assert store.db.execute("SELECT COUNT(*) FROM task_events WHERE task_id=10").fetchone()[0] == 1
        assert store.db.execute("SELECT COUNT(*) FROM session_summaries WHERE conversation_id='conv_v2'").fetchone()[0] == 1
        assert store.db.execute("SELECT COUNT(*) FROM operation_durations WHERE phase='search'").fetchone()[0] == 1
        assert store.db.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    finally:
        store.close()

    # Repeated reopen is a safe idempotent no-op.
    store2 = TaskStore(db_path, persist_transcripts=False)
    try:
        assert store2.db.execute("PRAGMA user_version").fetchone()[0] == 3
        assert store2.get(10) is not None
        assert store2.db.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 1
    finally:
        store2.close()


@pytest.mark.parametrize("premature_version", [2, 3])
def test_partial_migration_recovery_and_interrupted_rollback(tmp_path: Path, premature_version: int) -> None:
    db_path = tmp_path / f"partial_{premature_version}.sqlite"
    _create_v2_db(db_path)
    con = sqlite3.connect(db_path)
    con.execute("ALTER TABLE tasks ADD COLUMN conversation_id TEXT NOT NULL DEFAULT ''")
    con.execute(f"PRAGMA user_version = {premature_version}")
    con.commit()
    con.close()

    store = TaskStore(db_path, persist_transcripts=False)
    try:
        assert store.db.execute("PRAGMA user_version").fetchone()[0] == 3
        assert store._table_exists("memory_state")
        assert {"conversation_id", "checkpoint_json"}.issubset(store._column_names("tasks"))
        assert store.get(10) is not None
    finally:
        store.close()

    # Interrupted migration rolls back user_version cleanly.
    bad_db = tmp_path / "rollback.sqlite"
    _create_v2_db(bad_db)

    class _FailMidMigrate(TaskStore):
        def _migrate(self) -> None:
            self.db.execute("PRAGMA foreign_keys = OFF")
            try:
                self.db.execute("BEGIN IMMEDIATE")
                self.db.execute("ALTER TABLE tasks ADD COLUMN conversation_id TEXT NOT NULL DEFAULT ''")
                raise RuntimeError("simulated interruption")
            except Exception:
                self.db.rollback()
                raise
            finally:
                self.db.execute("PRAGMA foreign_keys = ON")

    with pytest.raises(RuntimeError, match="simulated interruption"):
        _FailMidMigrate(bad_db)

    check = sqlite3.connect(bad_db)
    try:
        assert check.execute("PRAGMA user_version").fetchone()[0] == 2
        cols = {r[1] for r in check.execute("PRAGMA table_info(tasks)").fetchall()}
        assert "conversation_id" not in cols
    finally:
        check.close()


# ---------------------------------------------------------------------------
# 6-9. Memory save/load, invalid JSON, oversized rejection, secret redaction
# ---------------------------------------------------------------------------


def test_memory_save_load_expiry_and_latest_active_conversation(tmp_path: Path) -> None:
    store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)
    try:
        saved = store.save_memory_state(
            "conv_1",
            {
                "active_language": "mixed",
                "intent": "youtube_search",
                "topic": "Python tutorials",
                "entities": ["YouTube", "Brave Browser"],
                "constraints": ["free_tier_only"],
                "decisions": ["use_direct_https"],
                "last_verified_result": {
                    "kind": "youtube_results",
                    "target_app": "com.brave.Browser",
                    "site": "www.youtube.com",
                    "query": "Python tutorials",
                    "element_count": 8,
                    "ok": True,
                    "verified": True,
                    "ts": 1000.0,
                },
            },
            session_id="sess_1",
            language="mixed",
            ttl_s=600.0,
            now=1000.0,
        )
        assert saved["expires_at"] == 1600.0
        assert len(saved["prompt_context"]) <= MAX_PROMPT_CONTEXT_CHARS
        assert "Topic: Python tutorials" in saved["prompt_context"]

        loaded = store.load_memory_state("conv_1", now=1200.0)
        assert loaded is not None
        assert loaded["state"]["topic"] == "Python tutorials"
        assert loaded["state"]["last_verified_result"]["element_count"] == 8
        assert store.latest_active_conversation(now=1200.0).id == "conv_1"  # type: ignore[union-attr]

        # Expired returns None by default.
        assert store.load_memory_state("conv_1", now=1700.0) is None
        assert store.latest_active_conversation(now=1700.0) is None
        assert store.load_memory_state("conv_1", now=1700.0, include_expired=True) is not None

        # Unsupported schema_version or corrupted JSON fails closed (returns None).
        store.db.execute("UPDATE memory_state SET schema_version=99 WHERE conversation_id='conv_1'")
        store.db.commit()
        assert store.load_memory_state("conv_1", now=1200.0) is None
        store.db.execute("UPDATE memory_state SET schema_version=1, state_json='{bad' WHERE conversation_id='conv_1'")
        store.db.commit()
        assert store.load_memory_state("conv_1", now=1200.0) is None
    finally:
        store.close()


@pytest.mark.parametrize(
    "bad_state",
    [
        "{not json",
        "[]",
        {"unknown_field": "x"},
        {"raw_transcript": "hello full utterance"},
        {"transcript": "hello full utterance"},
        {"messages": ["hi"]},
        {"active_language": "fr"},
        {"last_verified_result": {"ok": True, "verified": False}},
        {"topic": "a" * 200},
    ],
)
def test_memory_rejects_invalid_json_unknown_or_transcript_fields(tmp_path: Path, bad_state: Any) -> None:
    store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)
    try:
        with pytest.raises((ValueError, TypeError)):
            store.save_memory_state("conv_bad", bad_state)
    finally:
        store.close()


def test_oversized_memory_record_and_prompt_context_cap(tmp_path: Path) -> None:
    store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)
    try:
        huge = {
            "topic": "t" * 160,
            "entities": ["e" * 80 for _ in range(16)],
            "constraints": ["c" * 120 for _ in range(12)],
            "decisions": ["d" * 160 for _ in range(12)],
        }
        assert len(json.dumps(huge).encode("utf-8")) > MAX_MEMORY_RECORD_BYTES
        with pytest.raises(ValueError, match="4096"):
            store.save_memory_state("conv_big", huge)

        # Prompt context helper strictly caps at 1,500 chars.
        ctx = format_memory_context(huge)
        assert len(ctx) <= MAX_PROMPT_CONTEXT_CHARS
    finally:
        store.close()


def test_secret_redaction_in_memory_and_checkpoints(tmp_path: Path) -> None:
    secrets = [
        "sk-1234567890abcdefghijklmnop",
        "AIzaSyFAKEKEY1234567890123456789012345",
        "nvapi-1234567890abcdef",
        "Bearer abcdefghijklmnopqrstuvwxyz",
    ]
    store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)
    try:
        store.save_memory_state(
            "conv_sec",
            {
                "topic": f"Key {secrets[0]}",
                "entities": [secrets[1]],
                "constraints": [f"use {secrets[2]}"],
                "decisions": [f"hdr {secrets[3]}"],
            },
        )
        t = store.add("Task sec", session_id="s1")
        store.save_task_checkpoint(
            t.id,
            {
                "objective": f"Check {secrets[0]}",
                "failure_reason": f"err {secrets[1]} {secrets[2]} {secrets[3]}",
            },
            conversation_id="conv_sec",
        )
        loaded_m = store.load_memory_state("conv_sec")
        loaded_c = store.load_task_checkpoint(t.id)
        dump = repr(loaded_m) + repr(loaded_c)
        for s in secrets:
            assert s not in dump
        assert "[redacted]" in dump
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 10-11. Task checkpoints & verified vs unverified action integrity
# ---------------------------------------------------------------------------


def test_task_checkpoint_verified_vs_unverified_and_interrupted_recovery(tmp_path: Path) -> None:
    store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)
    try:
        t = store.add("YouTube search", activate=True, session_id="old_sess")
        # Unverified or ack-only actions must be rejected from completed_actions & verified_results.
        with pytest.raises(ValueError, match="verified=True"):
            store.save_task_checkpoint(t.id, {"completed_actions": [{"action": "navigate", "verified": False}]})
        with pytest.raises(ValueError, match="does not prove"):
            store.save_task_checkpoint(
                t.id, {"completed_actions": [{"action": "navigate", "verified": True, "evidence": "wire_ack"}]}
            )
        with pytest.raises(ValueError, match="verified=True"):
            store.save_task_checkpoint(t.id, {"verified_results": [{"kind": "url", "verified": False}]})

        ckpt = {
            "objective": "Search YouTube for Python tutorials",
            "current_stage": "navigating",
            "target_app": "com.brave.Browser",
            "target_website_or_path": "https://www.youtube.com/results",
            "query_or_reference": "Python tutorials",
            "completed_actions": [
                {"action": "discover_window", "verified": True, "evidence": "cg_window_id_correlated", "ts": 1.0}
            ],
            "verified_results": [
                {"kind": "window", "summary": "unique Brave window", "count": 1, "verified": True, "ts": 1.0}
            ],
            "pending_actions": [
                {"action": "submit_search", "mutating": True, "requires_verification": False, "status": "queued"}
            ],
            "failure_reason": "",
            "next_safe_step": "verify_navigation",
        }
        store.save_task_checkpoint(t.id, ckpt, conversation_id="conv_yt", now=50.0)
        loaded = store.load_task_checkpoint(t.id)
        assert loaded is not None
        assert loaded["query_or_reference"] == "Python tutorials"
        assert loaded["completed_actions"][0]["verified"] is True
        assert store.get(t.id).conversation_id == "conv_yt"  # type: ignore[union-attr]

        # Restart recovery marks active task partial and marks pending mutating action requiring verification.
        recovered = store.recover_interrupted()
        assert recovered == 1
        after_t = store.get(t.id)
        assert after_t is not None and after_t.status == "partial"
        after_c = store.load_task_checkpoint(t.id)
        assert after_c is not None
        assert after_c["current_stage"] == "interrupted_needs_verification"
        assert after_c["next_safe_step"] == "verify_state_before_continuing"
        assert after_c["pending_actions"][0]["requires_verification"] is True
        assert len(after_c["completed_actions"]) == 1

        # Unknown task & corrupt checkpoint JSON fail safely.
        with pytest.raises(ValueError, match="unknown task_id"):
            store.save_task_checkpoint(99999, {"objective": "x"})
        store.db.execute("UPDATE tasks SET checkpoint_json='{corrupt' WHERE id=?", (t.id,))
        store.db.commit()
        assert store.load_task_checkpoint(t.id) is None
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 12-16. Deletion, isolation, retention pruning, clear_all_history
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("foreign_keys", [False, True])
def test_conversation_task_deletion_isolation_and_clear_all(tmp_path: Path, foreign_keys: bool) -> None:
    store = TaskStore(tmp_path / f"iso_{int(foreign_keys)}.sqlite", session="sess_a", persist_transcripts=False)
    try:
        store.db.execute(f"PRAGMA foreign_keys={'ON' if foreign_keys else 'OFF'}")
        t_a = store.add("Task A", session_id="sess_a")
        store.note_for(t_a.id, "Note A")
        store.save_memory_state("conv_a", {"topic": "Topic A"}, active_task_id=t_a.id, session_id="sess_a")
        store.save_task_checkpoint(t_a.id, {"objective": "Obj A"}, conversation_id="conv_a")
        store.append_message("conv_a", role="user", content="raw user text A", task_id=t_a.id)
        store.save_session_summary("sess_a", "Sum A", conversation_id="conv_a")

        store.session = "sess_b"
        t_b = store.add("Task B", session_id="sess_b")
        store.note_for(t_b.id, "Note B")
        store.save_memory_state("conv_b", {"topic": "Topic B"}, active_task_id=t_b.id, session_id="sess_b")
        store.save_task_checkpoint(t_b.id, {"objective": "Obj B"}, conversation_id="conv_b")
        store.append_message("conv_b", role="user", content="raw user text B", task_id=t_b.id)
        store.save_session_summary("sess_b", "Sum B", conversation_id="conv_b")

        # Conversation-specific delete clears conv_a memory/summaries/messages, detaches Task A, leaves conv_b intact.
        assert store.delete_conversation("conv_a") is True
        assert store.delete_conversation("conv_a") is False  # repeat delete safe
        assert store.load_memory_state("conv_a") is None
        assert store.db.execute("SELECT COUNT(*) FROM session_summaries WHERE conversation_id='conv_a'").fetchone()[0] == 0
        assert store.db.execute("SELECT COUNT(*) FROM conversation_messages WHERE conversation_id='conv_a'").fetchone()[0] == 0
        assert store.get(t_a.id).conversation_id == ""  # type: ignore[union-attr]
        assert store.load_memory_state("conv_b") is not None
        assert store.db.execute("SELECT COUNT(*) FROM session_summaries WHERE conversation_id='conv_b'").fetchone()[0] == 1

        # Task-specific delete clears Task A checkpoint/notes/history/events, leaves Task B intact.
        assert store.delete_task(t_a.id) is True
        assert store.delete_task(t_a.id) is False  # repeat delete safe
        assert store.get(t_a.id) is None
        assert store.db.execute("SELECT COUNT(*) FROM notes WHERE task_id=?", (t_a.id,)).fetchone()[0] == 0
        assert store.db.execute("SELECT COUNT(*) FROM history WHERE task_id=?", (t_a.id,)).fetchone()[0] == 0
        assert store.db.execute("SELECT COUNT(*) FROM task_events WHERE task_id=?", (t_a.id,)).fetchone()[0] == 0
        assert store.load_task_checkpoint(t_b.id) is not None

        # Zero raw transcript persistence in conversation_messages.
        nonempty = store.db.execute(
            "SELECT COUNT(*) FROM conversation_messages WHERE length(content) > 0"
        ).fetchone()[0]
        assert nonempty == 0

        # delete_session clears conv_b memory_state too.
        assert store.delete_session("sess_b") == 1
        assert store.load_memory_state("conv_b") is None

        # clear_all_history empties memory_state along with everything else.
        store.save_memory_state("conv_c", {"topic": "Topic C"}, session_id="sess_c")
        assert store.clear_all_history() == 0
        assert store.db.execute("SELECT COUNT(*) FROM memory_state").fetchone()[0] == 0
    finally:
        store.close()


def test_retention_pruning_never_deletes_active_tasks(tmp_path: Path) -> None:
    store = TaskStore(tmp_path / "prune.sqlite", persist_transcripts=False)
    try:
        base = 10_000.0
        now = base + 40 * 24 * 3600  # 40 days later

        # Expired memory + old summary
        store.save_memory_state("conv_old", {"topic": "Old"}, ttl_s=60.0, now=base)
        store.save_session_summary("s_old", "Old summary", conversation_id="conv_old")
        store.db.execute("UPDATE session_summaries SET created=? WHERE conversation_id='conv_old'", (base,))

        # Fresh memory
        store.save_memory_state("conv_new", {"topic": "New"}, ttl_s=7 * 24 * 3600, now=now)

        # Old active task (must NOT be pruned!) and old terminal task (MUST be pruned!)
        t_active = store.add("Active long task", activate=True, session_id="s_old")
        store.db.execute("UPDATE tasks SET updated=? WHERE id=?", (base, t_active.id))
        t_done = store.add("Old done task", session_id="s_old")
        store.done(t_done.id)
        store.note_for(t_done.id, "Old note")
        store.db.execute("UPDATE tasks SET updated=? WHERE id=?", (base, t_done.id))
        store.db.execute("INSERT INTO operation_durations (phase, duration_s, created) VALUES ('p', 0.5, ?)", (base,))
        store.db.commit()

        pruned = store.prune_expired(now=now)
        assert pruned["memory_state"] == 1
        assert pruned["session_summaries"] == 1
        assert pruned["tasks"] == 1
        assert pruned["operation_durations"] == 1

        assert store.get(t_active.id) is not None  # active task preserved!
        assert store.get(t_done.id) is None
        assert store.db.execute("SELECT COUNT(*) FROM notes WHERE task_id=?", (t_done.id,)).fetchone()[0] == 0
        assert store.load_memory_state("conv_new", now=now) is not None
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 17-18. Zero raw audio/binary persistence
# ---------------------------------------------------------------------------


def test_raw_audio_bytes_rejected_everywhere(tmp_path: Path) -> None:
    store = TaskStore(tmp_path / "audio.sqlite", persist_transcripts=False)
    try:
        t = store.add("Audio guard", session_id="s1")
        with pytest.raises(TypeError, match="raw audio"):
            store.save_memory_state("conv_a", b"\x00\x01" * 16)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="raw audio"):
            store.save_memory_state("conv_a", {"topic": bytearray(b"\x01\x02")})
        with pytest.raises(TypeError, match="raw audio"):
            store.save_task_checkpoint(t.id, {"objective": memoryview(b"\x01\x02")})
        with pytest.raises(TypeError, match="raw audio"):
            store.append_message("conv_a", role="user", content=b"\x00\x01")  # type: ignore[arg-type]
    finally:
        store.close()
