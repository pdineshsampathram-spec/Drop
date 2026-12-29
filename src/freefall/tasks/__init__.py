"""Unified local SQLite task & memory store (stdlib `sqlite3` only).

Extends Freefall's original `tasks.sqlite` in place with versioned, atomic
migrations (`PRAGMA user_version = 3`) — never creating a second database.

Security & privacy guarantees:
- Owner-only directory (`0700`) and file (`0600`) permissions on POSIX.
- Refuses symlink database directories and symlink database files.
- Parameterized SQL everywhere; `PRAGMA foreign_keys = ON`.
- Secrets scrubbed via `freefall.redact.redact()`; typed values scrubbed via
  `typed_text.scrub()` on disk.
- Raw audio bytes are never persisted.
- Full voice/chat transcripts are NOT persisted unless `persist_transcripts=True`
  is explicitly enabled by the user (default `False`).
- `persist_goals=False` redacts task titles, summaries, and goals on disk.
- Existing Freefall v0 rows (`active`/`queued`/`done`, `notes`, `history`) are
  preserved across atomic table rebuild when widening the `status` CHECK constraint.
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import stat
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ..redact import redact
from ..typed_text import scrub as scrub_typed

SCHEMA_VERSION = 3
MEMORY_RECORD_SCHEMA_VERSION = 1
MAX_MEMORY_RECORD_BYTES = 4096
MAX_PROMPT_CONTEXT_CHARS = 1500
DEFAULT_CONVERSATION_MEMORY_TTL_S = 7 * 24 * 3600
DEFAULT_TASK_RETENTION_TTL_S = 30 * 24 * 3600
DEFAULT_PENDING_CLARIFICATION_TTL_S = 60

TaskStatus = Literal["queued", "active", "done", "partial", "paused", "failed", "cancelled"]
WireTaskState = Literal["active", "queued", "done", "stopped"]
VALID_STATUSES = frozenset({"queued", "active", "done", "partial", "paused", "failed", "cancelled"})
WIRE_STATES = frozenset({"active", "queued", "done", "stopped"})
TERMINAL_STATUSES = frozenset({"done", "failed", "cancelled"})
ACTIVE_LIKE_STATUSES = frozenset({"active", "queued", "paused", "partial"})


def map_status_to_wire(status: str, *, stopped: bool = False) -> WireTaskState:
    """Map internal SQLite `TaskStatus` onto the frozen `TaskUpdated.state` wire enum."""
    if stopped or status in ("failed", "cancelled", "partial"):
        return "stopped"
    if status == "paused":
        return "queued"
    if status in ("active", "queued", "done"):
        return status  # type: ignore[return-value]
    return "stopped"


def map_status_to_outcome(status: str, *, stopped: bool = False, asked: bool = False) -> str | None:
    """Map internal task status onto MCP `outcome` without altering wire `state`."""
    if stopped:
        return "stopped"
    if status in ("partial", "paused", "cancelled", "failed"):
        return "stopped" if status == "failed" else status
    wire = map_status_to_wire(status, stopped=stopped)
    if wire == "stopped":
        return "stopped"
    if wire == "done":
        return "needs_input" if asked else "completed"
    return None


ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    "queued": frozenset({"active", "paused", "partial", "done", "failed", "cancelled"}),
    "active": frozenset({"queued", "paused", "partial", "done", "failed", "cancelled"}),
    "paused": frozenset({"active", "queued", "partial", "done", "failed", "cancelled"}),
    "partial": frozenset({"active", "queued", "done", "failed", "cancelled"}),
    "done": frozenset({"active"}),
    "failed": frozenset({"active", "queued"}),
    "cancelled": frozenset({"active", "queued"}),
}

SCHEMA_V2 = """
CREATE TABLE IF NOT EXISTS tasks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  title TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('queued','active','done','partial','paused','failed','cancelled')),
  created REAL NOT NULL,
  updated REAL NOT NULL,
  session_id TEXT NOT NULL DEFAULT '',
  summary TEXT NOT NULL DEFAULT '',
  error TEXT NOT NULL DEFAULT '',
  parent_task_id INTEGER,
  phase TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS notes (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  task_id INTEGER,
  text TEXT NOT NULL,
  created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS history (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  task_id INTEGER,
  session TEXT,
  kind TEXT NOT NULL,
  text TEXT NOT NULL,
  created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS conversations (
  id TEXT PRIMARY KEY,
  session_id TEXT NOT NULL DEFAULT '',
  title TEXT NOT NULL DEFAULT '',
  language TEXT NOT NULL DEFAULT 'en',
  transcript_storage_enabled INTEGER NOT NULL DEFAULT 0,
  created REAL NOT NULL,
  updated REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS conversation_messages (
  id TEXT PRIMARY KEY,
  conversation_id TEXT NOT NULL,
  task_id INTEGER,
  role TEXT NOT NULL CHECK (role IN ('user','assistant')),
  content TEXT NOT NULL DEFAULT '',
  language TEXT NOT NULL DEFAULT 'en',
  route TEXT NOT NULL DEFAULT '',
  created REAL NOT NULL,
  FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_conv_messages_conv_ts
  ON conversation_messages(conversation_id, created, id);
CREATE TABLE IF NOT EXISTS task_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  task_id INTEGER NOT NULL,
  session_id TEXT NOT NULL DEFAULT '',
  kind TEXT NOT NULL,
  status TEXT NOT NULL,
  detail TEXT NOT NULL DEFAULT '',
  created REAL NOT NULL,
  FOREIGN KEY (task_id) REFERENCES tasks(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_task_events_task_ts
  ON task_events(task_id, created, id);
CREATE TABLE IF NOT EXISTS session_summaries (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT NOT NULL,
  conversation_id TEXT NOT NULL DEFAULT '',
  summary TEXT NOT NULL,
  language TEXT NOT NULL DEFAULT 'en',
  created REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_session_summaries_session
  ON session_summaries(session_id, created);
CREATE TABLE IF NOT EXISTS operation_durations (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  phase TEXT NOT NULL,
  duration_s REAL NOT NULL,
  created REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_op_durations_phase_ts
  ON operation_durations(phase, created);
"""

SCHEMA_V3_MEMORY = """
CREATE TABLE IF NOT EXISTS memory_state (
  conversation_id TEXT PRIMARY KEY,
  schema_version INTEGER NOT NULL DEFAULT 1,
  state_json TEXT NOT NULL DEFAULT '{}',
  active_task_id INTEGER,
  updated REAL NOT NULL,
  expires_at REAL NOT NULL,
  FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_memory_state_expires
  ON memory_state(expires_at);
CREATE INDEX IF NOT EXISTS idx_tasks_conversation
  ON tasks(conversation_id);
"""

_MEMORY_ALLOWED_KEYS = frozenset(
    {
        "active_language",
        "intent",
        "topic",
        "entities",
        "constraints",
        "decisions",
        "last_verified_result",
        "pending_clarification",
        "updated_at",
    }
)
_PENDING_CLARIFICATION_KEYS = frozenset(
    {
        "kind",
        "intent_id",
        "action",
        "intent",
        "query",
        "browser_hint",
        "browser_app",
        "website",
        "site_host",
        "destination_source",
        "missing_fields",
        "reply_lang",
        "attempts",
        "created_at",
        "expires_at",
    }
)
_ALLOWED_CLARIFICATION_KINDS = frozenset(
    {"youtube_search_query", "youtube_search_browser", "search_destination"}
)
_ALLOWED_CLARIFICATION_MISSING_FIELDS = frozenset({"query", "browser", "website"})
_ALLOWED_DESTINATION_SOURCES = frozenset({"explicit", "memory", "unresolved"})
_CONVERSATION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{3,80}$")
_MEMORY_FORBIDDEN_KEYS = frozenset(
    {
        "raw_transcript",
        "transcript",
        "raw_text",
        "utterance",
        "messages",
        "conversation",
        "user_text",
        "assistant_text",
        "audio",
        "pcm",
        "raw_audio",
    }
)
_LAST_RESULT_ALLOWED_KEYS = frozenset(
    {"kind", "target_app", "site", "query", "element_count", "ok", "verified", "ts"}
)
_CHECKPOINT_ALLOWED_KEYS = frozenset(
    {
        "objective",
        "current_stage",
        "target_app",
        "target_website_or_path",
        "query_or_reference",
        "completed_actions",
        "verified_results",
        "pending_actions",
        "failure_reason",
        "next_safe_step",
        "updated_at",
    }
)
_COMPLETED_ACTION_KEYS = frozenset({"action", "verified", "evidence", "detail", "ts"})
_VERIFIED_RESULT_KEYS = frozenset({"kind", "summary", "target", "count", "verified", "ts"})
_PENDING_ACTION_KEYS = frozenset({"action", "mutating", "requires_verification", "status", "detail"})
_ALLOWED_LANGS = frozenset({"en", "te", "mixed", "auto"})


def _reject_binary(val: Any) -> None:
    if isinstance(val, (bytes, bytearray, memoryview)):
        raise TypeError("raw audio/binary bytes must never be persisted in structured memory")


def _finite_number(val: Any, *, field: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"field {field!r} must be a finite number")
    return float(val)


def _clean_strict_str(val: Any, *, field: str, limit: int, on_disk: bool) -> str:
    _reject_binary(val)
    if not isinstance(val, str):
        raise ValueError(f"field {field!r} must be a string")
    # Redact secrets first so redaction markers are checked against the same bounded limit.
    cleaned = redact(val.strip())
    if on_disk:
        cleaned = scrub_typed(cleaned)
    if len(cleaned) > limit:
        raise ValueError(f"field {field!r} exceeds max length of {limit} chars")
    return cleaned


def _clean_str_list(val: Any, *, field: str, max_items: int, item_limit: int, on_disk: bool) -> list[str]:
    _reject_binary(val)
    if not isinstance(val, list):
        raise ValueError(f"field {field!r} must be a list of strings")
    if len(val) > max_items:
        raise ValueError(f"field {field!r} exceeds max item count of {max_items}")
    out: list[str] = []
    for item in val:
        cleaned = _clean_strict_str(item, field=field, limit=item_limit, on_disk=on_disk)
        if cleaned:
            out.append(cleaned)
    return out


def _parse_json_obj(raw: dict[str, Any] | str, *, label: str) -> dict[str, Any]:
    _reject_binary(raw)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"invalid JSON for {label}") from exc
    elif isinstance(raw, dict):
        parsed = raw
    else:
        raise ValueError(f"{label} must be a JSON object or dict")
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} must be a JSON object")
    return parsed


def _dump_bounded_json(obj: dict[str, Any], *, label: str) -> str:
    serialized = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)
    if len(serialized.encode("utf-8")) > MAX_MEMORY_RECORD_BYTES:
        raise ValueError(f"{label} exceeds maximum size of {MAX_MEMORY_RECORD_BYTES} bytes")
    return serialized


def _validate_memory_state(raw: dict[str, Any] | str, *, on_disk: bool, now: float) -> tuple[dict[str, Any], str]:
    obj = _parse_json_obj(raw, label="memory_state")
    bad_forbidden = sorted(k for k in obj if k in _MEMORY_FORBIDDEN_KEYS)
    if bad_forbidden:
        raise ValueError(f"forbidden raw transcript/audio field(s) in memory_state: {', '.join(bad_forbidden)}")
    unknown = sorted(k for k in obj if k not in _MEMORY_ALLOWED_KEYS)
    if unknown:
        raise ValueError(f"unsupported field(s) in memory_state: {', '.join(unknown)}")

    clean: dict[str, Any] = {}
    if "active_language" in obj:
        lang = _clean_strict_str(obj["active_language"], field="active_language", limit=16, on_disk=on_disk).lower()
        if lang not in _ALLOWED_LANGS:
            raise ValueError(f"unsupported active_language: {lang!r}")
        clean["active_language"] = lang
    for key, lim in (("intent", 80), ("topic", 160)):
        if key in obj:
            clean[key] = _clean_strict_str(obj[key], field=key, limit=lim, on_disk=on_disk)
    for key, max_items, item_lim in (
        ("entities", 16, 80),
        ("constraints", 12, 120),
        ("decisions", 12, 160),
    ):
        if key in obj:
            clean[key] = _clean_str_list(obj[key], field=key, max_items=max_items, item_limit=item_lim, on_disk=on_disk)
    if "last_verified_result" in obj and obj["last_verified_result"] is not None:
        lvr = obj["last_verified_result"]
        _reject_binary(lvr)
        if not isinstance(lvr, dict):
            raise ValueError("field 'last_verified_result' must be an object")
        bad_lvr = sorted(k for k in lvr if k not in _LAST_RESULT_ALLOWED_KEYS)
        if bad_lvr:
            raise ValueError(f"unsupported field(s) in last_verified_result: {', '.join(bad_lvr)}")
        if lvr.get("verified") is not True and lvr.get("ok") is True:
            raise ValueError("last_verified_result with ok=True requires verified=True")
        clean_lvr: dict[str, Any] = {}
        for sk in ("kind", "target_app", "site", "query"):
            if sk in lvr:
                clean_lvr[sk] = _clean_strict_str(lvr[sk], field=f"last_verified_result.{sk}", limit=160, on_disk=on_disk)
        if "element_count" in lvr:
            ec = lvr["element_count"]
            if isinstance(ec, bool) or not isinstance(ec, int) or ec < 0:
                raise ValueError("field 'last_verified_result.element_count' must be a non-negative int")
            clean_lvr["element_count"] = ec
        for bk in ("ok", "verified"):
            if bk in lvr:
                if not isinstance(lvr[bk], bool):
                    raise ValueError(f"field 'last_verified_result.{bk}' must be a boolean")
                clean_lvr[bk] = lvr[bk]
        if "ts" in lvr:
            clean_lvr["ts"] = _finite_number(lvr["ts"], field="last_verified_result.ts")
        clean["last_verified_result"] = clean_lvr
    if "pending_clarification" in obj and obj["pending_clarification"] is not None:
        pc = obj["pending_clarification"]
        _reject_binary(pc)
        if not isinstance(pc, dict):
            raise ValueError("field 'pending_clarification' must be an object")
        bad_pc = sorted(k for k in pc if k not in _PENDING_CLARIFICATION_KEYS)
        if bad_pc:
            raise ValueError(f"unsupported field(s) in pending_clarification: {', '.join(bad_pc)}")
        kind = _clean_strict_str(pc.get("kind", ""), field="pending_clarification.kind", limit=48, on_disk=on_disk)
        if kind not in _ALLOWED_CLARIFICATION_KINDS:
            raise ValueError(f"unsupported pending_clarification kind: {kind!r}")
        attempts = pc.get("attempts", 1)
        if isinstance(attempts, bool) or not isinstance(attempts, int) or not (1 <= attempts <= 2):
            raise ValueError("pending_clarification.attempts must be an int in [1, 2]")
        c_ts = _finite_number(pc["created_at"], field="pending_clarification.created_at")
        e_ts = _finite_number(pc["expires_at"], field="pending_clarification.expires_at")
        if e_ts <= c_ts:
            raise ValueError("pending_clarification.expires_at must be greater than created_at")
        if (e_ts - c_ts) > (DEFAULT_PENDING_CLARIFICATION_TTL_S + 2.0):
            raise ValueError("pending_clarification TTL exceeds maximum allowed window")
        lang_pc = _clean_strict_str(
            pc.get("reply_lang", "en"), field="pending_clarification.reply_lang", limit=16, on_disk=on_disk
        ).lower()
        if lang_pc not in _ALLOWED_LANGS:
            raise ValueError(f"unsupported pending_clarification.reply_lang: {lang_pc!r}")
        clean_pc: dict[str, Any] = {
            "kind": kind,
            "reply_lang": lang_pc,
            "attempts": attempts,
            "created_at": c_ts,
            "expires_at": e_ts,
        }
        for sk, slim in (
            ("intent_id", 64),
            ("action", 32),
            ("intent", 48),
            ("query", 160),
            ("browser_hint", 64),
            ("browser_app", 64),
            ("website", 64),
            ("site_host", 64),
        ):
            if sk in pc:
                clean_pc[sk] = _clean_strict_str(pc[sk], field=f"pending_clarification.{sk}", limit=slim, on_disk=on_disk)
        if "destination_source" in pc:
            ds = _clean_strict_str(
                pc["destination_source"], field="pending_clarification.destination_source", limit=32, on_disk=on_disk
            ).lower()
            if ds not in _ALLOWED_DESTINATION_SOURCES:
                raise ValueError(f"unsupported pending_clarification.destination_source: {ds!r}")
            clean_pc["destination_source"] = ds
        if "missing_fields" in pc:
            mf = pc["missing_fields"]
            if not isinstance(mf, (list, tuple)) or len(mf) > 4:
                raise ValueError("pending_clarification.missing_fields must be a bounded list")
            clean_mf: list[str] = []
            for item in mf:
                tok = _clean_strict_str(item, field="pending_clarification.missing_fields[]", limit=24, on_disk=on_disk)
                if tok not in _ALLOWED_CLARIFICATION_MISSING_FIELDS:
                    raise ValueError(f"unsupported pending_clarification missing field: {tok!r}")
                clean_mf.append(tok)
            clean_pc["missing_fields"] = clean_mf
        clean["pending_clarification"] = clean_pc
    clean["updated_at"] = _finite_number(obj["updated_at"], field="updated_at") if "updated_at" in obj else float(now)
    return clean, _dump_bounded_json(clean, label="memory_state")


def _validate_task_checkpoint(raw: dict[str, Any] | str, *, on_disk: bool, now: float) -> tuple[dict[str, Any], str]:
    obj = _parse_json_obj(raw, label="checkpoint_json")
    bad_forbidden = sorted(k for k in obj if k in _MEMORY_FORBIDDEN_KEYS)
    if bad_forbidden:
        raise ValueError(f"forbidden raw transcript/audio field(s) in checkpoint_json: {', '.join(bad_forbidden)}")
    unknown = sorted(k for k in obj if k not in _CHECKPOINT_ALLOWED_KEYS)
    if unknown:
        raise ValueError(f"unsupported field(s) in checkpoint_json: {', '.join(unknown)}")

    clean: dict[str, Any] = {}
    for key, lim in (
        ("objective", 240),
        ("current_stage", 80),
        ("target_app", 120),
        ("target_website_or_path", 240),
        ("query_or_reference", 200),
        ("failure_reason", 240),
        ("next_safe_step", 200),
    ):
        if key in obj:
            clean[key] = _clean_strict_str(obj[key], field=key, limit=lim, on_disk=on_disk)

    if "completed_actions" in obj:
        ca = obj["completed_actions"]
        _reject_binary(ca)
        if not isinstance(ca, list) or len(ca) > 20:
            raise ValueError("field 'completed_actions' must be a list of at most 20 objects")
        items: list[dict[str, Any]] = []
        for entry in ca:
            _reject_binary(entry)
            if not isinstance(entry, dict):
                raise ValueError("completed_actions entries must be objects with verified=True")
            bad = sorted(k for k in entry if k not in _COMPLETED_ACTION_KEYS)
            if bad:
                raise ValueError(f"unsupported field(s) in completed_actions entry: {', '.join(bad)}")
            if entry.get("verified") is not True:
                raise ValueError("only freshly verified actions (verified=True) may enter completed_actions")
            item: dict[str, Any] = {
                "action": _clean_strict_str(entry.get("action", ""), field="completed_actions.action", limit=120, on_disk=on_disk),
                "verified": True,
            }
            if not item["action"]:
                raise ValueError("completed_actions.action cannot be empty")
            if "evidence" in entry:
                ev = _clean_strict_str(entry["evidence"], field="completed_actions.evidence", limit=80, on_disk=on_disk)
                if ev.lower() in ("wire_ack", "tool_call", "ack_only", "dispatched"):
                    raise ValueError(f"evidence {ev!r} does not prove verified completion")
                item["evidence"] = ev
            if "detail" in entry:
                item["detail"] = _clean_strict_str(entry["detail"], field="completed_actions.detail", limit=160, on_disk=on_disk)
            if "ts" in entry:
                item["ts"] = _finite_number(entry["ts"], field="completed_actions.ts")
            items.append(item)
        clean["completed_actions"] = items

    if "verified_results" in obj:
        vr = obj["verified_results"]
        _reject_binary(vr)
        if not isinstance(vr, list) or len(vr) > 12:
            raise ValueError("field 'verified_results' must be a list of at most 12 objects")
        vitems: list[dict[str, Any]] = []
        for entry in vr:
            _reject_binary(entry)
            if not isinstance(entry, dict):
                raise ValueError("verified_results entries must be objects with verified=True")
            bad = sorted(k for k in entry if k not in _VERIFIED_RESULT_KEYS)
            if bad:
                raise ValueError(f"unsupported field(s) in verified_results entry: {', '.join(bad)}")
            if entry.get("verified") is not True:
                raise ValueError("only verified results (verified=True) may enter verified_results")
            vitem: dict[str, Any] = {"verified": True}
            for sk, slim in (("kind", 64), ("summary", 160), ("target", 160)):
                if sk in entry:
                    vitem[sk] = _clean_strict_str(entry[sk], field=f"verified_results.{sk}", limit=slim, on_disk=on_disk)
            if "count" in entry:
                cnt = entry["count"]
                if isinstance(cnt, bool) or not isinstance(cnt, int) or cnt < 0:
                    raise ValueError("field 'verified_results.count' must be a non-negative int")
                vitem["count"] = cnt
            if "ts" in entry:
                vitem["ts"] = _finite_number(entry["ts"], field="verified_results.ts")
            vitems.append(vitem)
        clean["verified_results"] = vitems

    if "pending_actions" in obj:
        pa = obj["pending_actions"]
        _reject_binary(pa)
        if not isinstance(pa, list) or len(pa) > 20:
            raise ValueError("field 'pending_actions' must be a list of at most 20 objects")
        pitems: list[dict[str, Any]] = []
        for entry in pa:
            _reject_binary(entry)
            if not isinstance(entry, dict):
                raise ValueError("pending_actions entries must be objects")
            bad = sorted(k for k in entry if k not in _PENDING_ACTION_KEYS)
            if bad:
                raise ValueError(f"unsupported field(s) in pending_actions entry: {', '.join(bad)}")
            pitem: dict[str, Any] = {
                "action": _clean_strict_str(entry.get("action", ""), field="pending_actions.action", limit=120, on_disk=on_disk),
            }
            if not pitem["action"]:
                raise ValueError("pending_actions.action cannot be empty")
            for bk in ("mutating", "requires_verification"):
                if bk in entry:
                    if not isinstance(entry[bk], bool):
                        raise ValueError(f"field 'pending_actions.{bk}' must be a boolean")
                    pitem[bk] = entry[bk]
            for sk, slim in (("status", 64), ("detail", 160)):
                if sk in entry:
                    pitem[sk] = _clean_strict_str(entry[sk], field=f"pending_actions.{sk}", limit=slim, on_disk=on_disk)
            pitems.append(pitem)
        clean["pending_actions"] = pitems

    clean["updated_at"] = _finite_number(obj["updated_at"], field="updated_at") if "updated_at" in obj else float(now)
    return clean, _dump_bounded_json(clean, label="checkpoint_json")


def format_memory_context(state: dict[str, Any], *, max_chars: int = MAX_PROMPT_CONTEXT_CHARS) -> str:
    """Format validated structured memory into bounded prompt context (<= 1,500 chars)."""
    limit = min(MAX_PROMPT_CONTEXT_CHARS, max(0, int(max_chars)))
    if not isinstance(state, dict) or limit == 0:
        return ""
    lines: list[str] = []
    for label, key in (("Language", "active_language"), ("Intent", "intent"), ("Topic", "topic")):
        val = state.get(key)
        if isinstance(val, str) and val.strip():
            lines.append(f"{label}: {val.strip()}")
    for label, key in (("Entities", "entities"), ("Constraints", "constraints"), ("Decisions", "decisions")):
        vals = state.get(key)
        if isinstance(vals, list) and vals:
            lines.append(f"{label}: " + ", ".join(str(v) for v in vals if str(v).strip()))
    lvr = state.get("last_verified_result")
    if isinstance(lvr, dict) and lvr.get("verified") is True:
        parts = [
            f"{k}={lvr[k]}"
            for k in ("kind", "target_app", "site", "query", "element_count")
            if k in lvr and str(lvr[k]).strip()
        ]
        if parts:
            lines.append("Last verified result: " + ", ".join(parts))
    return "\n".join(lines)[:limit]


def _safe_text(text: str, *, limit: int, on_disk: bool = False) -> str:
    clean = redact(str(text or ""))
    if on_disk:
        clean = scrub_typed(clean)
    return clean[:limit]


@dataclass
class Task:
    id: int
    title: str
    status: str
    session_id: str = ""
    summary: str = ""
    error: str = ""
    parent_task_id: int | None = None
    phase: str = ""
    created: float = 0.0
    updated: float = 0.0
    conversation_id: str = ""
    checkpoint_json: str = "{}"


@dataclass(frozen=True)
class ConversationRecord:
    id: str
    session_id: str
    title: str
    language: str
    transcript_storage_enabled: bool
    created: float
    updated: float


@dataclass(frozen=True)
class ConversationMessage:
    id: str
    conversation_id: str
    task_id: int | None
    role: Literal["user", "assistant"]
    content: str
    language: str
    route: str
    created: float


@dataclass(frozen=True)
class TaskEvent:
    id: int
    task_id: int
    session_id: str
    kind: str
    status: str
    detail: str
    created: float


@dataclass(frozen=True)
class SessionSummary:
    id: int
    session_id: str
    conversation_id: str
    summary: str
    language: str
    created: float


class TaskStore:
    """Authoritative SQLite store for tasks, notes, history, conversations, and summaries.

    `next_id`: shared counter passed by `Hub` so task ids never collide across
    reconnects (public #1039). Without it, SQLite AUTOINCREMENT starts at 1.
    """

    def __init__(
        self,
        path: str | Path = ":memory:",
        session: str = "",
        next_id: Callable[[], int] | None = None,
        *,
        persist_goals: bool = True,
        persist_transcripts: bool = False,
        max_messages_per_conversation: int = 500,
    ):
        in_memory = str(path) == ":memory:"
        self._path = None if in_memory else Path(path)
        self.on_disk = not in_memory
        self.session = session
        self.next_id = next_id
        self.persist_goals = bool(persist_goals)
        self.persist_transcripts = bool(persist_transcripts)
        self.max_messages_per_conversation = max(20, int(max_messages_per_conversation))
        self._raw_notes: dict[int, str] = {}
        self._raw_titles: dict[int, str] = {}

        if not in_memory and self._path is not None:
            self._ensure_safe_path(self._path)
        self.db = sqlite3.connect(str(path))
        try:
            self.db.execute("PRAGMA foreign_keys = ON")
            if self.on_disk and self._path is not None:
                self.db.execute("PRAGMA busy_timeout = 5000")
                self.db.execute("PRAGMA journal_mode = WAL")
                if sys.platform != "win32" and self._path.exists():
                    try:
                        os.chmod(self._path, 0o600)
                    except OSError:
                        pass
            self._migrate()
            if in_memory:
                self.db.execute("CREATE INDEX IF NOT EXISTS notes_by_task ON notes(task_id)")
        except sqlite3.DatabaseError:
            self.db.close()
            raise RuntimeError("task store database is corrupted or unreadable") from None

    @staticmethod
    def _ensure_safe_path(db_path: Path) -> None:
        parent = db_path.parent
        if parent.exists():
            pst = os.lstat(parent)
            if stat.S_ISLNK(pst.st_mode):
                raise RuntimeError("Refusing symlink task store directory.")
        else:
            parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            if sys.platform != "win32":
                os.chmod(parent, 0o700)
        if os.path.lexists(db_path):
            fst = os.lstat(db_path)
            if stat.S_ISLNK(fst.st_mode):
                raise RuntimeError("Refusing symlink task store database file.")

    def _table_exists(self, name: str) -> bool:
        row = self.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()
        return row is not None

    def _column_names(self, table: str) -> set[str]:
        return {r[1] for r in self.db.execute(f"PRAGMA table_info({table})").fetchall()}

    def _needs_tasks_rebuild(self) -> bool:
        row = self.db.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='tasks'").fetchone()
        if not row or not row[0]:
            return False
        ddl = row[0]
        required = ("'partial'", "'paused'", "'failed'", "'cancelled'")
        cols = self._column_names("tasks")
        needed_cols = {"session_id", "summary", "error", "parent_task_id", "phase"}
        return any(tok not in ddl for tok in required) or not needed_cols.issubset(cols)

    def _migrate(self) -> None:
        version = int(self.db.execute("PRAGMA user_version").fetchone()[0])
        has_tasks = self._table_exists("tasks")
        has_v3_table = self._table_exists("memory_state")
        task_cols = self._column_names("tasks") if has_tasks else set()
        has_v3_cols = {"conversation_id", "checkpoint_json"}.issubset(task_cols)
        if version >= SCHEMA_VERSION and has_tasks and not self._needs_tasks_rebuild() and has_v3_table and has_v3_cols:
            return
        self.db.execute("PRAGMA foreign_keys = OFF")
        try:
            self.db.execute("BEGIN IMMEDIATE")
            if self._table_exists("tasks") and self._needs_tasks_rebuild():
                existing_cols = self._column_names("tasks")
                sel_session = "session_id" if "session_id" in existing_cols else "''"
                sel_summary = "summary" if "summary" in existing_cols else "''"
                sel_error = "error" if "error" in existing_cols else "''"
                sel_parent = "parent_task_id" if "parent_task_id" in existing_cols else "NULL"
                sel_phase = "phase" if "phase" in existing_cols else "''"
                sel_conv = "conversation_id" if "conversation_id" in existing_cols else "''"
                sel_ckpt = "checkpoint_json" if "checkpoint_json" in existing_cols else "'{}'"
                self.db.execute("DROP TABLE IF EXISTS tasks_new")
                self.db.execute(
                    """
                    CREATE TABLE tasks_new (
                      id INTEGER PRIMARY KEY AUTOINCREMENT,
                      title TEXT NOT NULL,
                      status TEXT NOT NULL CHECK (
                        status IN ('queued','active','done','partial','paused','failed','cancelled')
                      ),
                      created REAL NOT NULL,
                      updated REAL NOT NULL,
                      session_id TEXT NOT NULL DEFAULT '',
                      summary TEXT NOT NULL DEFAULT '',
                      error TEXT NOT NULL DEFAULT '',
                      parent_task_id INTEGER,
                      phase TEXT NOT NULL DEFAULT '',
                      conversation_id TEXT NOT NULL DEFAULT '',
                      checkpoint_json TEXT NOT NULL DEFAULT '{}'
                    )
                    """
                )
                self.db.execute(
                    f"""
                    INSERT INTO tasks_new
                      (id, title, status, created, updated, session_id, summary, error, parent_task_id, phase,
                       conversation_id, checkpoint_json)
                    SELECT id, title, status, created, updated,
                           {sel_session}, {sel_summary}, {sel_error}, {sel_parent}, {sel_phase},
                           {sel_conv}, {sel_ckpt}
                    FROM tasks
                    """
                )
                self.db.execute("DROP TABLE tasks")
                self.db.execute("ALTER TABLE tasks_new RENAME TO tasks")
            # Execute individual statements inside the active transaction (executescript auto-commits!).
            for stmt in SCHEMA_V2.split(";"):
                cleaned = stmt.strip()
                if cleaned:
                    self.db.execute(cleaned)
            # Additive V3 columns on existing V2 `tasks` (no destructive table rebuild).
            current_task_cols = self._column_names("tasks")
            if "conversation_id" not in current_task_cols:
                self.db.execute("ALTER TABLE tasks ADD COLUMN conversation_id TEXT NOT NULL DEFAULT ''")
            if "checkpoint_json" not in current_task_cols:
                self.db.execute("ALTER TABLE tasks ADD COLUMN checkpoint_json TEXT NOT NULL DEFAULT '{}'")
            for stmt in SCHEMA_V3_MEMORY.split(";"):
                cleaned = stmt.strip()
                if cleaned:
                    self.db.execute(cleaned)
            self.db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise
        finally:
            self.db.execute("PRAGMA foreign_keys = ON")

    def recover_interrupted(self, *, exclude_session: str = "") -> int:
        """Mark stale `active` tasks from prior server runs honestly as `partial`."""
        now = time.time()
        reason = "Interrupted before completion (server restarted)"
        with self.db:
            if exclude_session:
                stale = self.db.execute(
                    "SELECT id, checkpoint_json FROM tasks WHERE status='active' AND session_id != ?",
                    (exclude_session,),
                ).fetchall()
            else:
                stale = self.db.execute("SELECT id, checkpoint_json FROM tasks WHERE status='active'").fetchall()
            for tid, raw_ckpt in stale:
                new_ckpt_json: str | None = None
                if isinstance(raw_ckpt, str) and raw_ckpt.strip() not in ("", "{}"):
                    try:
                        parsed = json.loads(raw_ckpt)
                        if isinstance(parsed, dict):
                            parsed["next_safe_step"] = "verify_state_before_continuing"
                            parsed["current_stage"] = "interrupted_needs_verification"
                            pending = parsed.get("pending_actions")
                            if isinstance(pending, list):
                                for entry in pending:
                                    if isinstance(entry, dict):
                                        entry["requires_verification"] = True
                            parsed["updated_at"] = now
                            serialized = json.dumps(
                                parsed, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False
                            )
                            if len(serialized.encode("utf-8")) <= MAX_MEMORY_RECORD_BYTES:
                                new_ckpt_json = serialized
                    except (ValueError, TypeError):
                        new_ckpt_json = None
                if new_ckpt_json is not None:
                    self.db.execute(
                        "UPDATE tasks SET status='partial', summary=CASE WHEN summary='' THEN ? ELSE summary END, "
                        "checkpoint_json=?, updated=? WHERE id=?",
                        (reason, new_ckpt_json, now, tid),
                    )
                else:
                    self.db.execute(
                        "UPDATE tasks SET status='partial', summary=CASE WHEN summary='' THEN ? ELSE summary END, "
                        "updated=? WHERE id=?",
                        (reason, now, tid),
                    )
                self._record_event(int(tid), "task_interrupted", "partial", reason)
        return len(stale)

    def close(self) -> None:
        self.db.close()

    def _row(self, r) -> Task:
        tid = int(r[0])
        title = self._raw_titles.get(tid, r[1])
        return Task(
            id=tid,
            title=title,
            status=r[2],
            session_id=r[3] or "",
            summary=r[4] or "",
            error=r[5] or "",
            parent_task_id=r[6],
            phase=r[7] or "",
            created=float(r[8] or 0.0),
            updated=float(r[9] or 0.0),
            conversation_id=r[10] or "",
            checkpoint_json=r[11] or "{}",
        )

    _SELECT_TASK = (
        "SELECT id, title, status, session_id, summary, error, parent_task_id, phase, created, updated, "
        "conversation_id, checkpoint_json FROM tasks"
    )

    def _record_event(
        self, task_id: int, kind: str, status: str, detail: str = "", *, session_id: str | None = None
    ) -> None:
        safe_detail = _safe_text(detail, limit=400, on_disk=self.on_disk)
        sid = self.session if session_id is None else str(session_id)
        self.db.execute(
            "INSERT INTO task_events (task_id, session_id, kind, status, detail, created) VALUES (?,?,?,?,?,?)",
            (task_id, sid, kind, status, safe_detail, time.time()),
        )

    def record_event(
        self, task_id: int, kind: str, status: str, detail: str = "", *, session_id: str | None = None
    ) -> None:
        """Record one privacy-safe structured task event without changing task status."""
        if self.get(task_id) is None:
            return
        with self.db:
            self._record_event(task_id, kind, status, detail, session_id=session_id)

    def add(
        self,
        title: str,
        activate: bool = False,
        *,
        parent_task_id: int | None = None,
        phase: str = "",
        session_id: str | None = None,
        conversation_id: str = "",
    ) -> Task:
        now = time.time()
        # Allocate the id before mutating anything (public #1178 review).
        new_id = self.next_id() if self.next_id else None
        sid = self.session if session_id is None else session_id
        cid = str(conversation_id or "").strip()
        status = "queued"
        stored_title = title if (self.persist_goals or not self.on_disk) else "[redacted task]"
        with self.db:
            if activate or self.active() is None:
                self._deactivate()
                status = "active"
            cur = self.db.execute(
                "INSERT INTO tasks (id, title, status, created, updated, session_id, summary, error, "
                "parent_task_id, phase, conversation_id, checkpoint_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (new_id, stored_title, status, now, now, sid, "", "", parent_task_id, phase, cid, "{}"),
            )
            tid = int(cur.lastrowid)
            if stored_title != title:
                self._raw_titles[tid] = title
            self._record_event(tid, "task_add", status, "")
        self.log("task_add", title if self.persist_goals else "[redacted task]", tid)
        return self.get(tid) or Task(tid, title, status, session_id=sid, created=now, updated=now, conversation_id=cid)

    def _deactivate(self) -> None:
        self.db.execute("UPDATE tasks SET status='queued', updated=? WHERE status='active'", (time.time(),))

    def transition(
        self,
        task_id: int,
        new_status: TaskStatus,
        *,
        summary: str | None = None,
        error: str | None = None,
        phase: str | None = None,
        event_kind: str | None = None,
        detail: str = "",
    ) -> Task | None:
        if new_status not in VALID_STATUSES:
            raise ValueError(f"invalid task status {new_status!r}")
        current = self.get(task_id)
        if current is None:
            return None
        if current.status != new_status and new_status not in ALLOWED_TRANSITIONS.get(current.status, frozenset()):
            raise ValueError(f"cannot transition task #{task_id} from {current.status!r} to {new_status!r}")
        now = time.time()
        next_summary = (
            current.summary
            if summary is None
            else (
                ""
                if (not self.persist_goals and self.on_disk)
                else _safe_text(summary, limit=4000, on_disk=self.on_disk)
            )
        )
        next_error = current.error if error is None else _safe_text(error, limit=400, on_disk=self.on_disk)
        next_phase = current.phase if phase is None else _safe_text(phase, limit=120, on_disk=self.on_disk)
        with self.db:
            if new_status == "active" and current.status != "active":
                self._deactivate()
            self.db.execute(
                "UPDATE tasks SET status=?, summary=?, error=?, phase=?, updated=? WHERE id=?",
                (new_status, next_summary, next_error, next_phase, now, task_id),
            )
            self._record_event(
                task_id, event_kind or f"task_{new_status}", new_status, detail or next_error or next_summary
            )
        return self.get(task_id)

    def activate(self, task_id: int) -> Task | None:
        current = self.get(task_id)
        if current is None:
            return None
        self._deactivate()
        self.db.execute("UPDATE tasks SET status='active', updated=? WHERE id=?", (time.time(), task_id))
        self._record_event(task_id, "task_activate", "active", "")
        self.db.commit()
        self.log("task_activate", "", task_id)
        return self.get(task_id)

    def done(self, task_id: int) -> Task | None:
        if self.get(task_id) is None:
            return None
        self.db.execute("UPDATE tasks SET status='done', updated=? WHERE id=?", (time.time(), task_id))
        self._record_event(task_id, "task_done", "done", "")
        self.db.commit()
        self.log("task_done", "", task_id)
        return self.get(task_id)

    def mark_partial(self, task_id: int, summary: str = "") -> Task | None:
        t = self.transition(task_id, "partial", summary=summary, event_kind="task_partial", detail=summary)
        if t is not None:
            self.log("task_partial", summary if self.persist_goals else "", task_id)
        return t

    def pause(self, task_id: int, reason: str = "") -> Task | None:
        t = self.transition(task_id, "paused", event_kind="task_pause", detail=reason)
        if t is not None:
            self.log("task_pause", reason, task_id)
        return t

    def resume(self, task_id: int) -> Task | None:
        t = self.transition(task_id, "active", event_kind="task_resume")
        if t is not None:
            self.log("task_resume", "", task_id)
        return t

    def fail(self, task_id: int, error: str = "") -> Task | None:
        t = self.transition(task_id, "failed", error=error, event_kind="task_failed", detail=error)
        if t is not None:
            self.log("task_failed", _safe_text(error, limit=300, on_disk=self.on_disk), task_id)
        return t

    def cancel(self, task_id: int, reason: str = "") -> Task | None:
        t = self.transition(task_id, "cancelled", error=reason, event_kind="task_cancelled", detail=reason)
        if t is not None:
            self.log("task_cancelled", reason, task_id)
        return t

    def get(self, task_id: int) -> Task | None:
        r = self.db.execute(f"{self._SELECT_TASK} WHERE id=?", (task_id,)).fetchone()
        return self._row(r) if r else None

    def active(self) -> Task | None:
        r = self.db.execute(f"{self._SELECT_TASK} WHERE status='active' ORDER BY updated DESC").fetchone()
        return self._row(r) if r else None

    def list(self, status: str | None = None, *, session_id: str | None = None) -> list[Task]:
        clauses: list[str] = []
        params: list[object] = []
        if status:
            clauses.append("status=?")
            params.append(status)
        if session_id is not None:
            clauses.append("session_id=?")
            params.append(session_id)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.db.execute(f"{self._SELECT_TASK}{where} ORDER BY id", tuple(params))
        return [self._row(r) for r in rows]

    def recent(self, limit: int, *, session_id: str | None = None) -> list[Task]:
        if session_id is not None:
            rows = self.db.execute(
                f"{self._SELECT_TASK} WHERE session_id=? ORDER BY id DESC LIMIT ?", (session_id, max(1, int(limit)))
            )
        else:
            rows = self.db.execute(f"{self._SELECT_TASK} ORDER BY id DESC LIMIT ?", (max(1, int(limit)),))
        return [self._row(r) for r in rows][::-1]

    def resolve_reference(
        self,
        ref: str,
        *,
        session_id: str | None = None,
        prefer_statuses: frozenset[str] | None = None,
    ) -> tuple[Task | None, list[Task]]:
        """Resolve a task reference (`"3"`, `"#3"`, `"active"`, `"previous"`, or title fragment).

        Returns `(resolved_task, candidates)`. When multiple tasks match equally,
        returns `(None, candidates)` so the caller asks for clarification instead
        of guessing.
        """
        raw = (ref or "").strip().lower().lstrip("#")
        pool = self.list(session_id=session_id)
        if not pool:
            return None, []
        if raw.isdigit():
            target_id = int(raw)
            exact = [t for t in pool if t.id == target_id]
            return (exact[0], exact) if exact else (None, [])
        if raw in ("", "active", "current", "this", "it"):
            if prefer_statuses:
                preferred = [t for t in pool if t.status in prefer_statuses]
                if len(preferred) == 1:
                    return preferred[0], preferred
                if len(preferred) > 1:
                    return None, preferred
            act = [t for t in pool if t.status == "active"]
            if len(act) == 1:
                return act[0], act
            live = [t for t in pool if t.status in ("active", "paused", "queued", "partial")]
            if len(live) == 1:
                return live[0], live
            if len(live) > 1:
                return None, live
            return pool[-1], [pool[-1]]
        if raw in ("previous", "last", "prev", "earlier"):
            if len(pool) == 1:
                return pool[0], pool
            non_active = [t for t in pool if t.status != "active"]
            if non_active:
                return non_active[-1], [non_active[-1]]
            return pool[-1], [pool[-1]]
        matches = [t for t in pool if raw in t.title.lower()]
        if len(matches) == 1:
            return matches[0], matches
        if len(matches) > 1:
            return None, matches
        return None, []

    def task_events(self, task_id: int, limit: int = 50) -> list[TaskEvent]:
        rows = self.db.execute(
            "SELECT id, task_id, session_id, kind, status, detail, created "
            "FROM task_events WHERE task_id=? ORDER BY id DESC LIMIT ?",
            (task_id, max(1, int(limit))),
        ).fetchall()
        return [TaskEvent(r[0], r[1], r[2], r[3], r[4], r[5], float(r[6])) for r in rows][::-1]

    def ensure_conversation(
        self, conversation_id: str, *, session_id: str = "", title: str = "", language: str = "en"
    ) -> ConversationRecord:
        now = time.time()
        safe_title = (
            "[redacted]"
            if (not self.persist_goals and self.on_disk)
            else _safe_text(title, limit=120, on_disk=self.on_disk)
        )
        sid = session_id or self.session
        with self.db:
            self.db.execute(
                "INSERT INTO conversations (id, session_id, title, language, transcript_storage_enabled, created, updated) "
                "VALUES (?,?,?,?,?,?,?) ON CONFLICT(id) DO NOTHING",
                (conversation_id, sid, safe_title, language, 1 if self.persist_transcripts else 0, now, now),
            )
            r = self.db.execute(
                "SELECT id, session_id, title, language, transcript_storage_enabled, created, updated "
                "FROM conversations WHERE id=?",
                (conversation_id,),
            ).fetchone()
        return ConversationRecord(r[0], r[1], r[2], r[3], bool(r[4]), float(r[5]), float(r[6]))

    def append_message(
        self,
        conversation_id: str,
        *,
        role: Literal["user", "assistant"],
        content: str,
        language: str = "en",
        route: str = "",
        task_id: int | None = None,
        message_id: str | None = None,
        session_id: str | None = None,
    ) -> ConversationMessage:
        if isinstance(content, (bytes, bytearray)):
            raise TypeError("raw audio bytes must never be persisted as conversation messages")
        now = time.time()
        mid = message_id or f"msg_{uuid.uuid4().hex[:12]}"
        stored = _safe_text(content, limit=4000, on_disk=self.on_disk) if self.persist_transcripts else ""
        self.ensure_conversation(
            conversation_id,
            session_id=self.session if session_id is None else session_id,
            language=language,
        )
        with self.db:
            self.db.execute(
                "INSERT INTO conversation_messages (id, conversation_id, task_id, role, content, language, route, created) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (mid, conversation_id, task_id, role, stored, language, route, now),
            )
            self.db.execute("UPDATE conversations SET updated=? WHERE id=?", (now, conversation_id))
            self.db.execute(
                "DELETE FROM conversation_messages WHERE id IN ("
                "SELECT id FROM conversation_messages WHERE conversation_id=? "
                "ORDER BY created DESC, rowid DESC LIMIT -1 OFFSET ?)",
                (conversation_id, self.max_messages_per_conversation),
            )
        return ConversationMessage(mid, conversation_id, task_id, role, stored, language, route, now)

    def messages(self, conversation_id: str, limit: int = 50) -> list[ConversationMessage]:
        rows = self.db.execute(
            "SELECT id, conversation_id, task_id, role, content, language, route, created "
            "FROM conversation_messages WHERE conversation_id=? ORDER BY created DESC, rowid DESC LIMIT ?",
            (conversation_id, max(1, int(limit))),
        ).fetchall()
        return [ConversationMessage(r[0], r[1], r[2], r[3], r[4], r[5], r[6], float(r[7])) for r in rows[::-1]]

    def save_session_summary(
        self,
        session_id: str,
        summary: str,
        *,
        conversation_id: str = "",
        language: str = "en",
    ) -> SessionSummary:
        now = time.time()
        safe_summary = (
            "[redacted session summary]"
            if (not self.persist_goals and self.on_disk)
            else _safe_text(summary, limit=4000, on_disk=self.on_disk)
        )
        with self.db:
            cur = self.db.execute(
                "INSERT INTO session_summaries (session_id, conversation_id, summary, language, created) "
                "VALUES (?,?,?,?,?)",
                (session_id, conversation_id, safe_summary, language, now),
            )
            sid = int(cur.lastrowid)
        return SessionSummary(sid, session_id, conversation_id, safe_summary, language, now)

    def session_summaries(self, *, session_id: str | None = None, limit: int = 10) -> list[SessionSummary]:
        if session_id is not None:
            rows = self.db.execute(
                "SELECT id, session_id, conversation_id, summary, language, created "
                "FROM session_summaries WHERE session_id=? ORDER BY id DESC LIMIT ?",
                (session_id, max(1, int(limit))),
            ).fetchall()
        else:
            rows = self.db.execute(
                "SELECT id, session_id, conversation_id, summary, language, created "
                "FROM session_summaries ORDER BY id DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        return [SessionSummary(r[0], r[1], r[2], r[3], r[4], float(r[5])) for r in rows]

    def latest_session_summary(
        self,
        *,
        conversation_id: str | None = None,
        session_id: str | None = None,
    ) -> SessionSummary | None:
        if conversation_id is not None:
            row = self.db.execute(
                "SELECT id, session_id, conversation_id, summary, language, created "
                "FROM session_summaries WHERE conversation_id=? ORDER BY id DESC LIMIT 1",
                (conversation_id,),
            ).fetchone()
        elif session_id is not None:
            row = self.db.execute(
                "SELECT id, session_id, conversation_id, summary, language, created "
                "FROM session_summaries WHERE session_id=? ORDER BY id DESC LIMIT 1",
                (session_id,),
            ).fetchone()
        else:
            return None
        if not row:
            return None
        return SessionSummary(row[0], row[1], row[2], row[3], row[4], float(row[5]))

    def latest_task_for_conversation(
        self,
        conversation_id: str,
        *,
        statuses: tuple[str, ...] = ("active", "paused", "partial", "queued"),
    ) -> Task | None:
        cid = str(conversation_id or "").strip()
        if not cid or not statuses:
            return None
        ph = ",".join("?" for _ in statuses)
        row = self.db.execute(
            f"{self._SELECT_TASK} WHERE conversation_id=? AND status IN ({ph}) "
            "ORDER BY updated DESC, id DESC LIMIT 1",
            (cid, *statuses),
        ).fetchone()
        return self._row(row) if row else None

    def conversation_exists(self, conversation_id: str) -> bool:
        cid = str(conversation_id or "").strip()
        if not cid:
            return False
        row = self.db.execute("SELECT 1 FROM conversations WHERE id=?", (cid,)).fetchone()
        return row is not None

    def conversation_owner(self, conversation_id: str) -> str | None:
        cid = str(conversation_id or "").strip()
        if not cid:
            return None
        row = self.db.execute("SELECT session_id FROM conversations WHERE id=?", (cid,)).fetchone()
        return str(row[0] or "") if row else None

    def resolve_or_create_conversation(
        self,
        *,
        requested_id: str | None = None,
        session_id: str = "",
        language: str = "en",
        ttl_s: float = DEFAULT_CONVERSATION_MEMORY_TTL_S,
        now: float | None = None,
    ) -> tuple[ConversationRecord, bool]:
        """Atomically resolve a stable local `conversation_id` and bind current owner session.

        Returns `(record, created)`. Never reuses an expired conversation.
        """
        ts = time.time() if now is None else _finite_number(now, field="now")
        eff_ttl = max(0.0, _finite_number(ttl_s, field="ttl_s"))
        cutoff = ts - eff_ttl
        req = None
        if requested_id is not None:
            req = str(requested_id).strip()
            if not _CONVERSATION_ID_RE.match(req):
                raise ValueError("invalid conversation_id")

        self.db.execute("BEGIN IMMEDIATE")
        try:
            row = None
            if req is not None:
                c_row = self.db.execute(
                    "SELECT id, session_id, title, language, transcript_storage_enabled, created, updated "
                    "FROM conversations WHERE id=?",
                    (req,),
                ).fetchone()
                if c_row is not None:
                    m_row = self.db.execute(
                        "SELECT expires_at FROM memory_state WHERE conversation_id=?",
                        (req,),
                    ).fetchone()
                    eligible = (
                        (m_row is not None and float(m_row[0] or 0.0) > ts)
                        or (m_row is None and float(c_row[6] or 0.0) > cutoff)
                    )
                    if eligible:
                        row = c_row
                    else:
                        # Explicit ID exists but expired: mint a fresh ID rather than reusing stale memory.
                        req = None
                else:
                    cid = req
                    self.db.execute(
                        "INSERT INTO conversations "
                        "(id, session_id, title, language, transcript_storage_enabled, created, updated) "
                        "VALUES (?,?,?,?,?,?,?)",
                        (cid, session_id, "", language, 1 if self.persist_transcripts else 0, ts, ts),
                    )
                    self.db.commit()
                    return (
                        ConversationRecord(cid, session_id, "", language, bool(self.persist_transcripts), ts, ts),
                        True,
                    )
            if row is None and req is None:
                row = self.db.execute(
                    "SELECT c.id, c.session_id, c.title, c.language, c.transcript_storage_enabled, c.created, c.updated "
                    "FROM conversations c "
                    "JOIN memory_state m ON m.conversation_id = c.id "
                    "WHERE m.expires_at > ? "
                    "ORDER BY m.updated DESC, c.updated DESC LIMIT 1",
                    (ts,),
                ).fetchone()
                if row is None:
                    row = self.db.execute(
                        "SELECT c.id, c.session_id, c.title, c.language, c.transcript_storage_enabled, "
                        "c.created, c.updated "
                        "FROM conversations c "
                        "LEFT JOIN memory_state m ON m.conversation_id = c.id "
                        "WHERE (m.conversation_id IS NULL AND c.updated > ?) "
                        "ORDER BY c.updated DESC LIMIT 1",
                        (cutoff,),
                    ).fetchone()
            if row is not None:
                cid = str(row[0])
                new_owner = session_id if session_id else str(row[1] or "")
                self.db.execute(
                    "UPDATE conversations SET session_id=?, updated=? WHERE id=?",
                    (new_owner, ts, cid),
                )
                self.db.commit()
                return (
                    ConversationRecord(cid, new_owner, row[2], row[3], bool(row[4]), float(row[5]), ts),
                    False,
                )
            cid = f"conv_{uuid.uuid4().hex}"
            self.db.execute(
                "INSERT INTO conversations "
                "(id, session_id, title, language, transcript_storage_enabled, created, updated) "
                "VALUES (?,?,?,?,?,?,?)",
                (cid, session_id, "", language, 1 if self.persist_transcripts else 0, ts, ts),
            )
            self.db.commit()
            return (
                ConversationRecord(cid, session_id, "", language, bool(self.persist_transcripts), ts, ts),
                True,
            )
        except Exception:
            self.db.rollback()
            raise

    def record_duration(self, phase: str, duration_s: float) -> None:
        if not phase or duration_s < 0:
            return
        clean = str(phase).strip().lower()[:64]
        with self.db:
            self.db.execute(
                "INSERT INTO operation_durations (phase, duration_s, created) VALUES (?,?,?)",
                (clean, round(float(duration_s), 3), time.time()),
            )
            self.db.execute(
                "DELETE FROM operation_durations WHERE id IN ("
                "SELECT id FROM operation_durations WHERE phase=? "
                "ORDER BY created DESC, id DESC LIMIT -1 OFFSET 100)",
                (clean,),
            )

    def phase_durations(self, phase: str, limit: int = 30) -> list[float]:
        clean = str(phase).strip().lower()[:64]
        rows = self.db.execute(
            "SELECT duration_s FROM operation_durations WHERE phase=? ORDER BY created DESC, id DESC LIMIT ?",
            (clean, max(1, int(limit))),
        ).fetchall()
        return [float(r[0]) for r in rows]

    def save_memory_state(
        self,
        conversation_id: str,
        state: dict[str, Any] | str,
        *,
        active_task_id: int | None = None,
        ttl_s: float = DEFAULT_CONVERSATION_MEMORY_TTL_S,
        session_id: str = "",
        language: str = "en",
        now: float | None = None,
    ) -> dict[str, Any]:
        cid = str(conversation_id or "").strip()
        if not cid:
            raise ValueError("conversation_id cannot be empty")
        eff_ttl = _finite_number(ttl_s, field="ttl_s")
        if eff_ttl <= 0:
            raise ValueError("ttl_s must be positive")
        ts = time.time() if now is None else _finite_number(now, field="now")
        clean_state, state_json = _validate_memory_state(state, on_disk=self.on_disk, now=ts)
        expires_at = ts + eff_ttl
        self.ensure_conversation(cid, session_id=session_id, language=language)
        with self.db:
            self.db.execute(
                "INSERT INTO memory_state (conversation_id, schema_version, state_json, active_task_id, updated, expires_at) "
                "VALUES (?,?,?,?,?,?) "
                "ON CONFLICT(conversation_id) DO UPDATE SET "
                "schema_version=excluded.schema_version, state_json=excluded.state_json, "
                "active_task_id=excluded.active_task_id, updated=excluded.updated, expires_at=excluded.expires_at",
                (cid, MEMORY_RECORD_SCHEMA_VERSION, state_json, active_task_id, ts, expires_at),
            )
            self.db.execute("UPDATE conversations SET updated=? WHERE id=?", (ts, cid))
        return {
            "conversation_id": cid,
            "schema_version": MEMORY_RECORD_SCHEMA_VERSION,
            "state": clean_state,
            "active_task_id": active_task_id,
            "updated": ts,
            "expires_at": expires_at,
            "prompt_context": format_memory_context(clean_state),
        }

    def load_memory_state(
        self,
        conversation_id: str,
        *,
        now: float | None = None,
        include_expired: bool = False,
    ) -> dict[str, Any] | None:
        cid = str(conversation_id or "").strip()
        if not cid:
            return None
        row = self.db.execute(
            "SELECT conversation_id, schema_version, state_json, active_task_id, updated, expires_at "
            "FROM memory_state WHERE conversation_id=?",
            (cid,),
        ).fetchone()
        if not row:
            return None
        schema_ver = int(row[1] or 0)
        expires_at = float(row[5] or 0.0)
        ts = time.time() if now is None else float(now)
        if schema_ver != MEMORY_RECORD_SCHEMA_VERSION:
            return None
        if not include_expired and expires_at <= ts:
            return None
        raw_json = row[2]
        if not isinstance(raw_json, str) or len(raw_json.encode("utf-8")) > MAX_MEMORY_RECORD_BYTES:
            return None
        try:
            clean_state, _ = _validate_memory_state(raw_json, on_disk=self.on_disk, now=float(row[4] or ts))
        except (ValueError, TypeError):
            return None
        return {
            "conversation_id": str(row[0]),
            "schema_version": schema_ver,
            "state": clean_state,
            "active_task_id": row[3],
            "updated": float(row[4] or 0.0),
            "expires_at": expires_at,
            "prompt_context": format_memory_context(clean_state),
        }

    def save_task_checkpoint(
        self,
        task_id: int,
        checkpoint: dict[str, Any] | str,
        *,
        conversation_id: str | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        exists = self.db.execute("SELECT 1 FROM tasks WHERE id=?", (int(task_id),)).fetchone()
        if not exists:
            raise ValueError(f"unknown task_id: {task_id}")
        ts = time.time() if now is None else _finite_number(now, field="now")
        clean_ckpt, ckpt_json = _validate_task_checkpoint(checkpoint, on_disk=self.on_disk, now=ts)
        with self.db:
            if conversation_id is not None:
                self.db.execute(
                    "UPDATE tasks SET checkpoint_json=?, conversation_id=?, updated=? WHERE id=?",
                    (ckpt_json, str(conversation_id).strip(), ts, int(task_id)),
                )
            else:
                self.db.execute(
                    "UPDATE tasks SET checkpoint_json=?, updated=? WHERE id=?",
                    (ckpt_json, ts, int(task_id)),
                )
        return clean_ckpt

    def load_task_checkpoint(self, task_id: int) -> dict[str, Any] | None:
        row = self.db.execute("SELECT checkpoint_json, updated FROM tasks WHERE id=?", (int(task_id),)).fetchone()
        if not row or not isinstance(row[0], str):
            return None
        raw_json = row[0].strip()
        if not raw_json or raw_json == "{}" or len(raw_json.encode("utf-8")) > MAX_MEMORY_RECORD_BYTES:
            return None
        try:
            clean_ckpt, _ = _validate_task_checkpoint(raw_json, on_disk=self.on_disk, now=float(row[1] or time.time()))
        except (ValueError, TypeError):
            return None
        return clean_ckpt

    def latest_active_conversation(
        self,
        *,
        ttl_s: float = DEFAULT_CONVERSATION_MEMORY_TTL_S,
        now: float | None = None,
    ) -> ConversationRecord | None:
        ts = time.time() if now is None else float(now)
        cutoff = ts - max(0.0, float(ttl_s))
        row = self.db.execute(
            "SELECT c.id, c.session_id, c.title, c.language, c.transcript_storage_enabled, c.created, c.updated "
            "FROM conversations c "
            "JOIN memory_state m ON m.conversation_id = c.id "
            "WHERE m.expires_at > ? "
            "ORDER BY m.updated DESC, c.updated DESC LIMIT 1",
            (ts,),
        ).fetchone()
        if row is None:
            row = self.db.execute(
                "SELECT c.id, c.session_id, c.title, c.language, c.transcript_storage_enabled, c.created, c.updated "
                "FROM conversations c "
                "LEFT JOIN memory_state m ON m.conversation_id = c.id "
                "WHERE (m.conversation_id IS NULL AND c.updated > ?) "
                "ORDER BY c.updated DESC LIMIT 1",
                (cutoff,),
            ).fetchone()
        if row is None:
            return None
        return ConversationRecord(row[0], row[1], row[2], row[3], bool(row[4]), float(row[5]), float(row[6]))

    def delete_task(self, task_id: int) -> bool:
        tid = int(task_id)
        with self.db:
            note_ids = [
                int(r[0]) for r in self.db.execute("SELECT id FROM notes WHERE task_id=?", (tid,)).fetchall()
            ]
            self.db.execute("DELETE FROM notes WHERE task_id=?", (tid,))
            self.db.execute("DELETE FROM history WHERE task_id=?", (tid,))
            self.db.execute("DELETE FROM task_events WHERE task_id=?", (tid,))
            self.db.execute("UPDATE memory_state SET active_task_id=NULL WHERE active_task_id=?", (tid,))
            cur = self.db.execute("DELETE FROM tasks WHERE id=?", (tid,))
        for nid in note_ids:
            self._raw_notes.pop(nid, None)
        self._raw_titles.pop(tid, None)
        return cur.rowcount > 0

    def memory_status(self, *, now: float | None = None) -> dict[str, int]:
        """Metadata-only memory counts (never returns raw contents or transcripts)."""
        ts = time.time() if now is None else float(now)
        return {
            "conversation_count": int(self.db.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]),
            "memory_record_count": int(self.db.execute("SELECT COUNT(*) FROM memory_state").fetchone()[0]),
            "checkpoint_count": int(
                self.db.execute(
                    "SELECT COUNT(*) FROM tasks "
                    "WHERE checkpoint_json IS NOT NULL AND checkpoint_json != '' AND checkpoint_json != '{}'"
                ).fetchone()[0]
            ),
            "active_or_partial_task_count": int(
                self.db.execute(
                    "SELECT COUNT(*) FROM tasks WHERE status IN ('active','paused','partial','queued')"
                ).fetchone()[0]
            ),
            "expired_record_count": int(
                self.db.execute("SELECT COUNT(*) FROM memory_state WHERE expires_at <= ?", (ts,)).fetchone()[0]
            ),
        }

    def prune_expired(
        self,
        *,
        conversation_ttl_s: float = DEFAULT_CONVERSATION_MEMORY_TTL_S,
        task_ttl_s: float = DEFAULT_TASK_RETENTION_TTL_S,
        now: float | None = None,
    ) -> dict[str, int]:
        ts = time.time() if now is None else _finite_number(now, field="now")
        conv_cutoff = ts - max(0.0, _finite_number(conversation_ttl_s, field="conversation_ttl_s"))
        task_cutoff = ts - max(0.0, _finite_number(task_ttl_s, field="task_ttl_s"))
        with self.db:
            cur_mem = self.db.execute("DELETE FROM memory_state WHERE expires_at <= ?", (ts,))
            cur_sum = self.db.execute("DELETE FROM session_summaries WHERE created <= ?", (conv_cutoff,))
            # Prune ONLY old terminal tasks; active/queued/paused/partial tasks are never dropped on expiry.
            stale_task_ids = [
                int(r[0])
                for r in self.db.execute(
                    "SELECT id FROM tasks WHERE status IN ('done','failed','cancelled') AND updated <= ?",
                    (task_cutoff,),
                ).fetchall()
            ]
            stale_note_ids: list[int] = []
            if stale_task_ids:
                ph = ",".join("?" for _ in stale_task_ids)
                stale_note_ids = [
                    int(r[0])
                    for r in self.db.execute(
                        f"SELECT id FROM notes WHERE task_id IN ({ph})", stale_task_ids
                    ).fetchall()
                ]
                self.db.execute(f"DELETE FROM notes WHERE task_id IN ({ph})", stale_task_ids)
                self.db.execute(f"DELETE FROM history WHERE task_id IN ({ph})", stale_task_ids)
                self.db.execute(f"DELETE FROM task_events WHERE task_id IN ({ph})", stale_task_ids)
                self.db.execute(
                    f"UPDATE memory_state SET active_task_id=NULL WHERE active_task_id IN ({ph})", stale_task_ids
                )
                self.db.execute(f"DELETE FROM tasks WHERE id IN ({ph})", stale_task_ids)
            cur_dur = self.db.execute("DELETE FROM operation_durations WHERE created <= ?", (task_cutoff,))
        for nid in stale_note_ids:
            self._raw_notes.pop(nid, None)
        for tid in stale_task_ids:
            self._raw_titles.pop(tid, None)
        return {
            "memory_state": int(cur_mem.rowcount or 0),
            "session_summaries": int(cur_sum.rowcount or 0),
            "tasks": len(stale_task_ids),
            "operation_durations": int(cur_dur.rowcount or 0),
        }

    def delete_conversation(self, conversation_id: str) -> bool:
        cid = str(conversation_id or "").strip()
        if not cid:
            return False
        with self.db:
            self.db.execute("DELETE FROM memory_state WHERE conversation_id=?", (cid,))
            self.db.execute("DELETE FROM session_summaries WHERE conversation_id=?", (cid,))
            self.db.execute("DELETE FROM conversation_messages WHERE conversation_id=?", (cid,))
            # Detach tasks rather than deleting active/shared tasks owned by a session.
            self.db.execute("UPDATE tasks SET conversation_id='' WHERE conversation_id=?", (cid,))
            cur = self.db.execute("DELETE FROM conversations WHERE id=?", (cid,))
        return cur.rowcount > 0

    def delete_session(self, session_id: str) -> int:
        with self.db:
            task_ids = [
                int(r[0])
                for r in self.db.execute("SELECT id FROM tasks WHERE session_id=?", (session_id,)).fetchall()
            ]
            conv_ids = [
                str(r[0])
                for r in self.db.execute("SELECT id FROM conversations WHERE session_id=?", (session_id,)).fetchall()
            ]
            note_ids: list[int] = []
            if task_ids:
                ph = ",".join("?" for _ in task_ids)
                note_ids = [
                    int(r[0])
                    for r in self.db.execute(f"SELECT id FROM notes WHERE task_id IN ({ph})", task_ids).fetchall()
                ]
                self.db.execute(
                    f"UPDATE memory_state SET active_task_id=NULL WHERE active_task_id IN ({ph})", task_ids
                )
                self.db.execute(f"DELETE FROM notes WHERE task_id IN ({ph})", task_ids)
                self.db.execute(
                    f"DELETE FROM history WHERE session=? OR task_id IN ({ph})",
                    [session_id, *task_ids],
                )
                self.db.execute(
                    f"DELETE FROM task_events WHERE session_id=? OR task_id IN ({ph})",
                    [session_id, *task_ids],
                )
            else:
                self.db.execute("DELETE FROM history WHERE session=?", (session_id,))
                self.db.execute("DELETE FROM task_events WHERE session_id=?", (session_id,))
            if conv_ids:
                cph = ",".join("?" for _ in conv_ids)
                self.db.execute(f"DELETE FROM memory_state WHERE conversation_id IN ({cph})", conv_ids)
                self.db.execute(f"DELETE FROM session_summaries WHERE conversation_id IN ({cph})", conv_ids)
                self.db.execute(f"DELETE FROM conversation_messages WHERE conversation_id IN ({cph})", conv_ids)
            cur = self.db.execute("DELETE FROM conversations WHERE session_id=?", (session_id,))
            # Delete summaries tied directly to this session only when not belonging to a reattached conversation.
            self.db.execute(
                "DELETE FROM session_summaries WHERE session_id=? AND conversation_id=''",
                (session_id,),
            )
            self.db.execute("DELETE FROM tasks WHERE session_id=?", (session_id,))
        for nid in note_ids:
            self._raw_notes.pop(nid, None)
        for tid in task_ids:
            self._raw_titles.pop(tid, None)
        return int(cur.rowcount or 0)

    def clear_all_history(self) -> int:
        with self.db:
            self.db.execute("DELETE FROM memory_state")
            cur = self.db.execute("DELETE FROM tasks")
            self.db.execute("DELETE FROM notes")
            self.db.execute("DELETE FROM history")
            self.db.execute("DELETE FROM conversation_messages")
            self.db.execute("DELETE FROM conversations")
            self.db.execute("DELETE FROM task_events")
            self.db.execute("DELETE FROM session_summaries")
            self.db.execute("DELETE FROM operation_durations")
        self._raw_notes.clear()
        self._raw_titles.clear()
        return int(cur.rowcount or 0)

    def note_targets_since(self, note_id: int) -> list[tuple[int, int | None]]:
        return self.db.execute("SELECT id, task_id FROM notes WHERE id > ? ORDER BY id", (note_id,)).fetchall()

    def note(self, text: str, task_id: int | None = None) -> None:
        if task_id is None:
            a = self.active()
            task_id = a.id if a else None
        self.note_for(task_id, text)

    def note_for(self, task_id: int | None, text: str) -> None:
        stored = scrub_typed(text) if self.on_disk else text
        cur = self.db.execute(
            "INSERT INTO notes (task_id, text, created) VALUES (?,?,?)", (task_id, stored, time.time())
        )
        if stored != text:
            self._raw_notes[cur.lastrowid] = text
        self.db.commit()

    def notes(self, task_id: int | None = None, limit: int = 10) -> list[str]:
        if task_id is None:
            rows = self.db.execute("SELECT id, text FROM notes ORDER BY id DESC LIMIT ?", (limit,))
        else:
            rows = self.db.execute(
                "SELECT id, text FROM notes WHERE task_id=? ORDER BY id DESC LIMIT ?", (task_id, limit)
            )
        return [self._raw_notes.get(r[0], r[1]) for r in rows][::-1]

    def log(self, kind: str, text: str, task_id: int | None = None) -> None:
        safe = _safe_text(text, limit=2000, on_disk=self.on_disk) if self.on_disk else text
        self.db.execute(
            "INSERT INTO history (task_id, session, kind, text, created) VALUES (?,?,?,?,?)",
            (task_id, self.session, kind, safe, time.time()),
        )
        self.db.commit()

    def summary(self) -> str:
        rows = self.db.execute(
            "SELECT id, title, status FROM tasks WHERE status NOT IN ('done','cancelled','failed') ORDER BY id"
        )
        return "\n".join(f"#{task_id} [{status}] {title}" for task_id, title, status in rows) or "none"
