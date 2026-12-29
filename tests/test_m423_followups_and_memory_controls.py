"""Offline M4.2.3 tests for deterministic multilingual follow-ups and confirmed memory controls.

Covers all 28 required scenarios using temporary SQLite databases (`tmp_path`) and mocked
browser runners only. Never touches `~/.freefall/tasks.sqlite`, APIs, mic, or live apps.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import brain_host
import pytest

from freefall.automation.tools import AppIdentity, MockAppBackend, MockWindowAXBackend, WindowInfo
from freefall.automation.voice_map import (
    parse_followup_intent,
    parse_youtube_search_request,
    resolve_followup_intent,
)
from freefall.config import Config, load_drop_config
from freefall.elements import parse_table
from freefall.server import Hub
from freefall.server.session import Session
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
            "browser_runner_enabled": True,
            **overrides,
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


def _push(sess: Session, payload: dict[str, Any]) -> None:
    seq = int(payload["frame_seq"])
    sess.ring.push(Frame(b"jpeg", 1200, 796, 1.0 + seq * 0.01, seq=seq, meta={"display": 1}), seq=seq)
    sess.elements.put(parse_table(payload))


async def _make_session(
    tmp_path: Path,
    store: TaskStore,
    *,
    preferred_reply_language: str = "en",
    create_data: dict[str, Any] | None = None,
    with_browser: bool = True,
) -> tuple[Session, _MockWS, dict[str, Any]]:
    ws = _MockWS()
    cfg = _cfg(tmp_path, preferred_reply_language=preferred_reply_language)
    s = Session(cfg, ws=ws, task_store=store)
    s.owner = False
    s.confirmations = True
    payload = {"modes": ["dry-run", "background"], "mode": "background", "capture": "app", "target_app": "Brave Browser"}
    if create_data:
        payload.update(create_data)
    await s.create(payload)
    state: dict[str, Any] = {"seq": 1, "browser_calls": [], "lines": [], "scopes": []}
    if with_browser:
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
            _push(s, _page_table(f"t{state['seq']}", state["seq"], url=nav_url, query=q_vals[0], with_results=True))
            return {"ok": True, "at": 1.2, "observed": {"open": "url"}}

        s.request = _on_req  # type: ignore[method-assign]
        _push(s, _page_table("t1", 1, url="https://www.youtube.com/"))
    return s, ws, state


# ---------------------------------------------------------------------------
# 1-15. Multilingual follow-up parsing & deterministic resolution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("utterance", "expected_kind"),
    [
        # English corpus
        ("continue", "continue"),
        ("continue my previous task", "continue"),
        ("open it", "open_previous"),
        ("another", "another"),
        ("search again", "search_again"),
        # Telugu corpus
        ("కొనసాగించు", "continue"),
        ("మళ్లీ వెతుకు", "search_again"),
        ("దాన్ని తెరువు", "open_previous"),
        ("ఇంకొకటి చూపించు", "another"),
        # Tenglish corpus
        ("malli search cheyyi", "search_again"),
        ("daanni open chey", "open_previous"),
        ("inko video chupinchu", "another"),
        ("continue cheyyi", "continue"),
        # Voice deletion request must always refuse and require confirmation
        ("clear all memory", "memory_delete_request"),
        ("మెమరీ క్లియర్ చేయి", "memory_delete_request"),
    ],
)
def test_multilingual_followup_corpus_parses_deterministically(utterance: str, expected_kind: str) -> None:
    parsed = parse_followup_intent(utterance)
    assert parsed is not None, utterance
    assert parsed.kind == expected_kind, (utterance, parsed)


@pytest.mark.parametrize(
    "utterance",
    [
        "How do I continue a task?",
        "What is quantum computing?",
        "Why should I search again?",
        "Search YouTube for Python tutorials",
        "YouTube lo Rust tutorials search cheyyi",
        "Open Notes privately",
    ],
)
def test_questions_and_concrete_topics_never_become_followups(utterance: str) -> None:
    assert parse_followup_intent(utterance) is None


def test_concrete_youtube_topic_still_preserved() -> None:
    parsed = parse_youtube_search_request("Search YouTube for Python async tutorials")
    assert parsed is not None and parsed.status == "search" and parsed.query == "Python async tutorials"


def test_continue_active_partial_and_without_memory(tmp_path: Path) -> None:
    store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)

    async def _run() -> None:
        s, _ws, state = await _make_session(tmp_path, store, preferred_reply_language="en")

        # Without memory / active task -> asks clarification
        out_none = await s.handle_turn("continue")
        assert out_none["task"] is None
        assert "no active or paused task" in out_none["reply"].lower()
        assert state["browser_calls"] == []

        # With active task -> honest state report, no replay
        t = store.add("Organize downloads", activate=True, session_id=s.id, conversation_id=s.conversation_id)
        s._save_task_ckpt(
            t.id,
            {
                "objective": "Organize downloads",
                "current_stage": "scanning",
                "completed_actions": [{"action": "list_files", "verified": True, "evidence": "dir_scan"}],
                "pending_actions": [{"action": "move_files", "mutating": True, "requires_verification": True}],
                "next_safe_step": "verify_target_folder",
            },
        )
        out_act = await s.handle_turn("continue my previous task")
        assert f"#{t.id}" in out_act["reply"]
        assert "active" in out_act["reply"].lower()
        assert "verify_target_folder" in out_act["reply"]
        assert state["browser_calls"] == []

        # With partial task -> explicitly refuses automatic replay
        store.mark_partial(t.id, "interrupted")
        out_part = await s.handle_turn("కొనసాగించు")
        assert "partial" in out_part["reply"].lower()
        assert "not replay" in out_part["reply"].lower()
        assert state["browser_calls"] == []
        await s.close()

    asyncio.run(_run())
    store.close()


def test_open_search_again_and_another_use_taskscope_wiregate_and_handle_missing_or_expired(
    tmp_path: Path,
) -> None:
    store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)

    async def _run() -> None:
        s, _ws, state = await _make_session(tmp_path, store, preferred_reply_language="en")

        # Missing verified memory -> clarify instead of guessing
        assert "no previous" in (await s.handle_turn("search again"))["reply"].lower() or "verified" in (
            await s.handle_turn("search again")
        )["reply"].lower()
        assert "verified previous target" in (await s.handle_turn("open it"))["reply"].lower() or "don't have" in (
            await s.handle_turn("open it")
        )["reply"].lower()
        assert "new topic" in (await s.handle_turn("another"))["reply"].lower()
        assert state["browser_calls"] == []

        # Seed verified YouTube search result
        s._record_structured_fact(
            active_language="en",
            intent="youtube_search",
            topic="Python tutorials",
            entities=["YouTube", _BRAVE],
            last_verified_result={
                "kind": "youtube_results",
                "target_app": _BRAVE,
                "site": "www.youtube.com",
                "query": "Python tutorials",
                "element_count": 6,
                "ok": True,
                "verified": True,
                "ts": time.time(),
            },
        )

        # search again executes ONCE via TaskScope + WireGate pipeline
        out_again = await s.handle_turn("malli search cheyyi")
        assert out_again["browser_search"]["ok"] is True
        assert len(state["browser_calls"]) == 1
        assert state["browser_calls"][0]["query"] == "Python tutorials"
        assert state["scopes"] == [True]  # TaskScope active during WireGate/browser_search!

        # open it reopens verified target via same safe pipeline
        out_open = await s.handle_turn("open it")
        assert out_open["browser_search"]["ok"] is True
        assert len(state["browser_calls"]) == 2

        # another with verified context asks whether user wants a new topic or another result (never invents)
        out_another = await s.handle_turn("inko video chupinchu")
        assert "Python tutorials" in out_another["reply"]
        assert len(state["browser_calls"]) == 2

        # Ambiguous non-youtube target clarifies safely
        fu_open = parse_followup_intent("open it")
        assert fu_open is not None
        amb = resolve_followup_intent(
            fu_open,
            reply_lang="en",
            memory_state={"last_verified_result": {"kind": "unknown_widget", "ok": True, "verified": True}},
        )
        assert amb.status == "clarify"

        # Expired memory clarifies cleanly without executing
        exp = resolve_followup_intent(fu_open, reply_lang="en", memory_state={}, memory_expired=True)
        assert exp.status == "clarify" and exp.reason == "expired_memory"

        await s.close()

    asyncio.run(_run())
    store.close()


def test_missing_provider_behavior_remains_friendly(tmp_path: Path) -> None:
    store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)

    async def _run() -> None:
        s, _ws, _state = await _make_session(tmp_path, store, preferred_reply_language="en", with_browser=False)
        out = await s.handle_turn("What is quantum computing?")
        assert out["task"] is None
        assert "reasoning provider" in out["reply"].lower()
        assert "MissingKey" not in out["reply"]
        assert "That did not work" not in out["reply"]
        await s.close()

    asyncio.run(_run())
    store.close()


# ---------------------------------------------------------------------------
# 17-28. Memory controls, confirmations, stale close, concurrency, privacy
# ---------------------------------------------------------------------------


def test_memory_controls_confirmation_expiry_reuse_isolation_and_stale_close(tmp_path: Path) -> None:
    store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)

    async def _run() -> None:
        s_a, _ws_a, _ = await _make_session(
            tmp_path, store, create_data={"conversation_id": "conv_a"}, with_browser=False
        )
        s_b, _ws_b, _ = await _make_session(
            tmp_path, store, create_data={"conversation_id": "conv_b"}, with_browser=False
        )
        s_a._record_structured_fact(topic="Topic A")
        s_b._record_structured_fact(topic="Topic B")

        # Status returns metadata counts ONLY (no raw memory contents).
        st = await s_a.call("memory_status")
        assert st["conversation_count"] == 2
        assert st["memory_record_count"] == 2
        assert "Topic A" not in repr(st) and "Topic B" not in repr(st)

        # Voice-only deletion phrase NEVER executes immediately.
        out_voice = await s_a.handle_turn("clear all memory")
        assert "explicit confirmation" in out_voice["reply"].lower()
        assert store.conversation_exists("conv_a") and store.conversation_exists("conv_b")

        # Clear-all without token fails.
        no_tok = await s_a.call("memory_clear_all")
        assert no_tok["ok"] is False and no_tok["error_code"] == "confirmation_required"

        # Preview for conv_a returns single-use scoped token; cannot expand to clear_all or conv_b.
        prev_a = await s_a.call("memory_delete_preview", scope="conversation", conversation_id="conv_a")
        assert prev_a["ok"] is True
        tok_a = prev_a["confirm_token"]
        mismatch = await s_a.call("memory_clear_all", confirm_token=tok_a)
        assert mismatch["ok"] is False and mismatch["error_code"] == "confirmation_scope_mismatch"

        # Reused token fails.
        reused = await s_a.call("memory_delete_conversation", conversation_id="conv_a", confirm_token=tok_a)
        assert reused["ok"] is False and reused["error_code"] == "invalid_or_reused_confirmation"

        # Expired confirmation token fails.
        prev_exp = await s_a.call("memory_delete_preview", scope="conversation", conversation_id="conv_a", ttl_s=1.0)
        tok_exp = prev_exp["confirm_token"]
        s_a._pending_memory_deletes[tok_exp]["expires_at"] = s_a.clock.now() - 1.0
        exp_res = await s_a.call("memory_delete_conversation", conversation_id="conv_a", confirm_token=tok_exp)
        assert exp_res["ok"] is False and exp_res["error_code"] == "confirmation_expired"

        # Valid single-conversation delete removes ONLY conv_a, clears caches, and stale close cannot recreate it.
        prev_ok = await s_a.call("memory_delete_preview", scope="conversation", conversation_id="conv_a")
        del_res = await s_a.call(
            "memory_delete_conversation", conversation_id="conv_a", confirm_token=prev_ok["confirm_token"]
        )
        assert del_res["ok"] is True
        assert s_a._memory_state == {}
        assert s_a._pending_clarification is None
        assert store.conversation_exists("conv_a") is False
        assert store.conversation_exists("conv_b") is True
        await s_a.close()
        assert store.conversation_exists("conv_a") is False  # stale close did NOT recreate conv_a!

        # Valid clear-all clears remaining history/memory and preserves Swift MemoryStore preference text note.
        prev_all = await s_b.call("memory_delete_preview", scope="clear_all")
        assert prev_all["preview"]["explicit_long_term_preferences_preserved"] == 1
        clr_res = await s_b.call("memory_clear_all", confirm_token=prev_all["confirm_token"])
        assert clr_res["ok"] is True
        assert store.db.execute("SELECT COUNT(*) FROM memory_state").fetchone()[0] == 0
        assert store.db.execute("SELECT COUNT(*) FROM conversations").fetchone()[0] == 0
        await s_b.close()

    asyncio.run(_run())
    store.close()


def test_concurrent_session_writes_isolated_and_zero_tokens_transcripts_or_audio_persisted(tmp_path: Path) -> None:
    db_path = tmp_path / "conc.sqlite"
    cfg = _cfg(tmp_path)

    async def _run() -> None:
        hub = Hub(cfg, task_db_path=db_path)
        assert hub.task_store is not None
        s1, _, _ = await _make_session(tmp_path, hub.task_store, create_data={"conversation_id": "conv_1"}, with_browser=False)
        s2, _, _ = await _make_session(tmp_path, hub.task_store, create_data={"conversation_id": "conv_2"}, with_browser=False)
        s1._record_structured_fact(topic="Concurrent 1")
        s2._record_structured_fact(topic="Concurrent 2")
        prev = await s1.call("memory_delete_preview", scope="clear_all")
        tok = prev["confirm_token"]
        await s1.handle_turn("RAW_SPOKEN_SENSITIVE_TEXT")
        await s1.close()
        await s2.close()

        # Scan entire DB: no confirm_token, no approval, no raw transcript, no binary audio.
        for (tbl,) in hub.task_store.db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
            cols = [r[1] for r in hub.task_store.db.execute(f"PRAGMA table_info({tbl})").fetchall()]
            for row in hub.task_store.db.execute(f"SELECT * FROM {tbl}").fetchall():
                for col, val in zip(cols, row, strict=False):
                    assert not isinstance(val, (bytes, bytearray)), (tbl, col)
                    if isinstance(val, str):
                        assert tok not in val, (tbl, col)
                        assert "RAW_SPOKEN_SENSITIVE_TEXT" not in val, (tbl, col)
        assert hub.task_store.load_memory_state("conv_1")["state"]["topic"] == "Concurrent 1"  # type: ignore[index]
        assert hub.task_store.load_memory_state("conv_2")["state"]["topic"] == "Concurrent 2"  # type: ignore[index]
        assert (
            hub.task_store.db.execute("SELECT COUNT(*) FROM conversation_messages WHERE length(content) > 0").fetchone()[0]
            == 0
        )
        hub.close()

    asyncio.run(_run())
