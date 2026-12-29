"""Offline M4.3.1 tests for context-aware site-less new-topic search.

Uses isolated temporary SQLite databases (`tmp_path`) and mocked browser runners only.
Never touches `~/.freefall/tasks.sqlite`, external APIs, microphone, or live apps.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import brain_host
import pytest

from freefall.automation.tools import AppIdentity, MockAppBackend, MockWindowAXBackend, WindowInfo
from freefall.automation.voice_map import (
    FollowUpIntent,
    parse_followup_intent,
    parse_youtube_search_request,
    resolve_followup_intent,
)
from freefall.config import Config, load_drop_config
from freefall.elements import parse_table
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
            "preferred_reply_language": "en",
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


def _valid_lvr(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "kind": "youtube_results",
        "target_app": _BRAVE,
        "site": "www.youtube.com",
        "query": "Python tutorials",
        "element_count": 12,
        "ok": True,
        "verified": True,
        "ts": time.time(),
    }
    base.update(overrides)
    return base


async def _make_session(
    tmp_path: Path,
    store: TaskStore,
    *,
    preferred_reply_language: str = "en",
) -> tuple[Session, _MockWS, dict[str, Any]]:
    ws = _MockWS()
    cfg = _cfg(tmp_path, preferred_reply_language=preferred_reply_language)
    s = Session(cfg, ws=ws, task_store=store)
    s.owner = False
    s.confirmations = True
    await s.create(
        {
            "modes": ["dry-run", "background"],
            "mode": "background",
            "capture": "app",
            "target_app": "Brave Browser",
        }
    )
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
    state: dict[str, Any] = {"seq": 1, "browser_calls": [], "lines": [], "scopes": [], "wire_tables": []}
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
        tbl = _page_table(f"t{state['seq']}", state["seq"], url=nav_url, query=q_vals[0], with_results=True)
        state["wire_tables"].append(tbl["table"])
        _push(s, tbl)
        return {"ok": True, "at": 1.2, "observed": {"open": "url"}}

    s.request = _on_req  # type: ignore[method-assign]
    _push(s, _page_table("t1", 1, url="https://www.youtube.com/"))
    return s, ws, state


# ---------------------------------------------------------------------------
# A. New-topic parsing (EN / TE / Tenglish) vs search_again
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("utterance", "expected_query"),
    [
        ("Search for AI automation tutorials", "AI automation tutorials"),
        ("Now search for AI automation tutorials", "AI automation tutorials"),
        ("Now search for AI automation tutorials.", "AI automation tutorials"),
        ("Find Python tutorials", "Python tutorials"),
        ("Look up Rust programming tutorials.", "Rust programming tutorials"),
        ("Search for machine learning courses.", "machine learning courses"),
        ("Search for AI automation tutorials please.", "AI automation tutorials"),
        ("Python tutorials search chey", "Python tutorials"),
        ("AI automation gurinchi search cheyyi", "AI automation"),
        ("AI automation tutorials కోసం వెతుకు", "AI automation tutorials"),
        ("AI automation tutorials కోసం వెతుకు please", "AI automation tutorials"),
        ("ఇప్పుడు Python tutorials వెతుకు", "Python tutorials"),
    ],
)
def test_a_new_topic_parsing_preserves_new_query(utterance: str, expected_query: str) -> None:
    parsed = parse_followup_intent(utterance)
    assert parsed is not None, utterance
    assert parsed.kind == "search_new_topic", (utterance, parsed)
    assert parsed.query == expected_query, (utterance, parsed)


@pytest.mark.parametrize("utterance", ["Search again", "search again.", "malli search cheyyi", "మళ్లీ వెతుకు"])
def test_a_search_again_never_converts_to_new_topic(utterance: str) -> None:
    parsed = parse_followup_intent(utterance)
    assert parsed is not None, utterance
    assert parsed.kind == "search_again", (utterance, parsed)
    assert parsed.query == ""


@pytest.mark.parametrize("utterance", ["Search for something", "Find a video", "Search for any video", "Search for same"])
def test_a_vague_siteless_queries_are_rejected(utterance: str) -> None:
    assert parse_followup_intent(utterance) is None


# ---------------------------------------------------------------------------
# B. Explicit destination precedence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "utterance",
    [
        "Search YouTube for Python tutorials",
        "Search for Python tutorials on YouTube",
        "YouTube lo Python tutorials search cheyyi",
    ],
)
def test_b_explicit_youtube_bypasses_followup_parser(utterance: str) -> None:
    assert parse_followup_intent(utterance) is None
    yt = parse_youtube_search_request(utterance)
    assert yt is not None and yt.status == "search" and yt.query == "Python tutorials"


@pytest.mark.parametrize(
    "utterance",
    [
        "Search GitHub for FastAPI",
        "Search on ExampleSite for Python",
        "Find FastAPI on reddit.com",
        "Search for FastAPI on Notion",
        "Find Python docs on https://docs.python.org",
        "Search docs.python.org for asyncio",
        "Find Python on en.wikipedia.org",
        "Find AI tutorials on Google",
        "గూగుల్ లో Python వెతుకు",
    ],
)
def test_b_explicit_non_youtube_or_unsupported_site_never_reuses_youtube(utterance: str) -> None:
    assert parse_followup_intent(utterance) is None


def test_b_session_explicit_destination_precedence_and_siteless_reuse(tmp_path: Path) -> None:
    store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)

    async def _run() -> None:
        s, _ws, state = await _make_session(tmp_path, store)
        s._record_structured_fact(
            active_language="en",
            intent="youtube_search",
            topic="Old topic",
            entities=["YouTube", _BRAVE],
            last_verified_result=_valid_lvr(query="Old topic"),
        )

        # Explicit YouTube overrides remembered query.
        out_yt = await s.handle_turn("Search YouTube for Python tutorials")
        assert out_yt["browser_search"]["ok"] is True
        assert state["browser_calls"][-1]["query"] == "Python tutorials"

        # Explicit GitHub and unsupported site must never silently dispatch YouTube.
        before = len(state["browser_calls"])
        await s.handle_turn("Search GitHub for FastAPI")
        await s.handle_turn("Search on ExampleSite for Python")
        await s.handle_turn("Find FastAPI on reddit.com")
        assert len(state["browser_calls"]) == before

        # Genuinely site-less new topic reuses verified YouTube destination with the NEW query.
        out_ctx = await s.handle_turn("Now search for AI automation tutorials.")
        assert out_ctx["browser_search"]["ok"] is True
        assert len(state["browser_calls"]) == before + 1
        assert state["browser_calls"][-1]["query"] == "AI automation tutorials"
        assert "search_query=AI+automation+tutorials" in state["lines"][-1]
        await s.close()

    asyncio.run(_run())
    store.close()


# ---------------------------------------------------------------------------
# C. Memory validation (unit + mid-session DB TTL expiry)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("memory_state", "memory_expired", "expected_reason"),
    [
        (None, False, "missing_verified_destination"),
        ({}, False, "missing_verified_destination"),
        ({"last_verified_result": _valid_lvr()}, True, "expired_memory"),
        ({"last_verified_result": _valid_lvr(verified=False)}, False, "missing_verified_destination"),
        ({"last_verified_result": _valid_lvr(ok=False)}, False, "missing_verified_destination"),
        ({"last_verified_result": _valid_lvr(site="")}, False, "missing_site_or_target"),
        ({"last_verified_result": _valid_lvr(target_app="")}, False, "missing_site_or_target"),
        ({"last_verified_result": _valid_lvr(site="github.com")}, False, "unsupported_or_ambiguous_destination"),
        ({"last_verified_result": _valid_lvr(kind="local_file")}, False, "unsupported_or_ambiguous_destination"),
        ({"last_verified_result": _valid_lvr(kind="ambiguous_page")}, False, "unsupported_or_ambiguous_destination"),
        (
            {"last_verified_result": _valid_lvr(target_app="com.unsupported.Browser")},
            False,
            "unsupported_or_ambiguous_destination",
        ),
        (
            {"last_verified_result": _valid_lvr(target_app="com.brave.Browser,com.google.Chrome")},
            False,
            "unsupported_or_ambiguous_destination",
        ),
    ],
)
def test_c_unsafe_or_stale_memory_always_clarifies(
    memory_state: dict[str, Any] | None,
    memory_expired: bool,
    expected_reason: str,
) -> None:
    intent = FollowUpIntent(kind="search_new_topic", language="en", query="AI automation tutorials")
    res = resolve_followup_intent(
        intent,
        reply_lang="en",
        memory_state=memory_state,
        memory_expired=memory_expired,
    )
    assert res.status == "clarify"
    assert res.reason == expected_reason
    assert res.browser_hint == ""
    assert res.target == ""


@pytest.mark.parametrize("site", ["www.youtube.com", "youtube.com"])
def test_c_valid_unexpired_verified_memory_resolves(site: str) -> None:
    intent = FollowUpIntent(kind="search_new_topic", language="en", query="AI automation tutorials")
    res = resolve_followup_intent(
        intent,
        reply_lang="en",
        memory_state={"last_verified_result": _valid_lvr(site=site)},
        memory_expired=False,
    )
    assert res.status == "execute_search"
    assert res.query == "AI automation tutorials"
    assert res.browser_hint == _BRAVE
    assert res.target == site
    assert res.requires_fresh_check is True


def test_c_session_rejects_missing_unverified_and_mid_session_expired_memory(tmp_path: Path) -> None:
    store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)

    async def _run() -> None:
        s, _ws, state = await _make_session(tmp_path, store)

        # Missing memory -> clarify, zero browser calls.
        out_missing = await s.handle_turn("Search for AI automation tutorials")
        assert out_missing.get("browser_search") is None
        assert "which site or browser" in out_missing["reply"].lower()
        assert state["browser_calls"] == []

        # Seed verified result directly into DB and expire it mid-session (simulating TTL lapse).
        s._record_structured_fact(
            active_language="en",
            intent="youtube_search",
            topic="Python tutorials",
            last_verified_result=_valid_lvr(query="Python tutorials"),
        )
        store.db.execute(
            "UPDATE memory_state SET expires_at = ? WHERE conversation_id = ?",
            (time.time() - 5.0, s.conversation_id),
        )
        store.db.commit()

        out_expired = await s.handle_turn("Now search for Rust tutorials")
        assert out_expired.get("browser_search") is None
        assert "expired" in out_expired["reply"].lower()
        assert state["browser_calls"] == []

        # Unverified result persisted into memory_state must still clarify (even if bypassing save validator).
        with pytest.raises(ValueError):
            store.save_memory_state(
                s.conversation_id,
                {"last_verified_result": _valid_lvr(verified=False)},
                session_id=s.id,
            )
        store.db.execute(
            "UPDATE memory_state SET state_json = ?, expires_at = ? WHERE conversation_id = ?",
            (
                json.dumps({"last_verified_result": _valid_lvr(verified=False)}),
                time.time() + 3600.0,
                s.conversation_id,
            ),
        )
        store.db.commit()
        out_unverified = await s.handle_turn("Now search for Go tutorials")
        assert out_unverified.get("browser_search") is None
        assert "which site or browser" in out_unverified["reply"].lower()
        assert state["browser_calls"] == []
        await s.close()

    asyncio.run(_run())
    store.close()


# ---------------------------------------------------------------------------
# D. False positives (local files/apps/settings/tasks & questions)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "utterance",
    [
        "Find my Downloads folder.",
        "Search files.",
        "Open a PDF.",
        "Find my desktop notes.",
        "Search browser history.",
        "Open Settings.",
        "Find a task.",
        "What is Python?",
        "How do I find Python tutorials?",
        "Find out how async works.",
    ],
)
def test_d_local_intents_and_questions_never_parse_as_siteless_search(utterance: str) -> None:
    assert parse_followup_intent(utterance) is None


def test_d_session_preserves_non_browser_routes_even_with_verified_youtube_memory(tmp_path: Path) -> None:
    store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)

    async def _run() -> None:
        s, _ws, state = await _make_session(tmp_path, store)
        s._record_structured_fact(
            active_language="en",
            intent="youtube_search",
            topic="Python tutorials",
            last_verified_result=_valid_lvr(query="Python tutorials"),
        )
        for phrase in (
            "Find my Downloads folder.",
            "Search files.",
            "Open a PDF.",
            "Find my desktop notes.",
            "Search browser history.",
            "Open Settings.",
            "Find a task.",
            "What is Python?",
            "How do I find Python tutorials?",
        ):
            out = await s.handle_turn(phrase)
            assert out.get("browser_search") is None, phrase
        assert state["browser_calls"] == []
        await s.close()

    asyncio.run(_run())
    store.close()


# ---------------------------------------------------------------------------
# E. Session & task safety (active task & checkpoint preservation, WireGate/TaskScope)
# ---------------------------------------------------------------------------


def test_e_new_topic_and_clarification_preserve_active_task_and_use_safety_pipeline(tmp_path: Path) -> None:
    store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)

    async def _run() -> None:
        s, _ws, state = await _make_session(tmp_path, store)

        # Create an unrelated active task with a structured checkpoint.
        task = store.add("Organize downloads", activate=True, session_id=s.id, conversation_id=s.conversation_id)
        s.current = task.id
        ckpt = {
            "objective": "Organize downloads",
            "current_stage": "scanning",
            "completed_actions": [{"action": "list_files", "verified": True, "evidence": "dir_scan"}],
            "pending_actions": [{"action": "review_plan", "mutating": False, "requires_verification": True}],
            "next_safe_step": "confirm_folder_rules",
        }
        s._save_task_ckpt(task.id, ckpt)
        ckpt_before = store.load_task_checkpoint(task.id)

        # Clarification with no verified destination dispatches nothing and leaves task intact.
        out_clar = await s.handle_turn("Search for AI automation tutorials")
        assert out_clar.get("browser_search") is None
        assert state["browser_calls"] == []
        assert s.current == task.id
        assert store.get(task.id).status == "active"
        assert store.load_task_checkpoint(task.id) == ckpt_before

        # Initial explicit YouTube search succeeds and populates verified memory.
        out_first = await s.handle_turn("Search Python tutorials on YouTube")
        assert out_first["browser_search"]["ok"] is True
        assert out_first["browser_search"]["results_verified"] is True
        assert state["browser_calls"][-1]["query"] == "Python tutorials"
        assert state["scopes"][-1] is True

        # Follow-up "Search again" still repeats previous query.
        out_again = await s.handle_turn("Search again")
        assert out_again["browser_search"]["ok"] is True
        assert state["browser_calls"][-1]["query"] == "Python tutorials"

        # Site-less new topic executes ONCE with the NEW query via TaskScope + WireGate + fresh table verification.
        out_new = await s.handle_turn("Now search for AI automation tutorials.")
        assert out_new["browser_search"]["ok"] is True
        assert out_new["browser_search"]["results_verified"] is True
        assert len(state["browser_calls"]) == 3
        assert state["browser_calls"][-1]["query"] == "AI automation tutorials"
        assert state["scopes"] == [True, True, True]
        assert len(state["wire_tables"]) == 3
        assert s._active_task_scope is None  # Revoked after search completes.

        # Unrelated active task and its checkpoint remain completely untouched.
        assert s.current == task.id
        task_after = store.get(task.id)
        assert task_after is not None and task_after.status == "active"
        assert store.load_task_checkpoint(task.id) == ckpt_before
        mem_row = store.load_memory_state(s.conversation_id)
        assert mem_row is not None and mem_row["active_task_id"] == task.id

        # Voice-only mode refuses even with valid verified memory.
        s.cfg = replace(s.cfg, voice_only=True)
        out_vo = await s.handle_turn("Find Go tutorials")
        assert out_vo.get("browser_search") is None
        assert len(state["browser_calls"]) == 3
        await s.close()

    asyncio.run(_run())
    store.close()


# ---------------------------------------------------------------------------
# F. M4.3.1 regression follow-up: explicit unsupported destinations clarify without Gemini
# ---------------------------------------------------------------------------


def test_f_unsupported_destinations_clarify_without_gemini_or_youtube_fallback(tmp_path: Path) -> None:
    from freefall.automation.feedback import format_missing_provider_reply
    from freefall.server.dispatch import MissingKey

    store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)

    async def _run() -> None:
        s, _ws, state = await _make_session(tmp_path, store)
        s._record_structured_fact(
            active_language="en",
            intent="youtube_search",
            topic="Python tutorials",
            last_verified_result=_valid_lvr(query="Python tutorials"),
        )

        # Ensure falling through to MissingKey("gemini") would fail the test explicitly.
        async def _forbid_start(*_a: Any, **_k: Any) -> Any:
            raise MissingKey("gemini", "GEMINI_API_KEY")

        s.start = _forbid_start  # type: ignore[method-assign]

        cases = [
            ("Search GitHub for FastAPI.", "github"),
            ("Search for Python documentation on docs.python.org.", "docs.python.org"),
            ("Find AI tutorials on Google.", "google"),
            ("Search on ExampleSite for Python.", "examplesite"),
            ("Find FastAPI on reddit.com.", "reddit.com"),
        ]
        for utterance, expected_label in cases:
            out = await s.handle_turn(utterance)
            assert out.get("browser_search") is None, utterance
            assert out["reply"] != format_missing_provider_reply(lang="en"), utterance
            low = out["reply"].lower()
            assert expected_label in low, (utterance, out["reply"])
            assert "only youtube search" in low, (utterance, out["reply"])
            assert "missingkey" not in low and "gemini" not in low
        assert state["browser_calls"] == []

        # Explicit YouTube search and search_again still work normally.
        out_yt = await s.handle_turn("Search YouTube for Python tutorials")
        assert out_yt["browser_search"]["ok"] is True
        assert state["browser_calls"][-1]["query"] == "Python tutorials"
        out_again = await s.handle_turn("Search again")
        assert out_again["browser_search"]["ok"] is True
        assert state["browser_calls"][-1]["query"] == "Python tutorials"
        assert len(state["browser_calls"]) == 2
        await s.close()

    asyncio.run(_run())
    store.close()
