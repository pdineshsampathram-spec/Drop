"""Offline M4.3.4-F1 regression tests for Telugu/Tenglish YouTube normalization.

Covers Unicode-safe Telugu vowel-mark boundaries (`ో` U+0C4B category Mc), conservative
ZWNJ (`U+200C`) / ZWJ (`U+200D`) compound-verb splitting, query preservation, negative/safety
cases, and end-to-end mocked `Session.handle_turn()` routing with zero `MissingKey("gemini")`.
Never calls Sarvam/Gemini/external APIs or touches `~/.freefall/tasks.sqlite`.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import brain_host
import pytest

from freefall.automation.voice_map import (
    _normalize_yt_compounds,
    _normalize_yt_tokens,
    parse_followup_intent,
    parse_youtube_search_request,
    summarize_youtube_utterance_structure,
)
from freefall.automation.tools import AppIdentity, MockAppBackend, MockWindowAXBackend, WindowInfo
from freefall.config import Config, load_drop_config
from freefall.elements import parse_table
from freefall.server.dispatch import MissingKey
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


def _cfg(tmp_path: Path) -> Config:
    empty = tmp_path / "drop.toml"
    empty.write_text("", encoding="utf-8")
    return load_drop_config(
        path=empty,
        overrides={
            "persist_transcripts": False,
            "preferred_reply_language": "mixed",
            "free_tier_only": True,
            "browser_runner_enabled": True,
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


async def _make_session(tmp_path: Path, store: TaskStore) -> tuple[Session, _MockWS, dict[str, Any]]:
    ws = _MockWS()
    s = Session(_cfg(tmp_path), ws=ws, task_store=store)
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
    state: dict[str, Any] = {"seq": 1, "browser_calls": [], "scopes": [], "wire_tables": []}
    orig_bs = s.browser_search

    async def _spy_bs(*, query: Any, bundle_id: Any, session_id: Any = None, timeout_s: float = 30.0):
        state["browser_calls"].append({"query": query, "bundle_id": bundle_id})
        return await orig_bs(query=query, bundle_id=bundle_id, session_id=session_id, timeout_s=timeout_s)

    s.browser_search = _spy_bs  # type: ignore[method-assign]

    async def _on_req(_key: str, kind: str, _timeout: float, **data: Any) -> Any:
        if kind == "confirm.request":
            return False
        line = str(data["cmds"][0]["line"]) if data.get("cmds") else ""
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
# A. Site suffix normalization (Telugu vowel-mark `ో` U+0C4B boundary fix)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected_tokens"),
    [
        ("యూట్యూబ్\u200cలో", ["యూట్యూబ్", "లో"]),
        ("YouTubeలో", ["youtube", "లో"]),
        ("యూట్యూబ్\u200cలొ", ["యూట్యూబ్", "లొ"]),
        ("YouTube లో", ["youtube", "లో"]),
        ("యూట్యూబ్ లో", ["యూట్యూబ్", "లో"]),
        ("యూట్యూబ్\u200cలో.", ["యూట్యూబ్", "లో"]),
        ("యూట్యూబ్\u200cలో,", ["యూట్యూబ్", "లో"]),
        ("YouTubeలో!", ["youtube", "లో"]),
    ],
)
def test_a_site_suffix_normalization_unicode_safe(raw: str, expected_tokens: list[str]) -> None:
    toks = _normalize_yt_tokens(raw)
    assert toks == expected_tokens, (raw, toks)
    struct = summarize_youtube_utterance_structure(raw)
    assert "has_yt=1" in struct, (raw, struct)


def test_a_non_delimited_site_suffix_not_corrupted() -> None:
    # No delimiter after `లో` -> must not split inside an arbitrary token.
    assert _normalize_yt_compounds("YouTubeలోpython") == "YouTubeలోpython"


# ---------------------------------------------------------------------------
# B. Compound verb normalization (ZWNJ U+200C, ZWJ U+200D, glued, spaced)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected_tokens"),
    [
        ("సెర్చ్\u200cచేయి", ["సెర్చ్", "చేయి"]),
        ("సెర్చ్\u200dచేయి", ["సెర్చ్", "చేయి"]),
        ("సెర్చ్చేయి", ["సెర్చ్", "చేయి"]),
        ("సెర్చ్ చేయి", ["సెర్చ్", "చేయి"]),
        ("వెతుకు\u200cచేయి", ["వెతుకు", "చేయి"]),
        ("వెతుకు చేయి", ["వెతుకు", "చేయి"]),
        ("సెర్చ్\u200cచేయండి", ["సెర్చ్", "చేయండి"]),
        ("సెర్చ్\u200dచెయ్యి", ["సెర్చ్", "చెయ్యి"]),
    ],
)
def test_b_compound_verb_normalization(raw: str, expected_tokens: list[str]) -> None:
    toks = _normalize_yt_tokens(raw)
    assert toks == expected_tokens, (raw, toks)
    struct = summarize_youtube_utterance_structure(raw)
    assert "has_sv=1" in struct and "has_aux=1" in struct, (raw, struct)


def test_b_unrelated_zwnj_and_emoji_zwj_preserved_in_query() -> None:
    phrase = "యూట్యూబ్\u200cలో ఫైర్\u200cఫాక్స్ \U0001f468\u200d\U0001f4bb tutorials సెర్చ్\u200cచేయి"
    norm = _normalize_yt_compounds(phrase)
    assert "ఫైర్\u200cఫాక్స్" in norm
    assert "\U0001f468\u200d\U0001f4bb" in norm
    yt = parse_youtube_search_request(phrase)
    assert yt is not None and yt.status == "search"
    assert "ఫైర్\u200cఫాక్స్" in yt.query
    assert "\U0001f468\u200d\U0001f4bb" in yt.query


# ---------------------------------------------------------------------------
# C. End-to-end explicit YouTube searches (including exact live Test 1 fingerprint)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("utterance", "expected_query"),
    [
        ("యూట్యూబ్\u200cలో Python tutorials సెర్చ్\u200cచేయి", "Python tutorials"),
        ("Search YouTubeలో Python tutorials", "Python tutorials"),
        ("యూట్యూబ్\u200cలో Python tutorials సెర్చ్ చేయండి", "Python tutorials"),
        ("Python tutorials యూట్యూబ్\u200cలో search", "Python tutorials"),
        ("యూట్యూబ్\u200dలో Python tutorials సెర్చ్\u200dచేయి", "Python tutorials"),
        ("యూట్యూబ్\u200cలొ Python tutorials సెర్చ్చేయి", "Python tutorials"),
        ("Search YouTube for Python tutorials.", "Python tutorials"),
    ],
)
def test_c_explicit_youtube_variants_parse_cleanly_and_bypass_followup(
    utterance: str,
    expected_query: str,
) -> None:
    yt = parse_youtube_search_request(utterance)
    assert yt is not None, utterance
    assert yt.status == "search", (utterance, yt)
    assert yt.query == expected_query, (utterance, yt)
    # Explicit YouTube must NEVER be misclassified as search_again or site-less new topic.
    assert parse_followup_intent(utterance) is None, utterance


# ---------------------------------------------------------------------------
# D. Negative & safety cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "utterance",
    [
        "What is YouTube?",
        "Find my Downloads folder",
        "Search GitHub for FastAPI",
        "Search docs.python.org for asyncio",
        "యూట్యూబ్\u200cలో పైథాన్ గురించి చెప్పండి",
        "యూట్యూబ్ ఎలా పనిచేస్తుంది",
        "యూట్యూబ్\u200cలో search ఎలా చేయాలి",
    ],
)
def test_d_negative_and_question_cases_never_become_youtube_search(utterance: str) -> None:
    assert parse_youtube_search_request(utterance) is None, utterance


def test_d_search_again_preserved() -> None:
    for u in ("Search again", "malli search cheyyi", "మళ్లీ వెతుకు"):
        fu = parse_followup_intent(u)
        assert fu is not None and fu.kind == "search_again", (u, fu)


# ---------------------------------------------------------------------------
# E. Session-level mocked handle_turn() regression tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "utterance",
    [
        "యూట్యూబ్\u200cలో Python tutorials సెర్చ్\u200cచేయి",
        "Search YouTubeలో Python tutorials",
        "యూట్యూబ్\u200dలో Python tutorials సెర్చ్\u200dచేయి",
        "Python tutorials యూట్యూబ్\u200cలో search",
        "Search YouTube for Python tutorials.",
    ],
)
def test_e_session_routes_deterministically_without_gemini_or_transcript_persistence(
    tmp_path: Path,
    utterance: str,
) -> None:
    store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)

    async def _run() -> None:
        s, _ws, state = await _make_session(tmp_path, store)
        # Preserve an unrelated active task across the deterministic search.
        task = store.add("Organize local notes", activate=True, session_id=s.id, conversation_id=s.conversation_id)
        s.current = task.id
        s._save_task_ckpt(
            task.id,
            {
                "objective": "Organize local notes",
                "current_stage": "drafting",
                "completed_actions": [],
                "pending_actions": [],
                "next_safe_step": "review_notes",
            },
        )
        ckpt_saved = store.load_task_checkpoint(task.id)

        # Any fallthrough to Gemini reasoning must fail this test immediately.
        async def _forbid_start(*_a: Any, **_k: Any) -> Any:
            raise MissingKey("gemini", "GEMINI_API_KEY")

        s.start = _forbid_start  # type: ignore[method-assign]

        out = await s.handle_turn(utterance)
        assert out["browser_search"]["ok"] is True
        assert out["browser_search"]["results_verified"] is True
        assert len(state["browser_calls"]) == 1
        assert state["browser_calls"][0]["query"] == "Python tutorials"
        assert state["scopes"] == [True]
        assert len(state["wire_tables"]) == 1
        assert s._active_task_scope is None
        assert s.current == task.id
        assert store.get(task.id).status == "active"
        assert store.load_task_checkpoint(task.id) == ckpt_saved
        assert all(m.content == "" for m in store.messages(s.conversation_id))
        await s.close()

    asyncio.run(_run())
    store.close()


def test_e_session_unsupported_and_question_routes_stay_safe(tmp_path: Path) -> None:
    store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)

    async def _run() -> None:
        s, _ws, state = await _make_session(tmp_path, store)

        async def _forbid_start(*_a: Any, **_k: Any) -> Any:
            raise MissingKey("gemini", "GEMINI_API_KEY")

        s.start = _forbid_start  # type: ignore[method-assign]

        out_gh = await s.handle_turn("Search GitHub for FastAPI")
        assert out_gh.get("browser_search") is None
        assert "github" in out_gh["reply"].lower()
        assert "youtube search matrame" in out_gh["reply"].lower()

        out_q = await s.handle_turn("What is YouTube?")
        assert out_q.get("browser_search") is None
        assert out_q["decision"]["category"] == "conversation"

        assert state["browser_calls"] == []
        assert all(m.content == "" for m in store.messages(s.conversation_id))
        await s.close()

    asyncio.run(_run())
    store.close()
