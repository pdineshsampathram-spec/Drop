"""Offline M4.3.4-F2 tests for natural-language multilingual search reliability.

Tests English (14), Telugu (9), Tenglish/mixed (11), ASR normalization variants,
contextual memory safety, explicit destination precedence, negative/question/local
exclusions, session-level `handle_turn()` routing without `MissingKey("gemini")`,
active-task preservation, and privacy-safe Phase 7 routing telemetry.
Never calls Sarvam, Gemini, or any external API, never touches `~/.freefall/tasks.sqlite`.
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
    FollowUpIntent,
    match_unsupported_search_destination,
    parse_followup_intent,
    parse_youtube_search_request,
    resolve_followup_intent,
)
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


def _cfg(tmp_path: Path, *, lang: str = "en") -> Config:
    empty = tmp_path / "drop.toml"
    empty.write_text("", encoding="utf-8")
    return load_drop_config(
        path=empty,
        overrides={
            "persist_transcripts": False,
            "preferred_reply_language": lang,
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


def _valid_lvr(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "kind": "youtube_results",
        "target_app": _BRAVE,
        "site": "www.youtube.com",
        "query": "Old topic",
        "element_count": 8,
        "ok": True,
        "verified": True,
        "ts": time.time(),
    }
    base.update(overrides)
    return base


async def _make_session(tmp_path: Path, store: TaskStore, *, lang: str = "en") -> tuple[Session, _MockWS, dict[str, Any]]:
    ws = _MockWS()
    s = Session(_cfg(tmp_path, lang=lang), ws=ws, task_store=store)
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
# 1. English natural phrasings (14 cases)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("utterance", "route_kind", "expected_query"),
    [
        ("Search YouTube for Python tutorials.", "explicit", "Python tutorials"),
        ("Find AI agents on YouTube.", "explicit", "AI agents"),
        ("Search for machine learning courses on YouTube.", "explicit", "machine learning courses"),
        ("Find YouTube videos about LangChain.", "explicit", "LangChain"),
        ("Show me YouTube videos about RAG.", "explicit", "RAG"),
        ("Search Python asyncio using YouTube.", "explicit", "Python asyncio"),
        ("YouTube search FastAPI tutorials.", "explicit", "FastAPI tutorials"),
        ("Can you look up LangChain tutorials?", "siteless", "LangChain tutorials"),
        ("Find some videos about AI automation.", "siteless", "AI automation"),
        ("Show me videos about RAG.", "siteless", "RAG"),
        ("Now search for AI automation tutorials.", "siteless", "AI automation tutorials"),
        ("Find computer vision tutorials.", "siteless", "computer vision tutorials"),
        ("Search for Rust programming tutorials.", "siteless", "Rust programming tutorials"),
        ("Search about prompt engineering.", "siteless", "prompt engineering"),
    ],
)
def test_english_natural_search_matrix(utterance: str, route_kind: str, expected_query: str) -> None:
    if route_kind == "explicit":
        yt = parse_youtube_search_request(utterance)
        assert yt is not None and yt.status == "search", utterance
        assert yt.query == expected_query, (utterance, yt)
        assert parse_followup_intent(utterance) is None, utterance
    else:
        assert parse_youtube_search_request(utterance) is None, utterance
        fu = parse_followup_intent(utterance)
        assert fu is not None and fu.kind == "search_new_topic", (utterance, fu)
        assert fu.query == expected_query, (utterance, fu)


@pytest.mark.parametrize("utterance", ["Search again.", "Search that again.", "Repeat the search."])
def test_english_search_again_variants(utterance: str) -> None:
    fu = parse_followup_intent(utterance)
    assert fu is not None and fu.kind == "search_again", (utterance, fu)


# ---------------------------------------------------------------------------
# 2. Telugu-script matrix (9 cases)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("utterance", "route_kind", "expected_query"),
    [
        ("యూట్యూబ్\u200cలో Python tutorials వెతుకు.", "explicit", "Python tutorials"),
        ("యూట్యూబ్\u200cలో Python tutorials సెర్చ్ చేయి.", "explicit", "Python tutorials"),
        ("యూట్యూబ్\u200cలో Python tutorials సెర్చ్\u200cచేయి.", "explicit", "Python tutorials"),
        ("యూట్యూబ్\u200cలోనే AI agents సోధించు", "explicit", "AI agents"),
        ("పైథాన్ ట్యుటోరియల్స్ యూట్యూబ్\u200cలో వెతుకు", "explicit", "పైథాన్ ట్యుటోరియల్స్"),
        ("యూట్యూబులో AI automation ఫైండ్ చేయ్", "explicit", "AI automation"),
        ("AI automation tutorials కోసం వెతుకు", "siteless", "AI automation tutorials"),
        ("AI automation tutorials గురించి వెతుకు", "siteless", "AI automation tutorials"),
        ("RAG వీడియోలు చూపించు", "siteless", "RAG"),
    ],
)
def test_telugu_natural_search_matrix(utterance: str, route_kind: str, expected_query: str) -> None:
    if route_kind == "explicit":
        yt = parse_youtube_search_request(utterance)
        assert yt is not None and yt.status == "search", utterance
        assert yt.query == expected_query, (utterance, yt)
        assert parse_followup_intent(utterance) is None
    else:
        fu = parse_followup_intent(utterance)
        assert fu is not None and fu.kind == "search_new_topic", (utterance, fu)
        assert fu.query == expected_query, (utterance, fu)


@pytest.mark.parametrize("utterance", ["మళ్లీ వెతుకు.", "మళ్లీ search చెయ్యి.", "మళ్లీ సెర్చ్\u200cచెయ్యి."])
def test_telugu_search_again_variants(utterance: str) -> None:
    fu = parse_followup_intent(utterance)
    assert fu is not None and fu.kind == "search_again", (utterance, fu)


# ---------------------------------------------------------------------------
# 3. Tenglish & ASR normalization matrix (11 cases)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("utterance", "route_kind", "expected_query"),
    [
        ("YouTube lo Python tutorials search chey.", "explicit", "Python tutorials"),
        ("Python tutorials YouTube lo vetuku.", "explicit", "Python tutorials"),
        ("AI agents gurinchi YouTube lo search cheyyi.", "explicit", "AI agents"),
        ("hey drop please search youtube for python 3.12 tutorials", "explicit", "python 3.12 tutorials"),
        ("Search YouTubeలో Python tutorials", "explicit", "Python tutorials"),
        ("యూట్యూబ్\u200dలో RAG tutorials సెర్చ్\u200dచేయ్", "explicit", "RAG tutorials"),
        ("యూట్యూబ్\u200cలొ FastAPI tutorials సెర్చ్చేయి", "explicit", "FastAPI tutorials"),
        ("Python tutorials యూట్యూబ్\u200cలో search", "explicit", "Python tutorials"),
        ("AI agents gurinchi search cheyyi", "siteless", "AI agents"),
        ("Python tutorials search chey", "siteless", "Python tutorials"),
        ("RAG videos chupinchu", "siteless", "RAG"),
    ],
)
def test_tenglish_and_asr_normalization_matrix(utterance: str, route_kind: str, expected_query: str) -> None:
    if route_kind == "explicit":
        yt = parse_youtube_search_request(utterance)
        assert yt is not None and yt.status == "search", utterance
        assert yt.query == expected_query, (utterance, yt)
        assert parse_followup_intent(utterance) is None
    else:
        fu = parse_followup_intent(utterance)
        assert fu is not None and fu.kind == "search_new_topic", (utterance, fu)
        assert fu.query == expected_query, (utterance, fu)


# ---------------------------------------------------------------------------
# 4. Questions, local ops, vague commands & explicit unsupported destinations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "utterance",
    [
        "What is YouTube?",
        "How does YouTube work?",
        "What are AI agents?",
        "Explain RAG.",
        "How do I search for Python tutorials?",
        "Can you explain RAG?",
        "యూట్యూబ్ ఎలా పనిచేస్తుంది?",
        "Python అంటే ఏమిటి?",
        "Python అంటే ఏమిటి",
        "Find my Downloads folder.",
        "Search local files.",
        "Open a PDF.",
        "Find desktop notes.",
        "Search browser history.",
        "Open Settings.",
        "Find a task.",
        "Search for something",
        "Find some videos",
    ],
)
def test_questions_local_and_vague_never_become_valid_search(utterance: str) -> None:
    yt = parse_youtube_search_request(utterance)
    assert yt is None or yt.status == "ambiguous", (utterance, yt)
    assert parse_followup_intent(utterance) is None, utterance


@pytest.mark.parametrize(
    ("utterance", "expected_dest"),
    [
        ("Search GitHub for FastAPI.", "GitHub"),
        ("Search Google for AI agents.", "Google"),
        ("Find Python documentation on docs.python.org.", "docs.python.org"),
        ("Search Reddit for AI agent discussions.", "Reddit"),
        ("Find information on Wikipedia.", "Wikipedia"),
    ],
)
def test_explicit_unsupported_destinations_never_become_youtube(utterance: str, expected_dest: str) -> None:
    assert parse_youtube_search_request(utterance) is None, utterance
    assert parse_followup_intent(utterance) is None, utterance
    assert match_unsupported_search_destination(utterance) == expected_dest


# ---------------------------------------------------------------------------
# 5. Memory safety matrix for contextual site-less resolution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mem", "expired", "ok_status", "reason"),
    [
        ({"last_verified_result": _valid_lvr()}, False, "execute_search", "contextual_youtube_new_topic"),
        ({"last_verified_result": _valid_lvr()}, True, "clarify", "expired_memory"),
        (None, False, "clarify", "missing_verified_destination"),
        ({"last_verified_result": _valid_lvr(verified=False)}, False, "clarify", "missing_verified_destination"),
        ({"last_verified_result": _valid_lvr(ok=False)}, False, "clarify", "missing_verified_destination"),
        ({"last_verified_result": _valid_lvr(site="github.com")}, False, "clarify", "unsupported_or_ambiguous_destination"),
        ({"last_verified_result": _valid_lvr(target_app="com.unknown.Browser")}, False, "clarify", "unsupported_or_ambiguous_destination"),
    ],
)
def test_contextual_memory_validation_matrix(
    mem: dict[str, Any] | None,
    expired: bool,
    ok_status: str,
    reason: str,
) -> None:
    res = resolve_followup_intent(
        FollowUpIntent(kind="search_new_topic", language="en", query="LangChain tutorials"),
        reply_lang="en",
        memory_state=mem,
        memory_expired=expired,
    )
    assert res.status == ok_status
    assert res.reason == reason


# ---------------------------------------------------------------------------
# 6. End-to-end Session.handle_turn() convergence, safety & telemetry
# ---------------------------------------------------------------------------


def test_session_converges_all_families_without_gemini_and_emits_safe_telemetry(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)

    async def _run() -> None:
        s, _ws, state = await _make_session(tmp_path, store, lang="en")
        task = store.add("Organize local workspace", activate=True, session_id=s.id, conversation_id=s.conversation_id)
        s.current = task.id
        s._save_task_ckpt(
            task.id,
            {
                "objective": "Organize local workspace",
                "current_stage": "planning",
                "completed_actions": [],
                "pending_actions": [],
                "next_safe_step": "review",
            },
        )
        ckpt_saved = store.load_task_checkpoint(task.id)

        async def _forbid_start(*_a: Any, **_k: Any) -> Any:
            raise MissingKey("gemini", "GEMINI_API_KEY")

        s.start = _forbid_start  # type: ignore[method-assign]

        # Valid explicit + contextual + Tenglish + Telugu + search_again turns.
        seq = [
            ("Show me YouTube videos about RAG.", "RAG"),
            ("Can you look up LangChain tutorials?", "LangChain tutorials"),
            ("Repeat the search.", "LangChain tutorials"),
            ("యూట్యూబ్\u200cలో Python tutorials సెర్చ్\u200cచేయి.", "Python tutorials"),
            ("AI agents gurinchi search cheyyi.", "AI agents"),
            ("మళ్లీ search చెయ్యి.", "AI agents"),
        ]
        for idx, (utterance, expected_q) in enumerate(seq, start=1):
            out = await s.handle_turn(utterance)
            assert out["browser_search"]["ok"] is True, utterance
            assert out["browser_search"]["results_verified"] is True, utterance
            assert len(state["browser_calls"]) == idx, utterance
            assert state["browser_calls"][-1]["query"] == expected_q, (utterance, state["browser_calls"][-1])
            assert state["scopes"][-1] is True
            assert s._active_task_scope is None
            assert s.current == task.id
            assert store.get(task.id).status == "active"
            assert store.load_task_checkpoint(task.id) == ckpt_saved

        # Unsupported sites, questions, and local ops dispatch zero browser searches.
        before = len(state["browser_calls"])
        for u in (
            "Search GitHub for FastAPI.",
            "Find information on Wikipedia.",
            "What is YouTube?",
            "Python అంటే ఏమిటి?",
            "Explain RAG.",
        ):
            out = await s.handle_turn(u)
            assert out.get("browser_search") is None, u
        assert len(state["browser_calls"]) == before

        assert all(m.content == "" for m in store.messages(s.conversation_id))
        await s.close()

    asyncio.run(_run())
    store.close()
    err = capsys.readouterr().err
    assert "explicit_site=1 search_match=1 search_kind=search has_query=1 dest=youtube_explicit dispatches=1 verified=1 fallback=none" in err
    assert "explicit_site=0 search_match=1 search_kind=search_new_topic has_query=1 dest=youtube_memory dispatches=1 verified=1 fallback=none" in err
    assert "explicit_site=0 search_match=1 search_kind=search_again has_query=1 dest=youtube_memory dispatches=1 verified=1 fallback=none" in err
    assert "explicit_site=1 search_match=1 search_kind=unsupported_destination has_query=0 dest=unsupported_site dispatches=0 verified=none fallback=none" in err
    assert "MissingKey" not in err
    # Verify zero sensitive query/utterance/response leakage into telemetry logs.
    for forbidden in ("LangChain", "FastAPI", "Wikipedia", "Python tutorials", "AI agents", "Explain RAG"):
        assert forbidden not in err
