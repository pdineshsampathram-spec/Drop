"""Offline P0.2 tests: real `Session.handle_turn()` multilingual YouTube search routing.

Verifies the complete production path without any live browser, app launch,
external LLM/API call, microphone, screenshot, or network access:

  User utterance
    -> `Session.handle_turn()`
    -> `IntentRouter.route()` (zero-LLM deterministic path)
    -> `parse_youtube_search_request()` (EN / TE / Tenglish / code-switching)
    -> `Session.browser_search()` (exact single call)
    -> `execute_direct_youtube_search_slice()` (`direct_search_navigation`)
    -> `TaskScope` (created for public non-sensitive queries; revoked unconditionally)
    -> `WireGate` (remains authoritative; refuses/escalates sensitive queries)
    -> fresh ElementStore table replacement + paired frame verification
    -> localized completion / failure / clarification reply respecting `reply_lang`.
"""

from __future__ import annotations

import asyncio
from typing import Any
from urllib.parse import parse_qs, urlsplit

import brain_host
import pytest

from freefall.automation.tools import AppIdentity, MockAppBackend, MockWindowAXBackend, WindowInfo
from freefall.config import Config, load_drop_config
from freefall.elements import parse_table
from freefall.safety.risk_policy import RiskTier
from freefall.server import session as session_mod
from freefall.server.session import Session
from freefall.types import Frame

_BRAVE = "com.brave.Browser"
_PID = 964
_QUERY_EN = "AI agent automation tutorials"


@pytest.fixture(autouse=True)
def _pin_macos_host(monkeypatch: pytest.MonkeyPatch) -> None:
    brain_host.as_brain_host(monkeypatch, "macos")


class _MockWS:
    def __init__(self) -> None:
        self.sent: list[str] = []

    async def send(self, payload: str) -> None:
        self.sent.append(payload)


def _cfg(tmp_path: Any, **overrides: Any) -> Config:
    empty = tmp_path / "drop.toml"
    if not empty.exists():
        empty.write_text("", encoding="utf-8")
    return load_drop_config(
        path=empty,
        overrides={
            "persist_transcripts": False,
            "browser_runner_enabled": True,
            "tts_enabled": False,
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


def _page_table(
    table_id: str,
    seq: int,
    *,
    url: str,
    query: str = "",
    with_results: bool = False,
) -> dict[str, Any]:
    els: list[dict[str, Any]] = [
        {
            "n": 1,
            "role": "AXTextField",
            "title": "Address and search bar",
            "value": url,
            "x": 80,
            "y": 40,
            "w": 600,
            "h": 28,
        },
        {
            "n": 2,
            "role": "AXComboBox",
            "placeholder": "Search",
            "value": query if with_results else "",
            "enabled": True,
            "x": 300,
            "y": 90,
            "w": 360,
            "h": 34,
        },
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


class _ExplodingResponder:
    """Fails immediately if any LLM conversation call is unexpectedly attempted."""

    async def respond(self, *_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("LLM responder must not be called for deterministic YouTube search turns")

    async def respond_visual(self, *_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Visual LLM responder must not be called")


def _make_harness(
    tmp_path: Any,
    *,
    target_app: str | None = "Brave Browser",
    preferred_reply_language: str = "auto",
    mode: str = "background",
    confirmations: bool = True,
    wire_mode: str = "ok",
    attach_runner: bool = True,
) -> tuple[Session, dict[str, Any]]:
    s = Session(
        _cfg(
            tmp_path,
            preferred_reply_language=preferred_reply_language,
            browser_runner_enabled=attach_runner,
        ),
        ws=_MockWS(),
    )
    s.owner = False
    s.confirmations = confirmations
    create_data: dict[str, Any] = {
        "modes": ["dry-run", "background"],
        "mode": mode,
        "capture": "app",
    }
    if target_app is not None:
        create_data["target_app"] = target_app
    asyncio.run(s.create(create_data))

    state: dict[str, Any] = {
        "lines": [],
        "confirm_requests": [],
        "browser_search_calls": [],
        "start_calls": [],
        "scopes": [],
        "wire_mode": wire_mode,
        "seq": 1,
    }

    if attach_runner:
        s.attach_browser_runner(
            enabled=True,
            enable_native_discovery=False,
            app_backend=MockAppBackend([_brave_app()]),
            window_backend=MockWindowAXBackend([_brave_win()]),
            settle_timeout_s=0.4,
            quiet_settle_s=0.02,
        )

    orig_browser_search = s.browser_search

    async def _spy_browser_search(*, query: Any, bundle_id: Any, session_id: Any = None, timeout_s: float = 30.0):
        state["browser_search_calls"].append({"query": query, "bundle_id": bundle_id})
        return await orig_browser_search(query=query, bundle_id=bundle_id, session_id=session_id, timeout_s=timeout_s)

    s.browser_search = _spy_browser_search  # type: ignore[method-assign]

    async def _spy_start(text: str, **kw: Any) -> dict[str, Any]:
        state["start_calls"].append((text, kw))
        return {"task_id": 99, "title": text, "status": "running"}

    s.start = _spy_start  # type: ignore[method-assign]

    async def _on_req(_k: str, kind: str, _t: float, **data: Any) -> Any:
        if kind == "confirm.request":
            state["confirm_requests"].append(data)
            return False
        line = str(data["cmds"][0]["line"]) if data.get("cmds") else str(data.get("line") or "")
        state["lines"].append(line)
        state["scopes"].append(getattr(s, "_active_task_scope", None))
        wm = state["wire_mode"]
        if wm == "fail":
            return {"ok": False, "error": "navigation_failed"}
        if wm == "redirect":
            state["seq"] += 1
            _push(
                s,
                _page_table(
                    f"t{state['seq']}",
                    state["seq"],
                    url="https://accounts.google.com/signin",
                    with_results=True,
                ),
            )
            return {"ok": True, "at": 1.2, "observed": {"open": "url"}}
        if wm == "ok":
            # Mirror the navigated URL back into a fresh ElementStore table + paired frame.
            nav_url = line.split('"')[1] if '"' in line else ""
            q_vals = parse_qs(urlsplit(nav_url).query).get("search_query", [""])
            state["seq"] += 1
            _push(
                s,
                _page_table(
                    f"t{state['seq']}",
                    state["seq"],
                    url=nav_url,
                    query=q_vals[0],
                    with_results=True,
                ),
            )
            return {"ok": True, "at": 1.2, "observed": {"open": "url"}}
        return {"ok": True, "at": 1.2, "observed": {"open": "url"}}

    s.request = _on_req  # type: ignore[method-assign]
    _push(s, _page_table("t1", 1, url="https://www.youtube.com/"))
    return s, state


def _install_exploding_llm(s: Session, monkeypatch: pytest.MonkeyPatch) -> None:
    # Ensure no LLM classifier or responder is ever invoked during deterministic turns.
    def _boom_provider(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("External LLM provider must not be constructed or called")

    monkeypatch.setattr(session_mod, "get_provider", _boom_provider)
    s.responder = _ExplodingResponder()  # type: ignore[assignment]


# 1, 2, 3, 10, 11, 12, 13: EN / TE / Tenglish end-to-end via real Session.handle_turn().
@pytest.mark.parametrize(
    ("utterance", "expected_query", "pref_lang", "expected_reply_lang", "expected_tts", "reply_marker"),
    [
        (
            "Search YouTube for AI agent automation tutorials.",
            _QUERY_EN,
            "auto",
            "en",
            "en-IN",
            "Searched YouTube for",
        ),
        (
            "యూట్యూబ్‌లో AI agent automation tutorials వెతుకు.",
            _QUERY_EN,
            "te",
            "te",
            "te-IN",
            "యూట్యూబ్‌లో",
        ),
        (
            "YouTube lo AI agent automation tutorials search cheyyi.",
            _QUERY_EN,
            "auto",
            "mixed",
            "te-IN",
            "YouTube lo",
        ),
        # Reply language preference is NOT overridden by the English search query.
        (
            "Search YouTube for AI agent automation tutorials.",
            _QUERY_EN,
            "te",
            "te",
            "te-IN",
            "నిర్ధారించాను",
        ),
        (
            "Search YouTube for AI agent automation tutorials.",
            _QUERY_EN,
            "mixed",
            "mixed",
            "te-IN",
            "verify chesanu",
        ),
        (
            "యూట్యూబ్‌లో AI agent automation tutorials వెతుకు.",
            _QUERY_EN,
            "en",
            "en",
            "en-IN",
            "verified the results page",
        ),
    ],
)
def test_handle_turn_multilingual_youtube_search_e2e(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    utterance: str,
    expected_query: str,
    pref_lang: str,
    expected_reply_lang: str,
    expected_tts: str,
    reply_marker: str,
) -> None:
    s, st = _make_harness(tmp_path, preferred_reply_language=pref_lang)
    _install_exploding_llm(s, monkeypatch)

    out = asyncio.run(s.handle_turn(utterance))

    assert out["reply_language"] == expected_reply_lang
    assert out["tts_language"] == expected_tts
    assert expected_query in out["reply"]
    assert reply_marker in out["reply"]
    assert st["start_calls"] == []
    assert len(st["browser_search_calls"]) == 1
    assert st["browser_search_calls"][0]["query"] == expected_query
    assert st["browser_search_calls"][0]["bundle_id"] == "com.brave.browser"
    assert st["confirm_requests"] == []
    # Strictly one direct open command; zero typing, zero Return presses, zero duplicate nav.
    assert len(st["lines"]) == 1
    assert st["lines"][0].startswith('open "https://www.youtube.com/results?')
    nav_url = st["lines"][0].split('"')[1]
    assert parse_qs(urlsplit(nav_url).query) == {"search_query": [expected_query]}
    bs = out["browser_search"]
    assert bs["ok"] is True
    assert bs["url_verified"] is True
    assert bs["query_matched"] is True
    assert bs["results_verified"] is True
    assert bs["element_count"] == 2
    assert bs["diagnostics"]["route"] == "direct_search_navigation"
    assert bs["diagnostics"]["query_typed_count"] == 0
    assert bs["diagnostics"]["submit_press_count"] == 0
    assert bs["diagnostics"]["risk_tier"] == int(RiskTier.TIER_1_LOW_RISK_REVERSIBLE)
    assert bs["diagnostics"]["authorization_source"] == "task_scope"
    # TaskScope unconditionally revoked after completion.
    assert getattr(s, "_active_task_scope", None) is None
    assert len(st["scopes"]) == 1 and st["scopes"][0] is not None
    assert st["scopes"][0].is_active() is False
    assert st["scopes"][0].remaining_submits() == 0


# 4 & 5: Mixed Telugu-English queries and technical terms/punctuation preserved verbatim.
@pytest.mark.parametrize(
    ("utterance", "expected_query"),
    [
        ("YouTube lo Python నేర్చుకోవడం tutorials search cheyyi.", "Python నేర్చుకోవడం tutorials"),
        ("యూట్యూబ్‌లో తెలుగు tech news సెర్చ్ చేయి.", "తెలుగు tech news"),
        ("AI agents గురించి యూట్యూబ్‌లో వెతుకు.", "AI agents"),
        ("Search YouTube for Python 3.12, Node.js & C++ AI/ML.", "Python 3.12, Node.js & C++ AI/ML"),
        ("YouTube lo C# .NET 8 and React.js tutorials search cheyyi.", "C# .NET 8 and React.js tutorials"),
        ("Search for RAG v2.0 (LangGraph + FastAPI) on YouTube.", "RAG v2.0 (LangGraph + FastAPI)"),
    ],
)
def test_handle_turn_preserves_mixed_queries_and_technical_punctuation(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    utterance: str,
    expected_query: str,
) -> None:
    s, st = _make_harness(tmp_path)
    _install_exploding_llm(s, monkeypatch)

    out = asyncio.run(s.handle_turn(utterance))

    assert len(st["browser_search_calls"]) == 1
    assert st["browser_search_calls"][0]["query"] == expected_query
    assert out["browser_search"]["ok"] is True
    assert out["browser_search"]["results_verified"] is True
    nav_url = st["lines"][0].split('"')[1]
    assert parse_qs(urlsplit(nav_url).query) == {"search_query": [expected_query]}
    assert expected_query in out["reply"]
    assert len(st["lines"]) == 1
    assert st["scopes"][0].is_active() is False


# 6: Ordinary informational questions about YouTube must NEVER trigger browser execution.
@pytest.mark.parametrize(
    "question",
    [
        "What is YouTube?",
        "How do I search YouTube?",
        "Explain YouTube recommendations.",
        "Tell me about YouTube Premium.",
        "యూట్యూబ్ అంటే ఏంటి?",
        "యూట్యూబ్ గురించి చెప్పు.",
        "యూట్యూబ్‌లో ఎలా వెతకాలి?",
        "YouTube ante enti?",
        "YouTube gurinchi cheppu.",
        "YouTube lo search ela cheyyali?",
    ],
)
def test_handle_turn_informational_questions_never_trigger_browser(
    tmp_path: Any,
    question: str,
) -> None:
    s, st = _make_harness(tmp_path)

    class _StubResp:
        text = "Informational answer."
        script_hygiene = None
        error_code = ""

    class _FakeResponder:
        async def respond(self, *_args: Any, **_kwargs: Any) -> _StubResp:
            return _StubResp()

    s.responder = _FakeResponder()  # type: ignore[assignment]

    out = asyncio.run(s.handle_turn(question))

    assert out["decision"]["category"] == "conversation"
    assert st["browser_search_calls"] == []
    assert st["lines"] == []
    assert st["start_calls"] == []
    assert "browser_search" not in out


# 7: Ambiguous search requests ask clarification in reply_lang with zero browser calls.
@pytest.mark.parametrize(
    ("utterance", "target_app", "pref_lang", "expected_reason", "expected_lang"),
    [
        ("Search YouTube.", "Brave Browser", "en", "youtube_search_missing_query", "en"),
        ("YouTube lo search cheyyi.", "Brave Browser", "mixed", "youtube_search_missing_query", "mixed"),
        ("యూట్యూబ్‌లో వెతుకు.", "Brave Browser", "te", "youtube_search_missing_query", "te"),
        ("Search YouTube for it.", "Brave Browser", "en", "youtube_search_vague_query", "en"),
        ("Search YouTube for AI agents in Opera.", "Brave Browser", "en", "youtube_search_unsupported_browser", "en"),
        ("Search YouTube for AI agents in Chrome.", "Brave Browser", "en", "youtube_search_conflicting_browser", "en"),
        ("Search YouTube for AI agents.", None, "en", "youtube_search_missing_browser_target", "en"),
    ],
)
def test_handle_turn_ambiguous_requests_clarify_in_reply_lang(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    utterance: str,
    target_app: str | None,
    pref_lang: str,
    expected_reason: str,
    expected_lang: str,
) -> None:
    s, st = _make_harness(tmp_path, target_app=target_app, preferred_reply_language=pref_lang)
    _install_exploding_llm(s, monkeypatch)

    out = asyncio.run(s.handle_turn(utterance))

    assert out["decision"]["category"] == "clarification_required"
    assert out["decision"]["routing_reason"] == expected_reason
    assert out["reply_language"] == expected_lang
    assert out["reply"].strip() != ""
    assert st["browser_search_calls"] == []
    assert st["lines"] == []
    assert st["start_calls"] == []
    assert "browser_search" not in out


# 8: Sensitive queries are rejected from automatic Tier 1 authorization (no silent execution).
@pytest.mark.parametrize(
    "utterance",
    [
        "Search YouTube for alice@example.com.",
        "Search YouTube for my password 12345.",
        "YouTube lo OTP 994422 search cheyyi.",
    ],
)
def test_handle_turn_sensitive_queries_refuse_auto_tier1(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    utterance: str,
) -> None:
    s, st = _make_harness(tmp_path, confirmations=False)
    _install_exploding_llm(s, monkeypatch)

    out = asyncio.run(s.handle_turn(utterance))

    # Reached Session.browser_search() once, created NO TaskScope, escalated to mandatory confirm.
    assert len(st["browser_search_calls"]) == 1
    assert len(st["confirm_requests"]) >= 1
    assert st["lines"] == []
    assert out["browser_search"]["ok"] is False
    assert "results_verified" not in out["browser_search"] or out["browser_search"]["results_verified"] is False
    assert "Searched YouTube for" not in out["reply"]
    assert getattr(s, "_active_task_scope", None) is None


# 9 & 11: Navigation failure and off-origin redirect return honest failure and revoke TaskScope.
@pytest.mark.parametrize("wire_mode", ["fail", "redirect"])
def test_handle_turn_navigation_failure_honest_and_revokes_scope(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    wire_mode: str,
) -> None:
    s, st = _make_harness(tmp_path, wire_mode=wire_mode, preferred_reply_language="en")
    _install_exploding_llm(s, monkeypatch)

    out = asyncio.run(s.handle_turn("Search YouTube for AI agent automation tutorials."))

    assert len(st["browser_search_calls"]) == 1
    assert len(st["lines"]) == 1
    bs = out["browser_search"]
    assert bs["ok"] is False
    assert "Searched YouTube for" not in out["reply"]
    if wire_mode == "redirect":
        assert bs["error_code"] == "nav_redirect_rejected"
        assert "redirected outside YouTube" in out["reply"]
        assert "nav_redirect_rejected" not in out["reply"]
    else:
        assert "could not complete or verify" in out["reply"]
    assert getattr(s, "_active_task_scope", None) is None
    assert len(st["scopes"]) == 1 and st["scopes"][0] is not None
    assert st["scopes"][0].is_active() is False


# 14: Status questions and ongoing tasks remain unaffected (never cancel or block active tasks).
@pytest.mark.parametrize(
    "status_query",
    [
        "What is the status of my YouTube search?",
        "YouTube search progress enti?",
        "యూట్యూబ్ సెర్చ్ స్టేటస్ ఏంటి?",
    ],
)
def test_handle_turn_status_question_keeps_ongoing_task_intact(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    status_query: str,
) -> None:
    s, st = _make_harness(tmp_path)
    _install_exploding_llm(s, monkeypatch)
    active = s.tasks.add("Research AI frameworks", activate=True)

    out = asyncio.run(s.handle_turn(status_query))

    assert out["decision"]["category"] == "task_control"
    assert st["browser_search_calls"] == []
    assert st["lines"] == []
    assert st["start_calls"] == []
    reloaded = s.tasks.get(active.id)
    assert reloaded is not None and reloaded.status != "cancelled"


def test_handle_turn_busy_session_does_not_cancel_active_task(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s, st = _make_harness(tmp_path, preferred_reply_language="en")
    _install_exploding_llm(s, monkeypatch)
    active = s.tasks.add("Ongoing task", activate=True)

    async def _run_while_busy() -> dict[str, Any]:
        blocker = asyncio.create_task(asyncio.sleep(5.0))
        s.job = blocker
        try:
            return await s.handle_turn("Search YouTube for AI agent automation tutorials.")
        finally:
            blocker.cancel()
            with pytest.MonkeyPatch.context():
                try:
                    await blocker
                except asyncio.CancelledError:
                    pass
            s.job = None

    out = asyncio.run(_run_while_busy())

    assert len(st["browser_search_calls"]) == 1
    assert out["browser_search"]["ok"] is False
    assert out["browser_search"]["error_code"] == "session_busy"
    assert "Another task is currently running" in out["reply"]
    assert st["lines"] == []
    reloaded = s.tasks.get(active.id)
    assert reloaded is not None and reloaded.status != "cancelled"


def test_handle_turn_voice_only_refuses_and_no_runner_falls_through(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s_vo, st_vo = _make_harness(tmp_path)
    _install_exploding_llm(s_vo, monkeypatch)
    object.__setattr__(s_vo.cfg, "voice_only", True)
    out_vo = asyncio.run(s_vo.handle_turn("Search YouTube for AI agent automation tutorials."))
    assert st_vo["browser_search_calls"] == []
    assert st_vo["lines"] == []
    assert out_vo["reply"].strip() != ""

    # Without an attached browser runner, handle_turn() preserves existing Session.start() behavior.
    s_no, st_no = _make_harness(tmp_path, attach_runner=False)
    _install_exploding_llm(s_no, monkeypatch)
    out_no = asyncio.run(s_no.handle_turn("Search YouTube for AI agent automation tutorials."))
    assert st_no["browser_search_calls"] == []
    assert len(st_no["start_calls"]) == 1
    assert out_no["task"] is not None
