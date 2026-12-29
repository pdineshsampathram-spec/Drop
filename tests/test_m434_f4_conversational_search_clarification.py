"""Offline regression tests for DROP M4.3.4-F4: conversational search context & clarification recovery.

Covers Sections A–H using isolated temporary SQLite databases, mocked browser/AX/window
backends, and fake wire results. Zero real OS, browser, mic, or external API calls.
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

from freefall.automation.contracts import AuthorizationContext, CancellationToken
from freefall.automation.tools import AppIdentity, MockAppBackend, MockWindowAXBackend, WindowInfo
from freefall.automation.tools.browser import execute_direct_youtube_search_slice
from freefall.automation.voice_map import (
    PendingClarification,
    parse_followup_intent,
    parse_search_clarification_answer,
    parse_youtube_search_request,
)
from freefall.config import Config, load_drop_config
from freefall.elements import parse_table
from freefall.server.dispatch import MissingKey
from freefall.server.session import Session
from freefall.tasks import TaskStore
from freefall.types import Frame

_BRAVE = "com.brave.Browser"
_BRAVE_LOW = "com.brave.browser"
_CHROME = "com.google.Chrome"
_CHROME_LOW = "com.google.chrome"
_PID_BRAVE = 762
_PID_CHROME = 812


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


def _valid_lvr(target_app: str = _BRAVE_LOW, *, query: str = "LangChain tutorials") -> dict[str, Any]:
    return {
        "kind": "youtube_results",
        "target_app": target_app,
        "site": "www.youtube.com",
        "query": query,
        "element_count": 6,
        "ok": True,
        "verified": True,
        "ts": time.time(),
    }


def _win(bundle_id: str, pid: int, name: str, cg_id: int) -> WindowInfo:
    return WindowInfo(
        f"{bundle_id}:{pid}:1",
        bundle_id,
        name,
        "YouTube",
        100,
        80,
        1200,
        796,
        ax_available=True,
        focused=True,
        minimized=False,
        pid=pid,
        ax_role="AXWindow",
        ax_subrole="AXStandardWindow",
        surface_category="standard_window",
        native_window_id=str(cg_id),
        cg_window_id=cg_id,
        identity_source="cg_window_id_correlated",
        identity_confidence="high",
        onscreen_state="onscreen",
        space_visibility="active_space",
    )


class _FakeWireState:
    def __init__(self, sess: Session, *, nav_host: str = "www.youtube.com", nav_scheme: str = "https") -> None:
        self.session = sess
        self.nav_host = nav_host
        self.nav_scheme = nav_scheme
        self.calls: list[dict[str, Any]] = []
        self.scopes_active: list[bool] = []
        self._seq = 1

    async def on_req(self, _key: str, kind: str, _timeout: float, **data: Any) -> Any:
        if kind == "confirm.request":
            return False
        line = str(data["cmds"][0]["line"]) if data.get("cmds") else ""
        nav_url = line.split('"')[1] if '"' in line else ""
        parsed = urlsplit(nav_url)
        q_vals = parse_qs(parsed.query).get("search_query", [""])
        q = q_vals[0] if q_vals else ""
        self.scopes_active.append(self.session._active_task_scope is not None)
        self.calls.append({"url": nav_url, "query": q, "bundle_id": str(data.get("bundle_id") or "")})
        self._seq += 1
        final_url = (
            f"{self.nav_scheme}://{self.nav_host}/results?{parsed.query}"
            if parsed.query
            else f"{self.nav_scheme}://{self.nav_host}/"
        )
        ok_results = self.nav_host in ("www.youtube.com", "youtube.com") and self.nav_scheme == "https"
        _push(self.session, _page_table(f"t{self._seq}", self._seq, url=final_url, query=q, with_results=ok_results))
        return {"ok": True, "at": 1.2, "observed": {"open": "url"}}


async def _make_session(
    tmp_path: Path,
    store: TaskStore,
    *,
    lang: str = "en",
    target_app: str | None = "Brave Browser",
    apps: list[AppIdentity] | None = None,
    wins: list[WindowInfo] | None = None,
    capture_mode: str = "app",
    conversation_id: str | None = None,
    nav_host: str = "www.youtube.com",
    nav_scheme: str = "https",
) -> tuple[Session, _FakeWireState]:
    ws = _MockWS()
    s = Session(_cfg(tmp_path, lang=lang), ws=ws, task_store=store)
    s.owner = False
    s.confirmations = True
    create_args: dict[str, Any] = {
        "modes": ["dry-run", "background"],
        "mode": "background",
        "capture": capture_mode,
    }
    if conversation_id:
        create_args["conversation_id"] = conversation_id
    if capture_mode == "app" and target_app is not None:
        create_args["target_app"] = target_app
    await s.create(create_args)
    _push(s, _page_table("t1", 1, url="https://www.youtube.com/"))
    eff_apps = (
        apps
        if apps is not None
        else [AppIdentity(_BRAVE, "Brave Browser", pid=_PID_BRAVE, running=True, active=True, activation_policy="regular")]
    )
    eff_wins = wins if wins is not None else [_win(_BRAVE, _PID_BRAVE, "Brave Browser", 61)]
    s.attach_browser_runner(
        enabled=True,
        enable_native_discovery=False,
        app_backend=MockAppBackend(eff_apps),
        window_backend=MockWindowAXBackend(eff_wins),
        settle_timeout_s=0.4,
        quiet_settle_s=0.02,
    )
    st = _FakeWireState(s, nav_host=nav_host, nav_scheme=nav_scheme)
    orig_bs = s.browser_search

    async def _spy_bs(*, query: Any, bundle_id: Any, session_id: Any = None, timeout_s: float = 30.0):
        idx_before = len(st.calls)
        res = await orig_bs(query=query, bundle_id=bundle_id, session_id=session_id, timeout_s=timeout_s)
        if len(st.calls) > idx_before:
            st.calls[-1]["bundle_id"] = str(bundle_id)
        return res

    s.browser_search = _spy_bs  # type: ignore[method-assign]
    s.request = st.on_req  # type: ignore[method-assign]
    return s, st


# --- Unit tests: Framing, slot extraction, browser/site separation ---


def test_turn2_now_can_you_search_parses_cleanly_without_question_confusion() -> None:
    fu = parse_followup_intent("Now can you search for AI automations tutorials?")
    assert fu is not None
    assert fu.kind == "search_new_topic"
    assert fu.query == "AI automations tutorials"
    assert parse_followup_intent("Now can you explain RAG?") is None
    assert parse_followup_intent("Now what is Python?") is None


@pytest.mark.parametrize(
    ("utterance", "exp_browser", "exp_site", "exp_same", "exp_rej", "exp_declined"),
    [
        ("Use Chrome.", _CHROME_LOW, "", False, False, False),
        ("Open YouTube in Chrome.", _CHROME_LOW, "youtube", False, False, False),
        ("In chrome open youtube and search.", _CHROME_LOW, "youtube", False, False, False),
        ("Use Brave instead.", _BRAVE_LOW, "", False, False, False),
        ("No, use Brave.", _BRAVE_LOW, "", False, False, False),
        ("YouTube.", "", "youtube", False, False, False),
        ("Search on YouTube.", "", "youtube", False, False, False),
        ("Use the same browser.", "", "", True, False, False),
        ("Chrome lo YouTube open chesi search chey.", _CHROME_LOW, "youtube", False, False, False),
        ("Brave use chey.", _BRAVE_LOW, "", False, False, False),
        ("YouTube lo search chey.", "", "youtube", False, False, False),
        ("Ade browser use chey.", "", "", True, False, False),
        ("Chrome vaddu, Brave use chey.", _BRAVE_LOW, "", False, True, False),
        ("No, cancel.", "", "", False, False, True),
        ("Google.", "", "unsupported:Google", False, False, False),
    ],
)
def test_clarification_answer_resolver_separates_browser_and_website(
    utterance: str,
    exp_browser: str,
    exp_site: str,
    exp_same: bool,
    exp_rej: bool,
    exp_declined: bool,
) -> None:
    slots = parse_search_clarification_answer(utterance)
    assert slots.browser_hint == exp_browser, utterance
    assert slots.website == exp_site, utterance
    assert slots.use_same_browser is exp_same, utterance
    assert slots.browser_rejected is exp_rej, utterance
    assert slots.declined is exp_declined, utterance
    assert slots.query == "" and slots.query_is_correction is False


def test_browser_and_site_only_phrases_never_become_search_queries() -> None:
    for s in (
        "In chrome open youtube and search.",
        "Chrome lo YouTube open chesi search chey.",
        "క్రోమ్ లో యూట్యూబ్ ఓపెన్ చేసి సెర్చ్ చెయ్",
        "chrome youtube search",
    ):
        assert parse_followup_intent(s) is None, s
    # Genuine topic containing "Chrome" MUST still be allowed.
    fu = parse_followup_intent("Now search for Chrome DevTools tutorials")
    assert fu is not None and fu.kind == "search_new_topic" and fu.query == "Chrome DevTools tutorials"


def test_explicit_query_correction_only_when_deliberate() -> None:
    corr = parse_search_clarification_answer("Actually search for Python 3.12 / Node.js tutorials.")
    assert corr.query_is_correction is True
    assert corr.query == "Python 3.12 / Node.js tutorials"
    assert parse_search_clarification_answer("Use Chrome.").query_is_correction is False


# --- Section A: Original request with valid verified memory skips unnecessary clarification ---


def test_a_now_can_you_search_reuses_verified_youtube_memory_without_clarification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("freefall.server.session.get_provider", lambda *_a, **_k: (_ for _ in ()).throw(MissingKey("gemini", "GEMINI_API_KEY")))

    async def go() -> None:
        store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)
        s, runner = await _make_session(tmp_path, store, lang="en")
        s._memory_state = {"last_verified_result": _valid_lvr(_BRAVE_LOW)}
        s._conversation_bound = True
        s._persist_memory_state()
        try:
            r = await s.handle_turn("Now can you search for AI automations tutorials?")
            assert r.get("pending_clarification") is not True
            assert len(runner.calls) == 1
            assert runner.calls[0]["query"] == "AI automations tutorials"
            assert runner.calls[0]["bundle_id"].lower() == _BRAVE_LOW
            assert runner.scopes_active == [True]
            assert s._active_task_scope is None
            assert r["browser_search"]["results_verified"] is True
        finally:
            await s.close()

    asyncio.run(go())
    err = capsys.readouterr().err
    assert "MissingKey" not in err
    assert "AI automations tutorials" not in err
    assert "search_kind=search_new_topic" in err
    assert "dispatches=1 verified=1" in err


# --- Section B & C: Exact reported round-trip & Chrome explicit-choice safety ---


def test_b_exact_round_trip_preserves_query_and_selects_chrome_when_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("freefall.server.session.get_provider", lambda *_a, **_k: (_ for _ in ()).throw(MissingKey("gemini", "GEMINI_API_KEY")))

    async def go() -> None:
        store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)
        apps = [
            AppIdentity(_BRAVE, "Brave Browser", pid=_PID_BRAVE, running=True, active=False, activation_policy="regular"),
            AppIdentity(_CHROME, "Google Chrome", pid=_PID_CHROME, running=True, active=True, activation_policy="regular"),
        ]
        wins = [_win(_BRAVE, _PID_BRAVE, "Brave Browser", 61), _win(_CHROME, _PID_CHROME, "Google Chrome", 77)]
        s, runner = await _make_session(
            tmp_path,
            store,
            lang="en",
            capture_mode="screen",
            target_app=None,
            apps=apps,
            wins=wins,
        )
        try:
            # Turn 1: No verified memory -> creates structured pending_search preserving query!
            r1 = await s.handle_turn("Now can you search for AI automations tutorials?")
            assert r1["pending_clarification"] is True
            assert s._pending_clarification is not None
            assert s._pending_clarification.kind == "search_destination"
            assert s._pending_clarification.query == "AI automations tutorials"
            assert s._pending_clarification.missing_fields == ("browser", "website")
            assert len(runner.calls) == 0

            # Turn 2: User clarifies browser + website -> NEVER turns "chrome lo youtube" into query!
            r2 = await s.handle_turn("In chrome open youtube and search.")
            assert r2["pending_clarification"] is False
            assert len(runner.calls) == 1
            assert runner.calls[0]["query"] == "AI automations tutorials"
            assert "chrome" not in runner.calls[0]["query"].lower()
            assert "youtube" not in runner.calls[0]["query"].lower()
            assert runner.calls[0]["bundle_id"].lower() == _CHROME_LOW
            assert runner.scopes_active == [True]
            assert r2["browser_search"]["results_verified"] is True
        finally:
            await s.close()

    asyncio.run(go())
    err = capsys.readouterr().err
    assert "MissingKey" not in err
    assert "AI automations tutorials" not in err
    assert "clarification_resolved=1" in err
    assert f"browser_resolved={_CHROME_LOW}" in err
    assert "site_resolved=www.youtube.com" in err
    assert "dispatches=1" in err


def test_b_c_brave_scoped_session_never_silently_substitutes_brave_for_chrome(tmp_path: Path) -> None:
    async def go() -> None:
        store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)
        s, runner = await _make_session(tmp_path, store, lang="mixed", target_app="Brave Browser")
        try:
            r1 = await s.handle_turn("Now can you search for AI automations tutorials?")
            assert r1["pending_clarification"] is True
            # Explicitly requesting Chrome in a Brave-scoped session must ask confirmation, NEVER substitute Brave!
            r2 = await s.handle_turn("In chrome open youtube and search.")
            assert r2["pending_clarification"] is True
            assert len(runner.calls) == 0
            assert "Brave Browser" in r2["reply"]
            assert s._pending_clarification is not None
            assert s._pending_clarification.query == "AI automations tutorials"
            assert s._pending_clarification.website == "youtube"
            # User changes mind: "Chrome vaddu, Brave use chey." -> executes with original query!
            r3 = await s.handle_turn("Chrome vaddu, Brave use chey.")
            assert r3["pending_clarification"] is False
            assert len(runner.calls) == 1
            assert runner.calls[0]["query"] == "AI automations tutorials"
            assert runner.calls[0]["bundle_id"].lower() == _BRAVE_LOW
        finally:
            await s.close()

    asyncio.run(go())


def test_c_chrome_requested_when_not_running_and_unsupported_browser(tmp_path: Path) -> None:
    async def go() -> None:
        store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)
        s, runner = await _make_session(
            tmp_path,
            store,
            lang="en",
            capture_mode="screen",
            target_app=None,
            apps=[AppIdentity(_BRAVE, "Brave Browser", pid=_PID_BRAVE, running=True, activation_policy="regular")],
            wins=[_win(_BRAVE, _PID_BRAVE, "Brave Browser", 61)],
        )
        try:
            await s.handle_turn("Now can you search for AI automations tutorials?")
            # Unsupported browser -> refuses and keeps query.
            r_unsup = await s.handle_turn("Open YouTube in Opera.")
            assert r_unsup["pending_clarification"] is True
            assert len(runner.calls) == 0
            assert s._pending_clarification is not None and s._pending_clarification.query == "AI automations tutorials"
            # Supported Chrome requested, but Chrome isn't running -> browser_not_found (NO fallback to Brave!).
            r_missing = await s.handle_turn("In chrome open youtube and search.")
            assert len(runner.calls) == 0
            assert r_missing["browser_search"]["error_code"] == "browser_not_found"
        finally:
            await s.close()

    asyncio.run(go())


# --- Section D, E, F: Partial answers, website override, reconnect, expiry, unrelated task ---


def test_d_f_partial_answer_reconnect_expiry_and_unrelated_escape(tmp_path: Path) -> None:
    async def go() -> None:
        store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)
        apps = [
            AppIdentity(_BRAVE, "Brave Browser", pid=_PID_BRAVE, running=True, activation_policy="regular"),
            AppIdentity(_CHROME, "Google Chrome", pid=_PID_CHROME, running=True, activation_policy="regular"),
        ]
        wins = [_win(_BRAVE, _PID_BRAVE, "Brave Browser", 61), _win(_CHROME, _PID_CHROME, "Google Chrome", 77)]
        s1, r1_run = await _make_session(tmp_path, store, lang="en", capture_mode="screen", target_app=None, apps=apps, wins=wins)
        task = store.add("Organize local notes", activate=True, session_id=s1.id, conversation_id=s1.conversation_id)
        s1.current = task.id
        s1._save_task_ckpt(task.id, {"current_stage": "draft", "completed_actions": [], "pending_actions": [], "next_safe_step": "wait"})
        ckpt_before = store.load_task_checkpoint(task.id)

        # Turn 1 creates pending search_destination missing both browser and website.
        out1 = await s1.handle_turn("Now can you search for AI automations tutorials?")
        assert out1["pending_clarification"] is True
        # Partial answer: website only -> asks ONLY browser, keeps query + website!
        out2 = await s1.handle_turn("YouTube.")
        assert out2["pending_clarification"] is True
        assert s1._pending_clarification is not None
        assert s1._pending_clarification.missing_fields == ("browser",)
        assert s1._pending_clarification.website == "youtube"
        assert s1._pending_clarification.query == "AI automations tutorials"
        assert len(r1_run.calls) == 0
        conv_id = s1.conversation_id
        await s1.close()

        # Reconnect into a brand new Session bound to the same conversation!
        s2, r2_run = await _make_session(
            tmp_path,
            store,
            lang="en",
            capture_mode="screen",
            target_app=None,
            apps=apps,
            wins=wins,
            conversation_id=conv_id,
        )
        assert s2._pending_clarification is not None
        assert s2._pending_clarification.query == "AI automations tutorials"
        assert s2._pending_clarification.website == "youtube"
        assert s2._pending_clarification.missing_fields == ("browser",)
        # Unrelated explicit YouTube search breaks out without inheriting old query!
        out_new = await s2.handle_turn("Search YouTube for Rust async in Chrome.")
        assert len(r2_run.calls) == 1
        assert r2_run.calls[0]["query"] == "Rust async"
        assert out_new["browser_search"]["results_verified"] is True
        assert s2._pending_clarification is None
        # s1.close() cancels s1's active task by M4.3.3 disconnect safety while preserving its checkpoint intact.
        assert store.get(task.id).status == "cancelled"
        assert store.load_task_checkpoint(task.id) == ckpt_before

        # Expired pending clarification must NOT execute!
        now_w = time.time()
        expired_pc = PendingClarification(
            kind="search_destination",
            session_id=s2.id,
            reply_lang="en",
            original_text="",
            query="Old topic",
            created_at=s2.clock.now() - 120.0,
            expires_at=s2.clock.now() - 60.0,
            attempts=1,
            website="youtube",
            site_host="www.youtube.com",
            missing_fields=("browser",),
        )
        assert PendingClarification.from_memory_dict(
            expired_pc.to_memory_dict(wall_now=now_w, mono_now=s2.clock.now()),
            session_id=s2.id,
            wall_now=now_w + 10.0,
            mono_now=s2.clock.now() + 10.0,
        ) is None
        # Corrupt persisted search_destination with empty query rejected!
        assert PendingClarification.from_memory_dict(
            {"kind": "search_destination", "query": "", "attempts": 1, "created_at": now_w, "expires_at": now_w + 30.0},
            session_id=s2.id,
            wall_now=now_w,
            mono_now=s2.clock.now(),
        ) is None
        await s2.close()

    asyncio.run(go())


def test_d_unsupported_website_and_explicit_override(tmp_path: Path) -> None:
    async def go() -> None:
        store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)
        s, runner = await _make_session(tmp_path, store, lang="en")
        try:
            await s.handle_turn("Now can you search for AI automations tutorials?")
            r_unsup = await s.handle_turn("Google.")
            assert r_unsup["pending_clarification"] is True
            assert len(runner.calls) == 0
            assert "YouTube" in r_unsup["reply"]
            assert parse_youtube_search_request("Search Google for Python docs.") is None
        finally:
            await s.close()

    asyncio.run(go())


# --- Section G: Redirect safety & host verification diagnostics ---


@pytest.mark.parametrize(
    ("nav_scheme", "nav_host", "expect_ok", "expect_cls", "expect_err"),
    [
        ("https", "www.youtube.com", True, "allowed_host", ""),
        ("https", "youtube.com", True, "allowed_host", ""),
        ("https", "evil.example.com", False, "external_redirect", "nav_redirect_rejected"),
        ("http", "www.youtube.com", False, "disallowed_scheme", "nav_redirect_rejected"),
    ],
)
def test_g_redirect_verification_keeps_allowlist_strict_and_logs_safe_host(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    nav_scheme: str,
    nav_host: str,
    expect_ok: bool,
    expect_cls: str,
    expect_err: str,
) -> None:
    async def go() -> None:
        from freefall.safety.risk_policy import make_public_search_scope

        store = TaskStore(tmp_path / "tasks.sqlite", persist_transcripts=False)
        s, _st = await _make_session(tmp_path, store, lang="en", nav_host=nav_host, nav_scheme=nav_scheme)
        s._active_task_scope = make_public_search_scope(
            bundle_id=_BRAVE,
            url="https://www.youtube.com",
            query="AI automations tutorials",
            timeout_s=30.0,
            direct_search=True,
        )
        res = await execute_direct_youtube_search_slice(
            s._browser_registry,
            query="AI automations tutorials",
            element_store=s.elements,
            auth=AuthorizationContext(mode="background", dry_run=False, permissions=frozenset({"accessibility"})),
            bundle_id=_BRAVE,
            cancel=CancellationToken(),
        )
        s._active_task_scope.revoke()
        s._active_task_scope = None
        assert res["ok"] is expect_ok
        diag = res["diagnostics"]
        assert diag["expected_host"] == "www.youtube.com"
        assert diag["final_host"] == nav_host
        assert diag["redirect_classification"] == expect_cls
        if not expect_ok:
            assert res["error_code"] == expect_err
        else:
            assert diag["verification_stage"] == "results_verified"
        await s.close()

    asyncio.run(go())
    out = capsys.readouterr().err
    assert "search_query=" not in out
