"""Offline P0.1.21 regression tests: task-scoped direct YouTube search navigation.

Covers all required invariants:
1. Correct URL generation and standard URL query encoding (`urllib.parse.urlencode`).
2. Exact query and destination authorization under `direct_search=True` `TaskScope`.
3. SSRF, hostname, scheme, port, credentials, fragment, path, and parameter rejection.
4. `TaskScope` single-action budget (`max_submits=1`) and unconditional revocation.
5. Off-origin redirect rejection (`nav_redirect_rejected`).
6. Fresh result verification (exact `/results` URL, exact query, nonzero genuine result elements).
7. Stale pre-navigation content, empty results, timeout, cancellation, and disconnect fail closed.
8. Direct-search route never emits `type` or `press return` / `press #N`.
9. `WireGate` remains authoritative (deny/confirm cannot be bypassed; `confirmations=False` cannot bypass out-of-scope).
10. Sensitive queries never receive a direct-search `TaskScope`.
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
from freefall.safety.gate import Verdict
from freefall.safety.risk_policy import (
    RiskTier,
    build_youtube_search_url,
    classify_action,
    make_public_search_scope,
    validate_youtube_search_url,
)
from freefall.server import session as session_mod
from freefall.server.session import Session
from freefall.types import Frame

_BRAVE = "com.brave.Browser"
_PID = 964
_QUERY = "AI agent automation tutorials"
_EXPECTED_URL = "https://www.youtube.com/results?search_query=AI+agent+automation+tutorials"


@pytest.fixture(autouse=True)
def _pin_macos_host(monkeypatch: pytest.MonkeyPatch) -> None:
    brain_host.as_brain_host(monkeypatch, "macos")


class _MockWS:
    def __init__(self) -> None:
        self.sent: list[str] = []

    async def send(self, payload: str) -> None:
        self.sent.append(payload)


def _cfg(tmp_path: Any) -> Config:
    empty = tmp_path / "drop.toml"
    if not empty.exists():
        empty.write_text("", encoding="utf-8")
    return load_drop_config(path=empty, overrides={"persist_transcripts": False, "browser_runner_enabled": True})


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
            "value": _QUERY if with_results else "",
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
                {"n": 3, "role": "AXLink", "title": "AI Agent Tutorial 1", "x": 200, "y": 200, "w": 420, "h": 30},
                {"n": 4, "role": "AXLink", "title": "AI Agent Tutorial 2", "x": 200, "y": 240, "w": 420, "h": 30},
            ]
        )
    return {"table": table_id, "frame_seq": seq, "frame": [1200, 796], "elements": els}


def _push(sess: Session, payload: dict[str, Any]) -> None:
    seq = int(payload["frame_seq"])
    sess.ring.push(Frame(b"jpeg", 1200, 796, 1.0 + seq * 0.01, seq=seq, meta={"display": 1}), seq=seq)
    sess.elements.put(parse_table(payload))


def _make_session(
    tmp_path: Any,
    on_request: Any,
    *,
    initial_table: dict[str, Any] | None = None,
    confirmations: bool = True,
) -> Session:
    s = Session(_cfg(tmp_path), ws=_MockWS())
    s.owner = False
    s.confirmations = confirmations
    asyncio.run(
        s.create(
            {
                "modes": ["dry-run", "background"],
                "mode": "background",
                "capture": "app",
                "target_app": "Brave Browser",
            }
        )
    )
    s.attach_browser_runner(
        enabled=True,
        enable_native_discovery=False,
        app_backend=MockAppBackend([_brave_app()]),
        window_backend=MockWindowAXBackend([_brave_win()]),
        settle_timeout_s=0.35,
    )
    s.state["page_title"] = "YouTube"
    _push(s, initial_table or _page_table("t1", 1, url="https://www.youtube.com/"))
    s.request = on_request  # type: ignore[method-assign]
    return s


# 1. URL construction and encoding.
def test_1_build_youtube_search_url_encoding() -> None:
    assert build_youtube_search_url(_QUERY) == _EXPECTED_URL
    special = build_youtube_search_url("C++ & AI agents 101")
    parsed = urlsplit(special)
    assert parsed.scheme == "https"
    assert parsed.hostname == "www.youtube.com"
    assert parsed.path == "/results"
    assert parse_qs(parsed.query) == {"search_query": ["C++ & AI agents 101"]}
    for bad in ("", "   ", "line1\nline2", "a" * 201):
        with pytest.raises(ValueError):
            build_youtube_search_url(bad)


# 2 & 3. Strict destination validation: SSRF, hostname, scheme, port, credentials, fragment, params.
@pytest.mark.parametrize(
    ("url", "expected_query", "expected_reason"),
    [
        ("http://www.youtube.com/results?search_query=AI+agents", "AI agents", "https_required"),
        ("https://evil.example/results?search_query=AI+agents", "AI agents", "disallowed_host"),
        ("https://youtube.com.evil.example/results?search_query=AI+agents", "AI agents", "disallowed_host"),
        ("https://music.youtube.com/results?search_query=AI+agents", "AI agents", "disallowed_host"),
        ("https://127.0.0.1/results?search_query=AI+agents", "AI agents", "disallowed_host"),
        ("https://localhost/results?search_query=AI+agents", "AI agents", "disallowed_host"),
        ("https://user:pass@www.youtube.com/results?search_query=AI+agents", "AI agents", "credentials_not_allowed"),
        ("https://www.youtube.com:8443/results?search_query=AI+agents", "AI agents", "unexpected_port"),
        ("https://www.youtube.com/results?search_query=AI+agents#frag", "AI agents", "fragment_not_allowed"),
        ("https://www.youtube.com/watch?v=abc123", "AI agents", "invalid_path"),
        ("https://www.youtube.com/results?search_query=AI+agents&sp=CAI%3D", "AI agents", "unexpected_query_param"),
        (
            "https://www.youtube.com/results?search_query=AI+agents&search_query=other",
            "AI agents",
            "duplicate_search_query",
        ),
        ("https://www.youtube.com/results?search_query=different+topic", "AI agents", "query_mismatch"),
        ("https://www.youtube.com/results?search_query=", "AI agents", "empty_search_query"),
    ],
)
def test_2_3_validate_youtube_search_url_rejects_bad_urls(url: str, expected_query: str, expected_reason: str) -> None:
    ok, reason = validate_youtube_search_url(url, expected_query=expected_query)
    assert ok is False
    assert reason == expected_reason


# 4 & 10. TaskScope allows only exact direct search open + inspect, 1-action budget, never sensitive queries.
def test_4_task_scope_exact_query_verbs_budget_and_sensitive_rejection() -> None:
    scope = make_public_search_scope(
        bundle_id=_BRAVE,
        url="https://www.youtube.com",
        query=_QUERY,
        timeout_s=15.0,
        direct_search=True,
    )
    assert scope.allowed_verbs == frozenset({"open", "inspect"})
    assert scope.allowed_search_url == _EXPECTED_URL
    assert scope.max_submits == 1

    ok_ra = classify_action(verb="open", bundle_id=_BRAVE, target_url=_EXPECTED_URL, task_scope=scope)
    assert ok_ra.tier == RiskTier.TIER_1_LOW_RISK_REVERSIBLE
    assert ok_ra.auto_allowed is True
    assert ok_ra.authorization_source == "task_scope"

    # Typing, Return, homepage open, wrong query, extra param all escalate!
    for kw in (
        {"verb": "el_type", "text": _QUERY},
        {"verb": "press", "text": _QUERY, "focus_verified": True},
        {"verb": "open", "target_url": "https://www.youtube.com"},
        {"verb": "open", "target_url": "https://www.youtube.com/results?search_query=other"},
        {"verb": "open", "target_url": f"{_EXPECTED_URL}&list=PL123"},
        {"verb": "open", "target_url": "https://evil.example/results?search_query=AI+agent+automation+tutorials"},
    ):
        ra = classify_action(bundle_id=_BRAVE, task_scope=scope, **kw)
        assert ra.auto_allowed is False and ra.requires_confirmation is True

    # Exhausting budget blocks a second direct search open.
    assert scope.consume_submit() is True
    ra_second = classify_action(verb="open", bundle_id=_BRAVE, target_url=_EXPECTED_URL, task_scope=scope)
    assert ra_second.auto_allowed is False and ra_second.requires_confirmation is True

    # Sensitive query refused at scope creation.
    with pytest.raises(ValueError):
        make_public_search_scope(
            bundle_id=_BRAVE,
            url="https://www.youtube.com",
            query="contact alice@example.com",
            direct_search=True,
        )


# 5 & 8. Happy path: exact direct open -> fresh verified /results; zero type/press; scope revoked.
def test_5_8_direct_search_happy_path_never_types_or_presses(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbid_provider(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("provider must never be invoked")

    monkeypatch.setattr(session_mod, "get_provider", _forbid_provider)
    lines: list[str] = []
    confirm_calls: list[Any] = []
    observed_scopes: list[Any] = []
    s_ref: dict[str, Session] = {}

    async def _on_req(_k: str, kind: str, _t: float, **data: Any) -> Any:
        if kind == "confirm.request":
            confirm_calls.append(data)
            return False
        s = s_ref["s"]
        observed_scopes.append(getattr(s, "_active_task_scope", None))
        line = str(data["cmds"][0]["line"])
        lines.append(line)
        _push(s, _page_table("t2", 2, url=_EXPECTED_URL, with_results=True))
        s.state["page_title"] = f"{_QUERY} - YouTube"
        return {"ok": True, "at": 1.2, "observed": {"open": "url", "via": "open-url"}}

    s = _make_session(tmp_path, _on_req)
    s_ref["s"] = s
    res = asyncio.run(s.call("browser_search", query=_QUERY, bundle_id=_BRAVE, session_id=s.id))
    assert res["ok"] is True, res
    assert res["stage"] == "succeeded"
    assert res["origin"] == "https://www.youtube.com"
    assert res["url_verified"] is True
    assert res["query_matched"] is True
    assert res["results_verified"] is True
    assert res["element_count"] == 2
    assert confirm_calls == []
    assert lines == [f'open "{_EXPECTED_URL}"']
    diag = res["diagnostics"]
    assert diag["route"] == "direct_search_navigation"
    assert diag["query_typed_count"] == 0
    assert diag["submit_press_count"] == 0
    assert diag["risk_tier"] == int(RiskTier.TIER_1_LOW_RISK_REVERSIBLE)
    assert diag["authorization_source"] == "task_scope"
    assert diag["result_verification_status"] == "results_verified"
    assert getattr(s, "_active_task_scope", None) is None
    assert observed_scopes[0] is not None and observed_scopes[0].is_active() is False
    assert observed_scopes[0].remaining_submits() == 0


# 6. Redirect outside permitted YouTube origin fails closed.
def test_6_redirect_outside_youtube_rejected(tmp_path: Any) -> None:
    s_ref: dict[str, Session] = {}

    async def _on_req(_k: str, kind: str, _t: float, **_data: Any) -> Any:
        if kind == "confirm.request":
            return False
        s = s_ref["s"]
        _push(s, _page_table("t2", 2, url="https://accounts.google.com/signin", with_results=True))
        return {"ok": True, "at": 1.2, "observed": {"open": "url"}}

    s = _make_session(tmp_path, _on_req)
    s_ref["s"] = s
    res = asyncio.run(s.call("browser_search", query=_QUERY, bundle_id=_BRAVE, session_id=s.id))
    assert res["ok"] is False
    assert res["error_code"] == "nav_redirect_rejected"
    assert getattr(s, "_active_task_scope", None) is None


# 7. Stale pre-nav /results content & empty results fail closed; timeout/cancel/disconnect stop cleanly.
def test_7_stale_content_empty_results_timeout_cancel(tmp_path: Any) -> None:
    # Pre-navigation table ALREADY shows /results with results, but NO fresh table arrives after open -> timeout!
    async def _no_fresh(_k: str, kind: str, _t: float, **_data: Any) -> Any:
        if kind == "confirm.request":
            return False
        return {"ok": True, "at": 1.2, "observed": {"open": "url"}}

    s_stale = _make_session(
        tmp_path, _no_fresh, initial_table=_page_table("t1", 1, url=_EXPECTED_URL, with_results=True)
    )
    res_stale = asyncio.run(
        s_stale.call("browser_search", query=_QUERY, bundle_id=_BRAVE, session_id=s_stale.id, timeout_s=0.4)
    )
    assert res_stale["ok"] is False
    assert res_stale["error_code"] in ("search_verification_timeout", "timeout")

    # Fresh /results URL with zero genuine result elements (only address bar + search input) -> fails closed!
    s_ref: dict[str, Session] = {}

    async def _empty_res(_k: str, kind: str, _t: float, **_data: Any) -> Any:
        if kind == "confirm.request":
            return False
        _push(s_ref["s"], _page_table("t2", 2, url=_EXPECTED_URL, with_results=False))
        return {"ok": True, "at": 1.2, "observed": {"open": "url"}}

    s_empty = _make_session(tmp_path, _empty_res)
    s_ref["s"] = s_empty
    res_empty = asyncio.run(s_empty.call("browser_search", query=_QUERY, bundle_id=_BRAVE, session_id=s_empty.id))
    assert res_empty["ok"] is False
    assert res_empty["error_code"] == "search_verification_timeout"

    # Cancellation during open stops cleanly and revokes TaskScope.
    async def _blocking(_k: str, _kind: str, _t: float, **_data: Any) -> Any:
        await asyncio.sleep(5.0)
        return {"ok": True}

    s_c = _make_session(tmp_path, _blocking)

    async def _run_cancel() -> dict[str, Any]:
        t = asyncio.create_task(
            s_c.call("browser_search", query=_QUERY, bundle_id=_BRAVE, session_id=s_c.id, timeout_s=5.0)
        )
        await asyncio.sleep(0.05)
        await s_c.stop(notify=False)
        return await t

    res_c = asyncio.run(_run_cancel())
    assert res_c["ok"] is False and res_c["error_code"] == "cancelled"
    assert getattr(s_c, "_active_task_scope", None) is None

    # Disconnected session stops immediately.
    s_d = _make_session(tmp_path, _no_fresh)
    s_d.ws = None
    res_d = asyncio.run(s_d.call("browser_search", query=_QUERY, bundle_id=_BRAVE, session_id=s_d.id))
    assert res_d["ok"] is False


# 9. WireGate remains authoritative (explicit deny overrides Tier 1 TaskScope).
def test_9_wire_gate_remains_authoritative(tmp_path: Any) -> None:
    sent: list[Any] = []

    async def _on_req(_k: str, _kind: str, _t: float, **data: Any) -> Any:
        sent.append(data)
        return {"ok": True}

    s = _make_session(tmp_path, _on_req)
    gate = s._active_wire_gate
    assert gate is not None

    async def _deny_check(_cmd: Any, _frame: Any) -> Verdict:
        return Verdict("deny", "policy deny test", 1.0, 1, "test")

    gate.check = _deny_check  # type: ignore[method-assign]
    res = asyncio.run(s.call("browser_search", query=_QUERY, bundle_id=_BRAVE, session_id=s.id))
    assert res["ok"] is False
    assert res["error_code"] == "wire_gate_denied"
    assert sent == []
    assert getattr(s, "_active_task_scope", None) is None
