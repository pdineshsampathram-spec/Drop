"""Offline P0.1.21A regression tests: direct search fresh-content verification contract.

Covers all 7 required scenarios:
1. Frame advances, unchanged heartbeat arrives, old page already has nonzero results -> MUST FAIL.
2. Frame advances without a full table replacement -> MUST FAIL.
3. Fresh full table arrives (`content_gen > pre`, `content_seq > pre`, paired frame) with exact query & results -> PASS.
4. URL changes (via separate mock meta or stale table) while AX content remains stale -> MUST FAIL.
5. Fresh full table arrives with zero genuine result elements -> MUST FAIL.
6. Wrong query, unexpected redirect, cancellation, and timeout -> MUST FAIL.
7. Valid execution consumes exactly one authorized navigation action (`remaining_submits() == 0`, scope revoked).
"""

from __future__ import annotations

import asyncio
from typing import Any

import brain_host
import pytest

from freefall.automation.tools import AppIdentity, MockAppBackend, MockWindowAXBackend, WindowInfo
from freefall.config import Config, load_drop_config
from freefall.elements import parse_table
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


def _table(
    table_id: str, seq: int, *, url: str, with_results: bool = True, width: int = 1200, height: int = 796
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
            "value": _QUERY,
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
    return {"table": table_id, "frame_seq": seq, "frame": [width, height], "elements": els}


def _push_full(sess: Session, payload: dict[str, Any]) -> None:
    seq = int(payload["frame_seq"])
    w, h = payload["frame"]
    sess.ring.push(Frame(b"jpeg", w, h, 1.0 + seq * 0.01, seq=seq, meta={"display": 1}), seq=seq)
    sess.elements.receive(payload)


def _make_session(
    tmp_path: Any, on_request: Any, *, initial_table: dict[str, Any], settle_timeout_s: float = 0.25
) -> Session:
    s = Session(_cfg(tmp_path), ws=_MockWS())
    s.confirmations = True
    asyncio.run(
        s.create(
            {"modes": ["dry-run", "background"], "mode": "background", "capture": "app", "target_app": "Brave Browser"}
        )
    )
    s.attach_browser_runner(
        enabled=True,
        enable_native_discovery=False,
        app_backend=MockAppBackend([_brave_app()]),
        window_backend=MockWindowAXBackend([_brave_win()]),
        settle_timeout_s=settle_timeout_s,
    )
    _push_full(s, initial_table)
    s.request = on_request  # type: ignore[method-assign]
    return s


# 1. Frame advances, unchanged heartbeat arrives, old page already has nonzero results -> MUST FAIL.
def test_1_unchanged_heartbeat_with_old_results_must_fail(tmp_path: Any) -> None:
    s_ref: dict[str, Session] = {}

    async def _on_req(_k: str, _kind: str, _t: float, **_data: Any) -> Any:
        s = s_ref["s"]
        s.ring.push(Frame(b"jpeg", 1200, 796, 2.0, seq=11, meta={"display": 1}), seq=11)
        s.elements.receive({"unchanged": True, "table": "t10", "frame_seq": 11, "frame": [1200, 796]})
        return {"ok": True, "at": 2.0, "observed": {"open": "url"}}

    s = _make_session(tmp_path, _on_req, initial_table=_table("t10", 10, url=_EXPECTED_URL, with_results=True))
    s_ref["s"] = s
    gen_before = s.elements.content_gen
    cseq_before = s.elements.content_seq
    res = asyncio.run(s.call("browser_search", query=_QUERY, bundle_id=_BRAVE, session_id=s.id))
    assert res["ok"] is False
    assert res["error_code"] == "search_verification_timeout"
    assert s.elements.content_gen == gen_before
    assert s.elements.content_seq == cseq_before == 10
    assert s.elements.latest is not None and s.elements.latest.frame_seq == 11


# 2. Frame advances without any full table replacement -> MUST FAIL.
def test_2_frame_advances_without_table_replacement_must_fail(tmp_path: Any) -> None:
    s_ref: dict[str, Session] = {}

    async def _on_req(_k: str, _kind: str, _t: float, **_data: Any) -> Any:
        s_ref["s"].ring.push(Frame(b"jpeg", 1200, 796, 2.0, seq=11, meta={"display": 1}), seq=11)
        return {"ok": True, "at": 2.0, "observed": {"open": "url"}}

    s = _make_session(tmp_path, _on_req, initial_table=_table("t10", 10, url=_EXPECTED_URL, with_results=True))
    s_ref["s"] = s
    res = asyncio.run(s.call("browser_search", query=_QUERY, bundle_id=_BRAVE, session_id=s.id))
    assert res["ok"] is False
    assert res["error_code"] == "search_verification_timeout"


# 3 & 7. Fresh full table with paired frame, exact query & results -> PASS; consumes exactly 1 nav action.
def test_3_7_fresh_full_table_passes_and_consumes_single_action(tmp_path: Any) -> None:
    s_ref: dict[str, Session] = {}
    scopes: list[Any] = []
    lines: list[str] = []

    async def _on_req(_k: str, _kind: str, _t: float, **data: Any) -> Any:
        s = s_ref["s"]
        scopes.append(getattr(s, "_active_task_scope", None))
        lines.append(str(data["cmds"][0]["line"]))
        _push_full(s, _table("t11", 11, url=_EXPECTED_URL, with_results=True))
        return {"ok": True, "at": 2.0, "observed": {"open": "url"}}

    s = _make_session(
        tmp_path, _on_req, initial_table=_table("t10", 10, url="https://www.youtube.com/", with_results=False)
    )
    s_ref["s"] = s
    res = asyncio.run(s.call("browser_search", query=_QUERY, bundle_id=_BRAVE, session_id=s.id))
    assert res["ok"] is True, res
    diag = res["diagnostics"]
    assert diag["pre_nav_content_seq"] == 10
    assert diag["pre_nav_content_gen"] == 1
    assert diag["post_nav_content_seq"] == 11
    assert diag["post_nav_content_gen"] == 2
    assert diag["post_nav_content_gen"] > diag["pre_nav_content_gen"]
    assert diag["post_nav_content_seq"] > diag["pre_nav_content_seq"]
    assert diag["result_element_count"] == 2
    assert diag["query_typed_count"] == 0
    assert diag["submit_press_count"] == 0
    assert lines == [f'open "{_EXPECTED_URL}"']
    assert scopes[0] is not None and scopes[0].remaining_submits() == 0 and scopes[0].is_active() is False


# 4. Separate meta URL changes while AX content remains stale (no replacement) -> MUST FAIL.
def test_4_meta_url_changes_while_ax_stale_must_fail(tmp_path: Any) -> None:
    s_ref: dict[str, Session] = {}

    async def _on_req(_k: str, _kind: str, _t: float, **_data: Any) -> Any:
        s_ref["s"].ring.push(Frame(b"jpeg", 1200, 796, 2.0, seq=11, meta={"display": 1}), seq=11)
        s_ref["s"].elements.receive({"unchanged": True, "table": "t10", "frame_seq": 11, "frame": [1200, 796]})
        return {"ok": True, "at": 2.0, "observed": {"open": "url", "url": _EXPECTED_URL}}

    s = _make_session(
        tmp_path, _on_req, initial_table=_table("t10", 10, url="https://www.youtube.com/", with_results=True)
    )
    s_ref["s"] = s
    res = asyncio.run(s.call("browser_search", query=_QUERY, bundle_id=_BRAVE, session_id=s.id))
    assert res["ok"] is False
    assert res["error_code"] == "search_verification_timeout"


# 4b. Fresh full table whose frame dimensions mismatch newest frame -> MUST FAIL.
def test_4b_fresh_table_with_unpaired_frame_dimensions_must_fail(tmp_path: Any) -> None:
    s_ref: dict[str, Session] = {}

    async def _on_req(_k: str, _kind: str, _t: float, **_data: Any) -> Any:
        s = s_ref["s"]
        s.ring.push(Frame(b"jpeg", 800, 600, 2.0, seq=11, meta={"display": 1}), seq=11)
        s.elements.put(parse_table(_table("t11", 11, url=_EXPECTED_URL, with_results=True, width=1200, height=796)))
        return {"ok": True, "at": 2.0, "observed": {"open": "url"}}

    s = _make_session(
        tmp_path, _on_req, initial_table=_table("t10", 10, url="https://www.youtube.com/", with_results=False)
    )
    s_ref["s"] = s
    res = asyncio.run(s.call("browser_search", query=_QUERY, bundle_id=_BRAVE, session_id=s.id))
    assert res["ok"] is False
    assert res["error_code"] == "search_verification_timeout"


# 5. Fresh full table has zero genuine result elements -> MUST FAIL.
def test_5_fresh_table_zero_results_must_fail(tmp_path: Any) -> None:
    s_ref: dict[str, Session] = {}

    async def _on_req(_k: str, _kind: str, _t: float, **_data: Any) -> Any:
        _push_full(s_ref["s"], _table("t11", 11, url=_EXPECTED_URL, with_results=False))
        return {"ok": True, "at": 2.0, "observed": {"open": "url"}}

    s = _make_session(
        tmp_path, _on_req, initial_table=_table("t10", 10, url="https://www.youtube.com/", with_results=False)
    )
    s_ref["s"] = s
    res = asyncio.run(s.call("browser_search", query=_QUERY, bundle_id=_BRAVE, session_id=s.id))
    assert res["ok"] is False
    assert res["error_code"] == "search_verification_timeout"


# 6. Wrong query, unexpected redirect, cancellation, and timeout -> MUST FAIL.
def test_6_wrong_query_redirect_cancel_timeout_must_fail(tmp_path: Any) -> None:
    # Wrong query
    s_ref1: dict[str, Session] = {}

    async def _wrong_q(_k: str, _kind: str, _t: float, **_data: Any) -> Any:
        _push_full(
            s_ref1["s"],
            _table("t11", 11, url="https://www.youtube.com/results?search_query=wrong+topic", with_results=True),
        )
        return {"ok": True, "at": 2.0, "observed": {"open": "url"}}

    s1 = _make_session(
        tmp_path, _wrong_q, initial_table=_table("t10", 10, url="https://www.youtube.com/", with_results=False)
    )
    s_ref1["s"] = s1
    r1 = asyncio.run(s1.call("browser_search", query=_QUERY, bundle_id=_BRAVE, session_id=s1.id))
    assert r1["ok"] is False and r1["error_code"] == "postcondition_query_mismatch"

    # Unexpected redirect
    s_ref2: dict[str, Session] = {}

    async def _redir(_k: str, _kind: str, _t: float, **_data: Any) -> Any:
        _push_full(
            s_ref2["s"],
            _table(
                "t11",
                11,
                url="https://evil.example/results?search_query=AI+agent+automation+tutorials",
                with_results=True,
            ),
        )
        return {"ok": True, "at": 2.0, "observed": {"open": "url"}}

    s2 = _make_session(
        tmp_path, _redir, initial_table=_table("t10", 10, url="https://www.youtube.com/", with_results=False)
    )
    s_ref2["s"] = s2
    r2 = asyncio.run(s2.call("browser_search", query=_QUERY, bundle_id=_BRAVE, session_id=s2.id))
    assert r2["ok"] is False and r2["error_code"] == "nav_redirect_rejected"

    # Timeout
    async def _hang(_k: str, _kind: str, _t: float, **_data: Any) -> Any:
        await asyncio.sleep(3.0)
        return {"ok": True}

    s3 = _make_session(
        tmp_path, _hang, initial_table=_table("t10", 10, url="https://www.youtube.com/", with_results=False)
    )
    r3 = asyncio.run(s3.call("browser_search", query=_QUERY, bundle_id=_BRAVE, session_id=s3.id, timeout_s=0.08))
    assert r3["ok"] is False and r3["error_code"] == "timeout"

    # Cancellation
    s4 = _make_session(
        tmp_path, _hang, initial_table=_table("t10", 10, url="https://www.youtube.com/", with_results=False)
    )

    async def _run_cancel() -> dict[str, Any]:
        t = asyncio.create_task(
            s4.call("browser_search", query=_QUERY, bundle_id=_BRAVE, session_id=s4.id, timeout_s=5.0)
        )
        await asyncio.sleep(0.05)
        await s4.stop(notify=False)
        return await t

    r4 = asyncio.run(_run_cancel())
    assert r4["ok"] is False and r4["error_code"] == "cancelled"
