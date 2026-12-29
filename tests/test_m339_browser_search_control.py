"""Offline M3.3.9 tests: dedicated op=browser_search production control integration."""

from __future__ import annotations

import asyncio
from typing import Any

import brain_host
import pytest

from freefall.automation.tools import AppIdentity, MockAppBackend, MockWindowAXBackend, WindowInfo
from freefall.config import Config, load_drop_config
from freefall.elements import parse_table
from freefall.server import session as session_mod
from freefall.server.session import Session
from freefall.types import Frame

_BRAVE = "com.brave.Browser"
_CHROME = "com.google.chrome"
_PID = 847
_QUERY = "AI agent automation tutorials"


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
    return load_drop_config(path=empty, overrides={"persist_transcripts": False, **overrides})


def _brave_app(pid: int = _PID) -> AppIdentity:
    return AppIdentity(
        _BRAVE,
        "Brave Browser",
        pid=pid,
        running=True,
        active=True,
        activation_policy="regular",
    )


def _brave_win(pid: int = _PID) -> WindowInfo:
    return WindowInfo(
        f"{_BRAVE}:{pid}:2",
        _BRAVE,
        "Brave Browser",
        "YouTube",
        0,
        113,
        1470,
        843,
        pid=pid,
        ax_role="AXWindow",
        ax_subrole="AXStandardWindow",
        surface_category="standard_window",
        native_window_id="60",
        cg_window_id=60,
        identity_source="cg_window_id_correlated",
        identity_confidence="high",
    )


def _yt_table(
    *,
    table_id: str = "e1",
    frame_seq: int = 10,
    url: str = "https://www.youtube.com/",
    search_fields: int = 1,
    include_password: bool = False,
    secure_search: bool = False,
    include_search_button: bool = True,
    results: bool = False,
) -> dict[str, Any]:
    els: list[dict[str, Any]] = [
        {
            "n": 1,
            "role": "AXTextField",
            "title": "Address and search bar",
            "value": url,
            "x": 120,
            "y": 48,
            "w": 800,
            "h": 28,
        }
    ]
    n = 2
    for idx in range(search_fields):
        els.append(
            {
                "n": n,
                "role": "AXSecureTextField" if secure_search else "AXSearchField",
                "title": "Search" if search_fields == 1 else f"Search {idx + 1}",
                "placeholder": "Search",
                "value": "secret123" if secure_search else "",
                "x": 400 + idx * 10,
                "y": 90,
                "w": 360,
                "h": 34,
            }
        )
        n += 1
    if include_search_button:
        els.append({"n": n, "role": "AXButton", "title": "Search", "x": 770, "y": 90, "w": 60, "h": 34})
        n += 1
    if include_password:
        els.append(
            {
                "n": n,
                "role": "AXSecureTextField",
                "title": "Password",
                "value": "super-secret-value",
                "x": 100,
                "y": 200,
                "w": 220,
                "h": 28,
            }
        )
        n += 1
    if results:
        els.append(
            {
                "n": n,
                "role": "AXLink",
                "title": "AI Agent Automation Tutorial for Beginners",
                "x": 200,
                "y": 240,
                "w": 420,
                "h": 30,
            }
        )
    return {"table": table_id, "frame_seq": frame_seq, "frame": [1470, 843], "elements": els}


def _make_session(
    tmp_path: Any,
    *,
    mode: str = "background",
    target_app: str | None = "Brave Browser",
    capture_mode: str = "app",
    owner: bool = False,
    runner_enabled: bool = True,
    on_request: Any = None,
    push_frame: bool = True,
    frame_seq: int = 10,
    table_payload: dict[str, Any] | None = None,
    app_backend: Any = None,
    window_backend: Any = None,
    **cfg_overrides: Any,
) -> Session:
    s = Session(_cfg(tmp_path, browser_runner_enabled=runner_enabled, **cfg_overrides), ws=_MockWS())
    s.owner = owner
    modes = ["dry-run"] if mode == "dry-run" else ["dry-run", mode]
    data: dict[str, Any] = {
        "modes": modes,
        "mode": mode,
        "capture": capture_mode,
    }
    if target_app is not None:
        data["target_app"] = target_app
    asyncio.run(s.create(data))
    if runner_enabled:
        s.attach_browser_runner(
            enabled=True,
            enable_native_discovery=False,
            app_backend=app_backend if app_backend is not None else MockAppBackend([_brave_app()]),
            window_backend=window_backend if window_backend is not None else MockWindowAXBackend([_brave_win()]),
        )
    if on_request is not None:
        s.request = on_request  # type: ignore[method-assign]
    if push_frame:
        s.ring.push(Frame(b"jpeg", 1470, 843, 1.0, seq=frame_seq, meta={"display": 1}), seq=frame_seq)
    if table_payload is not None:
        s.elements.put(parse_table(table_payload))
    return s


def test_browser_search_happy_path_brave_no_gemini(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbid_provider(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("Gemini/provider must never be invoked by op=browser_search")

    monkeypatch.setattr(session_mod, "get_provider", _forbid_provider)
    lines: list[str] = []
    s_ref: dict[str, Session] = {}

    async def _on_req(_key: str, kind: str, _timeout: float, **data: Any) -> Any:
        if kind == "confirm.request":
            return True
        assert kind == "computer.commands"
        line = data["cmds"][0]["line"]
        lines.append(line)
        sess = s_ref["s"]
        if line.startswith("open "):
            sess.ring.push(Frame(b"jpeg", 1470, 843, 1.3, seq=13, meta={"display": 1}), seq=13)
            sess.elements.put(
                parse_table(
                    _yt_table(
                        table_id="e2",
                        frame_seq=13,
                        url="https://www.youtube.com/results?search_query=AI+agent+automation+tutorials",
                        results=True,
                        include_password=True,
                    )
                )
            )
            sess.state["page_title"] = "AI agent automation tutorials - YouTube"
            return {"ok": True, "at": 1.3, "observed": {"open": "url"}}
        if line.startswith("type "):
            sess.ring.push(Frame(b"jpeg", 1470, 843, 1.2, seq=12, meta={"display": 1}), seq=12)
            typed = _yt_table(table_id="e_typed", frame_seq=12, url="https://www.youtube.com/")
            typed["elements"][1]["value"] = _QUERY
            sess.elements.put(parse_table(typed))
            return {"ok": True, "at": 1.2, "observed": {"via": "ax-insert"}}
        if line == "press #3":
            sess.ring.push(Frame(b"jpeg", 1470, 843, 1.3, seq=13, meta={"display": 1}), seq=13)
            sess.elements.put(
                parse_table(
                    _yt_table(
                        table_id="e2",
                        frame_seq=13,
                        url="https://www.youtube.com/results?search_query=AI+agent+automation+tutorials",
                        results=True,
                        include_password=True,
                    )
                )
            )
            sess.state["page_title"] = "AI agent automation tutorials - YouTube"
            return {"ok": True, "at": 1.3, "observed": {"via": "ax-press"}}
        return {"ok": True, "at": 1.2, "observed": {"via": "ax-insert"}}

    s = _make_session(
        tmp_path,
        target_app="Brave Browser",
        on_request=_on_req,
        table_payload=_yt_table(table_id="e0", frame_seq=10, url="https://www.youtube.com/"),
    )
    s_ref["s"] = s
    res = asyncio.run(s.call("browser_search", query=_QUERY, bundle_id=_BRAVE, session_id=s.id))
    assert res["ok"] is True
    assert res["stage"] == "succeeded"
    assert res["origin"] == "https://www.youtube.com"
    assert "search_query" not in str(res["origin"])
    assert res["url_verified"] is True
    assert res["query_matched"] is True
    assert res["results_verified"] is True
    assert res["owner"] is False  # Never fabricated!
    assert res["bundle_id"] == _BRAVE
    assert lines == [
        'open "https://www.youtube.com/results?search_query=AI+agent+automation+tutorials"',
    ]
    assert "super-secret-value" not in str(res)


def test_browser_search_rejects_arbitrary_params_and_disabled_runner(tmp_path: Any) -> None:
    s = _make_session(tmp_path, runner_enabled=False, table_payload=_yt_table())
    r_disabled = asyncio.run(s.call("browser_search", query=_QUERY, bundle_id=_BRAVE))
    assert r_disabled["ok"] is False and r_disabled["error_code"] == "browser_runner_disabled"

    # Rejects arbitrary executor params such as command_line, url, or owner/approved_by_user overrides.
    for extra in (
        {"command_line": "press return"},
        {"url": "https://evil.example"},
        {"approved_by_user": True},
        {"owner": True},
    ):
        r_bad = asyncio.run(s.call("browser_search", query=_QUERY, bundle_id=_BRAVE, **extra))
        assert r_bad["ok"] is False and r_bad["error_code"] == "invalid_argument"

    # Unsupported browser rejected.
    r_unsup = asyncio.run(s.call("browser_search", query=_QUERY, bundle_id="com.example.unknown"))
    assert r_unsup["ok"] is False and r_unsup["error_code"] == "browser_not_supported"

    # Oversized / newline query rejected.
    assert asyncio.run(s.call("browser_search", query="a" * 201, bundle_id=_BRAVE))["error_code"] == "invalid_argument"
    assert asyncio.run(s.call("browser_search", query="ok\nrm", bundle_id=_BRAVE))["error_code"] == "invalid_argument"


def test_browser_search_session_and_target_mismatches(tmp_path: Any) -> None:
    s_chrome = _make_session(tmp_path, target_app="Google Chrome", table_payload=_yt_table())
    # Target app bound to Chrome refuses Brave.
    r_target = asyncio.run(s_chrome.call("browser_search", query=_QUERY, bundle_id=_BRAVE))
    assert r_target["ok"] is False and r_target["error_code"] == "off_target_app"

    # Cross-session request rejected.
    r_sess = asyncio.run(s_chrome.call("browser_search", query=_QUERY, bundle_id=_BRAVE, session_id="s_other"))
    assert r_sess["ok"] is False and r_sess["error_code"] == "session_mismatch"

    # Foreign runner bound to another session rejected.
    s_other = _make_session(tmp_path, target_app="Brave Browser", table_payload=_yt_table())
    s_victim = _make_session(tmp_path, target_app="Brave Browser", table_payload=_yt_table())
    s_victim._browser_runner = s_other._browser_runner
    r_cross = asyncio.run(s_victim.call("browser_search", query=_QUERY, bundle_id=_BRAVE))
    assert r_cross["ok"] is False and r_cross["error_code"] == "session_mismatch"

    # app capture mode with missing target_app refuses cleanly.
    s_notarget = _make_session(tmp_path, target_app=None, capture_mode="app", table_payload=_yt_table())
    r_nt = asyncio.run(s_notarget.call("browser_search", query=_QUERY, bundle_id=_BRAVE))
    assert r_nt["ok"] is False and r_nt["error_code"] == "no_target_app"


def test_browser_search_authorization_and_wiregate_refusal(tmp_path: Any) -> None:
    # Guide mode refused.
    s_guide = _make_session(tmp_path, mode="guide", table_payload=_yt_table())
    assert asyncio.run(s_guide.call("browser_search", query=_QUERY, bundle_id=_BRAVE))["error_code"] == (
        "guide_mode_refused"
    )

    # Drive mode without owner/drive_consent refused (defense-in-depth inside browser_search).
    s_drive = _make_session(tmp_path, mode="dry-run", owner=False, table_payload=_yt_table())
    s_drive.modes = {"dry-run", "drive"}
    s_drive.mode = "drive"
    s_drive.consent = False
    assert asyncio.run(s_drive.call("browser_search", query=_QUERY, bundle_id=_BRAVE))["error_code"] == (
        "drive_consent_required"
    )

    # Dry-run never dispatches wire commands.
    called = False

    async def _never_called(*_a: Any, **_k: Any) -> dict[str, Any]:
        nonlocal called
        called = True
        return {"ok": True}

    s_dry = _make_session(tmp_path, mode="dry-run", on_request=_never_called, table_payload=_yt_table())
    r_dry = asyncio.run(s_dry.call("browser_search", query=_QUERY, bundle_id=_BRAVE))
    assert r_dry["ok"] is True and r_dry["dry_run"] is True and called is False

    # Voice-only refuses desktop browser actions.
    s_vo = _make_session(tmp_path, voice_only=True, table_payload=_yt_table())
    assert asyncio.run(s_vo.call("browser_search", query=_QUERY, bundle_id=_BRAVE))["error_code"] == (
        "voice_only_refused"
    )

    # WireGate denial blocks command execution.
    class _DenyGate:
        async def check(self, _cmd: Any, _frame: Any) -> Any:
            from types import SimpleNamespace

            return SimpleNamespace(action="deny", reason="blocked_by_safety_gate", confirmed=False)

    s_wg = _make_session(tmp_path, on_request=_never_called, table_payload=_yt_table())
    s_wg.attach_browser_runner(
        enabled=True,
        wire_gate=_DenyGate(),
        app_backend=MockAppBackend([_brave_app()]),
        window_backend=MockWindowAXBackend([_brave_win()]),
    )
    r_wg = asyncio.run(s_wg.call("browser_search", query=_QUERY, bundle_id=_BRAVE))
    assert r_wg["ok"] is False and r_wg["error_code"] == "wire_gate_denied" and called is False


def test_browser_search_frame_and_element_guards(tmp_path: Any) -> None:
    # Missing frame refused.
    s_nof = _make_session(tmp_path, push_frame=False, table_payload=_yt_table())
    assert asyncio.run(s_nof.call("browser_search", query=_QUERY, bundle_id=_BRAVE))["error_code"] == (
        "no_frame_available"
    )

    # Missing element table refused.
    s_notab = _make_session(tmp_path, push_frame=True, table_payload=None)
    assert asyncio.run(s_notab.call("browser_search", query=_QUERY, bundle_id=_BRAVE))["error_code"] == (
        "element_table_missing"
    )

    # Stale frame / element table mismatch refused before touching wire.
    s_stale = _make_session(tmp_path, push_frame=True, frame_seq=12, table_payload=_yt_table(frame_seq=10))
    assert asyncio.run(s_stale.call("browser_search", query=_QUERY, bundle_id=_BRAVE))["error_code"] == "stale_frame"

    # Held frames refused.
    s_held = _make_session(tmp_path, push_frame=True, frame_seq=10, table_payload=_yt_table(frame_seq=10))
    s_held.frames_held = ("capture_paused", 0.0)
    assert asyncio.run(s_held.call("browser_search", query=_QUERY, bundle_id=_BRAVE))["error_code"] == "frames_held"

    # Mid-flight off-origin redirect rejected inside _BrowserNavVerifier.
    async def _advance_frame(_key: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            s_mid.ring.push(Frame(b"jpeg", 1470, 843, 2.0, seq=15, meta={"display": 1}), seq=15)
            s_mid.elements.put(parse_table(_yt_table(table_id="e1", frame_seq=15, url="https://evil.example/")))
            return {"ok": True, "observed": {"open": "url"}}
        return {"ok": True}

    s_mid = _make_session(tmp_path, on_request=_advance_frame, frame_seq=10, table_payload=_yt_table(frame_seq=10))
    r_mid = asyncio.run(s_mid.call("browser_search", query=_QUERY, bundle_id=_BRAVE))
    assert r_mid["ok"] is False and r_mid["error_code"] == "nav_redirect_rejected"


def test_browser_search_missing_ambiguous_and_secure_search_fields(tmp_path: Any) -> None:
    def _make_open_cb(sess_box: dict[str, Session], **table_kw: Any) -> Any:
        async def _ok_open(_key: str, _kind: str, _t: float, **_data: Any) -> dict[str, Any]:
            sess = sess_box["s"]
            sess.ring.push(Frame(b"jpeg", 1470, 843, 1.1, seq=11, meta={"display": 1}), seq=11)
            sess.elements.put(
                parse_table(
                    _yt_table(
                        table_id="e1",
                        frame_seq=11,
                        url="https://www.youtube.com/results?search_query=AI+agent+automation+tutorials",
                        **table_kw,
                    )
                )
            )
            return {"ok": True, "observed": {"open": "url"}}

        return _ok_open

    # Fresh /results URL with zero genuine result elements times out cleanly (fail-closed).
    box1: dict[str, Session] = {}
    s_miss = _make_session(
        tmp_path,
        on_request=_make_open_cb(box1, search_fields=0, include_search_button=False),
        table_payload=_yt_table(search_fields=0),
    )
    s_miss.attach_browser_runner(
        enabled=True,
        enable_native_discovery=False,
        app_backend=MockAppBackend([_brave_app()]),
        window_backend=MockWindowAXBackend([_brave_win()]),
        settle_timeout_s=0.15,
    )
    box1["s"] = s_miss
    assert asyncio.run(s_miss.call("browser_search", query=_QUERY, bundle_id=_BRAVE))["error_code"] == (
        "search_verification_timeout"
    )

    # Fresh /results URL with only search box and no result links also fails closed.
    box2: dict[str, Session] = {}
    s_only_box = _make_session(
        tmp_path,
        on_request=_make_open_cb(box2, search_fields=1, include_search_button=False),
        table_payload=_yt_table(search_fields=1),
    )
    s_only_box.attach_browser_runner(
        enabled=True,
        enable_native_discovery=False,
        app_backend=MockAppBackend([_brave_app()]),
        window_backend=MockWindowAXBackend([_brave_win()]),
        settle_timeout_s=0.15,
    )
    box2["s"] = s_only_box
    assert asyncio.run(s_only_box.call("browser_search", query=_QUERY, bundle_id=_BRAVE))["error_code"] == (
        "search_verification_timeout"
    )

    # Password field is never typed into; direct search succeeds only with genuine results and masks secret text.
    box3: dict[str, Session] = {}
    s_sec = _make_session(
        tmp_path,
        on_request=_make_open_cb(box3, search_fields=1, secure_search=True, results=True),
        table_payload=_yt_table(search_fields=1, secure_search=True),
    )
    s_sec.attach_browser_runner(
        enabled=True,
        enable_native_discovery=False,
        app_backend=MockAppBackend([_brave_app()]),
        window_backend=MockWindowAXBackend([_brave_win()]),
        settle_timeout_s=0.15,
    )
    box3["s"] = s_sec
    r_sec = asyncio.run(s_sec.call("browser_search", query=_QUERY, bundle_id=_BRAVE))
    assert r_sec["ok"] is True
    assert r_sec["diagnostics"]["query_typed_count"] == 0
    assert "super-secret-value" not in str(r_sec)


def test_browser_search_timeout_cancel_and_verification_failure(tmp_path: Any) -> None:
    # Timeout bounded cleanly.
    async def _slow(_key: str, _kind: str, _t: float, **_data: Any) -> dict[str, Any]:
        await asyncio.sleep(2.0)
        return {"ok": True}

    s_to = _make_session(tmp_path, on_request=_slow, table_payload=_yt_table())
    r_to = asyncio.run(s_to.call("browser_search", query=_QUERY, bundle_id=_BRAVE, timeout_s=0.08))
    assert r_to["ok"] is False and r_to["error_code"] == "timeout"
    assert s_to._browser_cancel is None

    # Cancellation via Session.stop() cancels an active browser_search immediately.
    started_flag: dict[str, asyncio.Event] = {}

    async def _blocking(_key: str, _kind: str, _t: float, **_data: Any) -> dict[str, Any]:
        started_flag["ev"].set()
        await asyncio.sleep(5.0)
        return {"ok": True}

    s_c = _make_session(tmp_path, on_request=_blocking, table_payload=_yt_table())

    async def _run_cancel() -> dict[str, Any]:
        started_flag["ev"] = asyncio.Event()
        task = asyncio.create_task(s_c.call("browser_search", query=_QUERY, bundle_id=_BRAVE, timeout_s=5.0))
        await started_flag["ev"].wait()
        await s_c.stop(notify=False)
        return await task

    r_cancel = asyncio.run(_run_cancel())
    assert r_cancel["ok"] is False and r_cancel["error_code"] == "cancelled"

    # Wrong query in fresh results URL fails verification honestly inside _BrowserCmdVerifier.
    s_ref: dict[str, Session] = {}

    async def _wrong_query(_key: str, kind: str, _t: float, **data: Any) -> Any:
        if kind == "confirm.request":
            return True
        line = data["cmds"][0]["line"]
        sess = s_ref["s"]
        if line.startswith("open "):
            sess.ring.push(Frame(b"jpeg", 1470, 843, 1.2, seq=13, meta={"display": 1}), seq=13)
            sess.elements.put(
                parse_table(
                    _yt_table(
                        table_id="e2",
                        frame_seq=13,
                        url="https://www.youtube.com/results?search_query=unrelated+topic",
                        results=True,
                    )
                )
            )
        return {"ok": True, "observed": {"open": "url"}}

    s_vf = _make_session(tmp_path, on_request=_wrong_query, table_payload=_yt_table(frame_seq=10))
    s_ref["s"] = s_vf
    r_vf = asyncio.run(s_vf.call("browser_search", query=_QUERY, bundle_id=_BRAVE))
    assert r_vf["ok"] is False and r_vf["error_code"] == "postcondition_query_mismatch"
