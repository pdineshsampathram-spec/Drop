"""Offline P0.1.14 regression tests: risk-based autonomy and task-scoped permissions.

Covers all 15 required invariants:
1. Public YouTube search via `Session.browser_search()` runs autonomously without per-action pill.
2. User-requested navigation within `TaskScope` is Tier 1 auto-allowed.
3. Unrequested navigation (outside allowed origin or bundle ID) escalates to confirmation.
4. Sensitive queries (email, phone, card digits, API key, OTP/password/SSN/Aadhaar) never auto-run.
5. Search `TaskScope` cannot expand into unrelated actions (subscribe, comment, sign-in, download, 2nd submit).
6. Form submission requires explicit confirmation (Tier 2, force=True).
7. Email sending requires explicit confirmation (Tier 2, force=True).
8. Uploading requires explicit confirmation (Tier 2, force=True).
9. Payments/purchases require strong confirmation (Tier 3, strong_confirmation=True, force=True).
10. Deletion requires strong confirmation (Tier 3, strong_confirmation=True, force=True).
11. Unknown/ambiguous actions fail closed to Tier 2 confirmation.
12. TaskScope expires and is unconditionally revoked in `Session.browser_search()` `finally:` on success/error/timeout/cancel.
13. Focus and target identity checks remain mandatory even WITH an active `TaskScope`.
14. `ax_only=True` execution never falls back to synthetic events (`ax_confirm_failed`).
15. `WireGate` cannot be bypassed by setting `session.confirmations = False`.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from typing import Any

import brain_host
import pytest

from freefall.automation import ToolRegistry
from freefall.automation.contracts import AuthorizationContext, CancellationToken
from freefall.automation.tools import AppIdentity, MockAppBackend, MockWindowAXBackend, WindowInfo
from freefall.automation.tools.browser import execute_browser_search_slice, register_browser_tools
from freefall.automation.tools.browser_wire import WireSinkBrowserCommandRunner
from freefall.capture.ring import FrameRing
from freefall.clock import SessionClock
from freefall.commands import Command
from freefall.config import Config, load_drop_config
from freefall.elements import ElementStore, parse_table
from freefall.safety.gate import TypedLine
from freefall.safety.risk_policy import (
    RiskTier,
    TaskScope,
    classify_action,
    contains_sensitive_data,
    make_public_search_scope,
)
from freefall.server import session as session_mod
from freefall.server.session import Session
from freefall.types import Frame

_BRAVE = "com.brave.Browser"
_OTHER = "com.google.Chrome"
_PID = 964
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


def _brave_app() -> AppIdentity:
    return AppIdentity(_BRAVE, "Brave Browser", pid=_PID, running=True, active=True, activation_policy="regular")


def _brave_win() -> WindowInfo:
    return WindowInfo(
        f"{_BRAVE}:{_PID}:1",
        _BRAVE,
        "Brave Browser",
        "YouTube - Brave",
        0,
        0,
        1400,
        900,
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
    table_id: str,
    frame_seq: int,
    elements: list[dict[str, Any]],
    *,
    url: str = "https://www.youtube.com/",
) -> dict[str, Any]:
    addr = {
        "n": 1,
        "role": "AXTextField",
        "title": "Address and search bar",
        "value": url,
        "x": 80,
        "y": 40,
        "w": 600,
        "h": 28,
    }
    return {"table": table_id, "frame_seq": frame_seq, "frame": [1400, 900], "elements": [addr, *elements]}


def _search_el(
    *,
    n: int = 2,
    value: str = _QUERY,
    focused: Any = True,
    role: str = "AXComboBox",
) -> dict[str, Any]:
    el: dict[str, Any] = {
        "n": n,
        "role": role,
        "placeholder": "Search",
        "value": value,
        "enabled": True,
        "x": 300,
        "y": 90,
        "w": 360,
        "h": 34,
    }
    if focused is not None:
        el["focused"] = focused
    return el


def _push(session: Any, table_dict: dict[str, Any]) -> None:
    seq = int(table_dict["frame_seq"])
    session.ring.push(Frame(b"jpeg", 1400, 900, 1.0 + seq * 0.01, seq=seq, meta={"display": 1}), seq=seq)
    session.elements.put(parse_table(table_dict))


class _FakeWireSession:
    def __init__(
        self,
        *,
        confirmations: bool = True,
        confirm_reply: bool = False,
        exec_error: str | None = None,
        exec_via: str = "ax-confirm",
        task_scope: TaskScope | None = None,
    ) -> None:
        self.id = "s_p0114"
        self.cfg = Config(free_tier_only=True, provider="gemini:gemini-3.5-flash-lite", decider="local")
        self.mode = "background"
        self.modes = {"dry-run", "guide", "background", "drive"}
        self.local = False
        self.ws: object | None = object()
        self.capture_mode = "app"
        self.target_app = _BRAVE
        self.confirmations = confirmations
        self.consent = False
        self.platform = "macos"
        self.clock = SessionClock()
        self.held: set[str] = set()
        self.typed_line = TypedLine()
        self.state: dict[str, Any] = {"held": [], "page_title": "YouTube"}
        self.status = "Listening"
        self.serial = 0
        self.cmd_id = ""
        self.sent_cmd_id = ""
        self.acted: deque[tuple[Any, ...]] = deque(maxlen=50)
        self.action_times: deque[dict[str, Any]] = deque(maxlen=50)
        self.last_scroll = None
        self.ring = FrameRing()
        self.elements = ElementStore()
        self.events: list[tuple[str, dict[str, Any]]] = []
        self.confirm_requests: list[dict[str, Any]] = []
        self.confirm_reply = confirm_reply
        self.executed: list[dict[str, Any]] = []
        self.exec_error = exec_error
        self.exec_via = exec_via
        self._active_task_scope = task_scope

    def validate_mode(self, mode: str) -> None:
        if mode not in self.modes:
            raise ValueError(f"bad mode: {mode}")

    def frame_hold(self, _frame: Any = None) -> None:
        return None

    def scripted_ok(self, mode: str) -> bool:
        return mode == "dry-run"

    def held_message(self) -> str:
        return "frame held"

    async def emit(self, name: str, **payload: Any) -> None:
        self.events.append((name, payload))

    async def label(self, text: str) -> None:
        self.status = text

    async def request(self, _key: str, kind: str, _timeout: float, **data: Any) -> Any:
        if kind == "confirm.request":
            self.confirm_requests.append(dict(data))
            return self.confirm_reply
        cmd = dict(data["cmds"][0])
        self.executed.append(cmd)
        line = str(cmd.get("line") or "")
        if self.exec_error is not None:
            return {"ok": False, "error": self.exec_error, "at": 1.2, "observed": {"via": self.exec_via}}
        cur = self.ring.newest()
        seq = (cur.seq if cur is not None else 0) + 1
        if line.startswith("open "):
            _push(self, _table(f"t{seq}", seq, [_search_el(value="", focused=False)]))
            return {"ok": True, "at": 1.1, "observed": {"open": "url"}}
        if line.startswith("type "):
            typed_text = line.split('"', 2)[1] if '"' in line else ""
            _push(self, _table(f"t{seq}", seq, [_search_el(value=typed_text, focused=True)]))
            return {"ok": True, "at": 1.2, "observed": {"via": "ax-insert"}}
        if line == "press return":
            results_url = f"https://www.youtube.com/results?search_query={_QUERY.replace(' ', '+')}"
            _push(
                self,
                _table(
                    f"t{seq}",
                    seq,
                    [
                        _search_el(value=_QUERY, focused=False),
                        {
                            "n": 3,
                            "role": "AXLink",
                            "title": "AI Agent Tutorial 1",
                            "x": 200,
                            "y": 200,
                            "w": 400,
                            "h": 30,
                        },
                        {
                            "n": 4,
                            "role": "AXLink",
                            "title": "AI Agent Tutorial 2",
                            "x": 200,
                            "y": 240,
                            "w": 400,
                            "h": 30,
                        },
                    ],
                    url=results_url,
                ),
            )
            return {"ok": True, "at": 1.3, "observed": {"via": self.exec_via}}
        return {"ok": True, "at": 1.2, "observed": {"via": "ax-press"}}


class _RealSessionHarness:
    """Runs the real production `Session.browser_search()` -> `WireGate` -> `WireSink` offline."""

    def __init__(
        self,
        tmp_path: Any,
        *,
        confirm_reply: bool = False,
        confirmations: bool = True,
        query: str = _QUERY,
    ) -> None:
        self.query = query
        self.executed: list[dict[str, Any]] = []
        self.confirm_requests: list[dict[str, Any]] = []
        self.confirm_reply = confirm_reply
        self.fail_on_open = False
        self.hang_on_open = False
        self.observed_scopes_during_exec: list[TaskScope | None] = []

        s = Session(_cfg(tmp_path, browser_runner_enabled=True), ws=_MockWS())
        s.owner = True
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
        )
        s.state["page_title"] = "YouTube"
        _push(s, _table("t1", 1, [_search_el(value="", focused=False)]))

        async def _on_req(_key: str, kind: str, _t: float, **data: Any) -> Any:
            if kind == "confirm.request":
                self.confirm_requests.append(dict(data))
                return self.confirm_reply
            self.observed_scopes_during_exec.append(getattr(s, "_active_task_scope", None))
            cmd = dict(data["cmds"][0])
            self.executed.append(cmd)
            line = str(cmd.get("line") or "")
            if self.hang_on_open and line.startswith("open "):
                await asyncio.sleep(5.0)
            if self.fail_on_open and line.startswith("open "):
                return {"ok": False, "error": "simulated_open_error", "at": 1.1, "observed": {"via": "none"}}
            cur = s.ring.newest()
            seq = (cur.seq if cur is not None else 0) + 1
            if line.startswith("open "):
                if "/results?search_query=" in line:
                    results_url = f"https://www.youtube.com/results?search_query={self.query.replace(' ', '+')}"
                    _push(
                        s,
                        _table(
                            f"t{seq}",
                            seq,
                            [
                                _search_el(value=self.query, focused=False),
                                {
                                    "n": 3,
                                    "role": "AXLink",
                                    "title": "AI Agent Tutorial 1",
                                    "x": 200,
                                    "y": 200,
                                    "w": 400,
                                    "h": 30,
                                },
                                {
                                    "n": 4,
                                    "role": "AXLink",
                                    "title": "AI Agent Tutorial 2",
                                    "x": 200,
                                    "y": 240,
                                    "w": 400,
                                    "h": 30,
                                },
                            ],
                            url=results_url,
                        ),
                    )
                else:
                    _push(s, _table(f"t{seq}", seq, [_search_el(value="", focused=False)]))
                return {"ok": True, "at": 1.1, "observed": {"open": "url"}}
            if line.startswith("type "):
                _push(s, _table(f"t{seq}", seq, [_search_el(value=self.query, focused=True)]))
                return {"ok": True, "at": 1.2, "observed": {"via": "ax-insert"}}
            if line == "press return":
                results_url = f"https://www.youtube.com/results?search_query={self.query.replace(' ', '+')}"
                _push(
                    s,
                    _table(
                        f"t{seq}",
                        seq,
                        [
                            _search_el(value=self.query, focused=False),
                            {
                                "n": 3,
                                "role": "AXLink",
                                "title": "AI Agent Tutorial 1",
                                "x": 200,
                                "y": 200,
                                "w": 400,
                                "h": 30,
                            },
                            {
                                "n": 4,
                                "role": "AXLink",
                                "title": "AI Agent Tutorial 2",
                                "x": 200,
                                "y": 240,
                                "w": 400,
                                "h": 30,
                            },
                        ],
                        url=results_url,
                    ),
                )
                return {"ok": True, "at": 1.3, "observed": {"via": "ax-confirm"}}
            return {"ok": True, "at": 1.2, "observed": {"via": "ax-press"}}

        s.request = _on_req  # type: ignore[method-assign]
        self.session = s


def _wire_runner(session: _FakeWireSession) -> WireSinkBrowserCommandRunner:
    return WireSinkBrowserCommandRunner(session, enabled=True)


def _press_cmd(table_id: str, frame_seq: int, *, el_id: int = 2, query: str = _QUERY) -> Command:
    return Command(
        "press",
        {
            "keys": ["return"],
            "ax_only": True,
            "focus_table": table_id,
            "focus_frame_seq": frame_seq,
            "focus_element_id": el_id,
            "focus_query": query,
            "confirm_summary": "submit verified focused YouTube search input",
        },
        "press return",
        0,
    )


def _open_cmd(url: str) -> Command:
    return Command("open", {"text": url}, f'open "{url}"', 0)


def _type_cmd(text: str, table_id: str, *, el: dict[str, Any] | None = None) -> Command:
    el_obj = el or _search_el(value="", focused=True)
    return Command(
        "el_type",
        {"el": el_obj["n"], "element": el_obj, "table": table_id, "text": text},
        f'type #{el_obj["n"]} "{text}"',
        0,
    )


# 1. Public YouTube search via Session.browser_search() runs autonomously (no confirmation pill).
def test_1_public_youtube_search_runs_autonomously(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbid_provider(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("provider must never be invoked by browser_search")

    monkeypatch.setattr(session_mod, "get_provider", _forbid_provider)
    h = _RealSessionHarness(tmp_path)
    res = asyncio.run(h.session.browser_search(query=_QUERY, bundle_id=_BRAVE, session_id=h.session.id, timeout_s=5.0))
    assert res["ok"] is True, res
    assert h.confirm_requests == []
    diag = res["diagnostics"]
    assert diag["risk_tier"] == int(RiskTier.TIER_1_LOW_RISK_REVERSIBLE)
    assert diag["risk_decision"] == "auto_allowed"
    assert diag["task_scoped"] is True
    assert diag["authorization_source"] == "task_scope"
    assert diag["route"] == "direct_search_navigation"
    assert diag["query_typed_count"] == 0
    assert diag["submit_press_count"] == 0
    assert len(h.executed) == 1
    assert getattr(h.session, "_active_task_scope", None) is None
    assert h.observed_scopes_during_exec[0] is not None
    assert h.observed_scopes_during_exec[0].is_active() is False


# 2. User-requested navigation within TaskScope is Tier 1 auto-allowed.
def test_2_navigation_within_task_scope_tier1_allowed() -> None:
    scope = make_public_search_scope(bundle_id=_BRAVE, url="https://www.youtube.com", query=_QUERY, timeout_s=15.0)
    ra = classify_action(
        verb="open",
        bundle_id=_BRAVE,
        target_url="https://www.youtube.com/results?search_query=AI+agent+tutorials",
        task_scope=scope,
    )
    assert ra.tier == RiskTier.TIER_1_LOW_RISK_REVERSIBLE
    assert ra.auto_allowed is True
    assert ra.task_scoped is True
    assert ra.authorization_source == "task_scope"

    sess = _FakeWireSession(task_scope=scope)
    _push(sess, _table("t1", 1, [_search_el(value="", focused=False)]))
    runner = _wire_runner(sess)
    out = asyncio.run(
        runner.execute_command(
            command=_open_cmd("https://www.youtube.com"),
            bundle_id=_BRAVE,
            window_id=f"{_BRAVE}:{_PID}:1",
            pid=_PID,
            mode="background",
            confirmed=False,
            cancel=CancellationToken(),
        )
    )
    assert out.ok is True
    assert sess.confirm_requests == []
    assert out.observed["risk_tier"] == int(RiskTier.TIER_1_LOW_RISK_REVERSIBLE)
    assert out.observed["authorization_source"] == "task_scope"


# 3. Unrequested navigation (wrong origin or wrong bundle ID) escalates to confirmation.
def test_3_unrequested_navigation_escalates_to_confirm() -> None:
    scope = make_public_search_scope(bundle_id=_BRAVE, url="https://www.youtube.com", query=_QUERY, timeout_s=15.0)
    ra_host = classify_action(verb="open", bundle_id=_BRAVE, target_url="https://evil.example/phish", task_scope=scope)
    assert ra_host.tier == RiskTier.TIER_2_CONSEQUENTIAL
    assert ra_host.auto_allowed is False
    assert ra_host.requires_confirmation is True

    ra_app = classify_action(verb="open", bundle_id=_OTHER, target_url="https://www.youtube.com", task_scope=scope)
    assert ra_app.tier == RiskTier.TIER_2_CONSEQUENTIAL
    assert ra_app.auto_allowed is False

    sess = _FakeWireSession(task_scope=scope, confirm_reply=False)
    _push(sess, _table("t1", 1, [_search_el(value="", focused=False)]))
    runner = _wire_runner(sess)
    out = asyncio.run(
        runner.execute_command(
            command=_open_cmd("https://evil.example"),
            bundle_id=_BRAVE,
            window_id=f"{_BRAVE}:{_PID}:1",
            pid=_PID,
            mode="background",
            confirmed=False,
            cancel=CancellationToken(),
        )
    )
    assert out.ok is False
    assert out.error.startswith("wire_gate_denied:")
    assert len(sess.confirm_requests) == 1
    assert sess.executed == []


# 4. Sensitive queries never qualify for Tier 1 (unit + Session.browser_search).
@pytest.mark.parametrize(
    ("query", "expected_tier"),
    [
        ("alice@example.com", RiskTier.TIER_2_CONSEQUENTIAL),
        ("+1 555-234-5678", RiskTier.TIER_2_CONSEQUENTIAL),
        ("4111 2222 3333 4444", RiskTier.TIER_3_HIGH_IMPACT),
        ("123-45-6789", RiskTier.TIER_3_HIGH_IMPACT),
        ("AIzaSyDUMMYTOKEN0123456789abcd", RiskTier.TIER_3_HIGH_IMPACT),
        ("reset my password otp", RiskTier.TIER_3_HIGH_IMPACT),
        ("my aadhaar card details", RiskTier.TIER_2_CONSEQUENTIAL),
    ],
)
def test_4_sensitive_queries_disqualified_from_tier1(query: str, expected_tier: RiskTier) -> None:
    assert contains_sensitive_data(query) != ""
    scope = make_public_search_scope(bundle_id=_BRAVE, url="https://www.youtube.com", query=query, timeout_s=15.0)
    ra = classify_action(
        verb="press",
        bundle_id=_BRAVE,
        current_url="https://www.youtube.com/",
        text=query,
        target_element=_search_el(value=query, focused=True),
        task_scope=scope,
        focus_verified=True,
    )
    assert ra.auto_allowed is False
    assert ra.requires_confirmation is True
    assert ra.tier == expected_tier


def test_4b_session_browser_search_sensitive_query_requires_confirm(tmp_path: Any) -> None:
    sensitive_q = "contact alice@example.com"
    h = _RealSessionHarness(tmp_path, confirm_reply=False, query=sensitive_q)
    res = asyncio.run(
        h.session.browser_search(query=sensitive_q, bundle_id=_BRAVE, session_id=h.session.id, timeout_s=5.0)
    )
    assert res["ok"] is False
    assert len(h.confirm_requests) == 1
    assert all(s is None for s in h.observed_scopes_during_exec)
    assert all(not str(cmd.get("line") or "").startswith(("type ", "press ")) for cmd in h.executed)


# 5. Search TaskScope cannot expand into unrelated actions or a second submit.
@pytest.mark.parametrize(
    ("verb", "title"),
    [
        ("el_press", "Subscribe"),
        ("el_press", "Comment"),
        ("el_press", "Sign in"),
        ("el_press", "Download"),
    ],
)
def test_5_search_scope_cannot_expand_to_unrelated_actions(verb: str, title: str) -> None:
    scope = make_public_search_scope(bundle_id=_BRAVE, url="https://www.youtube.com", query=_QUERY, timeout_s=15.0)
    ra = classify_action(
        verb=verb,
        bundle_id=_BRAVE,
        current_url="https://www.youtube.com/",
        target_element={"role": "AXButton", "title": title},
        task_scope=scope,
    )
    assert ra.auto_allowed is False
    assert ra.requires_confirmation is True
    assert ra.tier >= RiskTier.TIER_2_CONSEQUENTIAL


def test_5b_search_scope_allows_only_one_submit() -> None:
    scope = make_public_search_scope(bundle_id=_BRAVE, url="https://www.youtube.com", query=_QUERY, timeout_s=15.0)
    sess = _FakeWireSession(task_scope=scope, confirm_reply=False)
    _push(sess, _table("t1", 1, [_search_el(value=_QUERY, focused=True)]))
    runner = _wire_runner(sess)

    out1 = asyncio.run(
        runner.execute_command(
            command=_press_cmd("t1", 1),
            bundle_id=_BRAVE,
            window_id=f"{_BRAVE}:{_PID}:1",
            pid=_PID,
            mode="background",
            confirmed=False,
            cancel=CancellationToken(),
        )
    )
    assert out1.ok is True
    assert sess.confirm_requests == []
    assert scope.remaining_submits() == 0

    _push(sess, _table("t3", 3, [_search_el(value=_QUERY, focused=True)]))
    out2 = asyncio.run(
        runner.execute_command(
            command=_press_cmd("t3", 3),
            bundle_id=_BRAVE,
            window_id=f"{_BRAVE}:{_PID}:1",
            pid=_PID,
            mode="background",
            confirmed=False,
            cancel=CancellationToken(),
        )
    )
    assert out2.ok is False
    assert out2.error.startswith("wire_gate_denied:")
    assert len(sess.confirm_requests) == 1
    assert len(sess.executed) == 1


# 6, 7, 8. Form submission, email sending, and uploading require Tier 2 confirmation.
@pytest.mark.parametrize(
    ("title", "desc"),
    [
        ("Submit application", "submit job application form"),
        ("Send email", "send email reply to manager"),
        ("Upload file", "upload attachment to portal"),
    ],
)
def test_6_7_8_consequential_actions_require_tier2_confirmation(title: str, desc: str) -> None:
    scope = make_public_search_scope(bundle_id=_BRAVE, url="https://www.youtube.com", query=_QUERY, timeout_s=15.0)
    ra = classify_action(
        verb="press",
        bundle_id=_BRAVE,
        current_url="https://www.youtube.com/",
        target_element={"role": "AXButton", "title": title},
        action_description=desc,
        task_scope=scope,
        focus_verified=True,
    )
    assert ra.tier == RiskTier.TIER_2_CONSEQUENTIAL
    assert ra.auto_allowed is False
    assert ra.requires_confirmation is True
    assert ra.strong_confirmation is False


# 9, 10. Payments/purchases and deletion require Tier 3 strong confirmation.
@pytest.mark.parametrize(
    ("title", "desc"),
    [
        ("Pay now", "complete checkout payment"),
        ("Purchase", "buy now with credit card"),
        ("Delete", "permanently delete repository"),
        ("Empty Trash", "erase files permanently"),
    ],
)
def test_9_10_high_impact_actions_require_tier3_strong_confirmation(title: str, desc: str) -> None:
    scope = make_public_search_scope(bundle_id=_BRAVE, url="https://www.youtube.com", query=_QUERY, timeout_s=15.0)
    ra = classify_action(
        verb="press",
        bundle_id=_BRAVE,
        current_url="https://www.youtube.com/",
        target_element={"role": "AXButton", "title": title},
        action_description=desc,
        task_scope=scope,
        focus_verified=True,
    )
    assert ra.tier == RiskTier.TIER_3_HIGH_IMPACT
    assert ra.auto_allowed is False
    assert ra.requires_confirmation is True
    assert ra.strong_confirmation is True


# 11. Unknown/ambiguous actions fail closed to Tier 2.
def test_11_unknown_and_ambiguous_actions_fail_closed() -> None:
    scope = make_public_search_scope(bundle_id=_BRAVE, url="https://www.youtube.com", query=_QUERY, timeout_s=15.0)
    ra_unknown = classify_action(verb="mystery_verb", bundle_id=_BRAVE, task_scope=scope)
    assert ra_unknown.tier == RiskTier.TIER_2_CONSEQUENTIAL
    assert ra_unknown.auto_allowed is False
    assert ra_unknown.requires_confirmation is True

    ra_no_scope = classify_action(
        verb="press",
        bundle_id=_BRAVE,
        current_url="https://www.youtube.com/",
        target_element=_search_el(value=_QUERY, focused=True),
        task_scope=None,
        focus_verified=True,
    )
    assert ra_no_scope.tier == RiskTier.TIER_2_CONSEQUENTIAL
    assert ra_no_scope.auto_allowed is False


# 12. TaskScope expires and is unconditionally revoked in finally: (success, error, timeout, cancel).
def test_12_task_scope_expires() -> None:
    now = time.monotonic()
    scope = TaskScope(
        intent="public_web_search",
        allowed_bundle_id=_BRAVE,
        allowed_origins=frozenset({"youtube.com"}),
        allowed_query=_QUERY.lower(),
        allowed_verbs=frozenset({"open", "el_type", "press"}),
        expires_at=now - 0.1,
        max_submits=1,
    )
    assert scope.is_active() is False
    assert scope.consume_submit() is False
    ra = classify_action(
        verb="press",
        bundle_id=_BRAVE,
        current_url="https://www.youtube.com/",
        target_element=_search_el(value=_QUERY, focused=True),
        task_scope=scope,
        focus_verified=True,
    )
    assert ra.auto_allowed is False
    assert ra.tier == RiskTier.TIER_2_CONSEQUENTIAL


def test_12b_session_revokes_scope_on_error_timeout_and_cancel(tmp_path: Any) -> None:
    # Error path
    h_err = _RealSessionHarness(tmp_path)
    h_err.fail_on_open = True
    res_err = asyncio.run(
        h_err.session.browser_search(query=_QUERY, bundle_id=_BRAVE, session_id=h_err.session.id, timeout_s=5.0)
    )
    assert res_err["ok"] is False
    assert getattr(h_err.session, "_active_task_scope", None) is None
    assert h_err.observed_scopes_during_exec[0] is not None
    assert h_err.observed_scopes_during_exec[0].is_active() is False

    # Timeout path
    h_to = _RealSessionHarness(tmp_path)
    h_to.hang_on_open = True
    res_to = asyncio.run(
        h_to.session.browser_search(query=_QUERY, bundle_id=_BRAVE, session_id=h_to.session.id, timeout_s=0.05)
    )
    assert res_to["ok"] is False
    assert res_to["error_code"] == "timeout"
    assert getattr(h_to.session, "_active_task_scope", None) is None
    assert h_to.observed_scopes_during_exec[0] is not None
    assert h_to.observed_scopes_during_exec[0].is_active() is False

    # Cancel path
    h_c = _RealSessionHarness(tmp_path)
    h_c.hang_on_open = True

    async def _run_cancel() -> None:
        t = asyncio.create_task(
            h_c.session.browser_search(query=_QUERY, bundle_id=_BRAVE, session_id=h_c.session.id, timeout_s=5.0)
        )
        await asyncio.sleep(0.05)
        t.cancel()
        try:
            res_c = await t
        except asyncio.CancelledError:
            pass
        else:
            assert res_c["ok"] is False and res_c["error_code"] == "cancelled", res_c
        assert getattr(h_c.session, "_active_task_scope", None) is None
        assert h_c.observed_scopes_during_exec[0] is not None
        assert h_c.observed_scopes_during_exec[0].is_active() is False

    asyncio.run(_run_cancel())


# 13. Focus and target identity checks remain mandatory even WITH an active TaskScope.
@pytest.mark.parametrize(
    "case",
    ["focused_false", "focused_missing", "stale_table", "secure_field", "wrong_query"],
)
def test_13_focus_and_identity_checks_mandatory_with_scope(case: str) -> None:
    scope = make_public_search_scope(bundle_id=_BRAVE, url="https://www.youtube.com", query=_QUERY, timeout_s=15.0)
    sess = _FakeWireSession(task_scope=scope, confirm_reply=False)
    if case == "focused_false":
        _push(sess, _table("t1", 1, [_search_el(value=_QUERY, focused=False)]))
        cmd = _press_cmd("t1", 1)
    elif case == "focused_missing":
        _push(sess, _table("t1", 1, [_search_el(value=_QUERY, focused=None)]))
        cmd = _press_cmd("t1", 1)
    elif case == "stale_table":
        _push(sess, _table("t2", 2, [_search_el(value=_QUERY, focused=True)]))
        cmd = _press_cmd("t1", 1)
    elif case == "secure_field":
        _push(sess, _table("t1", 1, [_search_el(value=_QUERY, focused=True, role="AXSecureTextField")]))
        cmd = _press_cmd("t1", 1)
    else:
        _push(sess, _table("t1", 1, [_search_el(value="different query", focused=True)]))
        cmd = _press_cmd("t1", 1, query=_QUERY)

    runner = _wire_runner(sess)
    out = asyncio.run(
        runner.execute_command(
            command=cmd,
            bundle_id=_BRAVE,
            window_id=f"{_BRAVE}:{_PID}:1",
            pid=_PID,
            mode="background",
            confirmed=False,
            cancel=CancellationToken(),
        )
    )
    assert out.ok is False
    assert out.error.startswith("untrusted_focus:")
    assert sess.executed == []


# 14. ax_only=True execution never falls back to synthetic events on ax_confirm_failed.
def test_14_ax_only_never_falls_back_on_failure() -> None:
    scope = make_public_search_scope(bundle_id=_BRAVE, url="https://www.youtube.com", query=_QUERY, timeout_s=15.0)
    sess = _FakeWireSession(task_scope=scope, exec_error="ax_confirm_failed", exec_via="none")
    _push(sess, _table("t1", 1, [_search_el(value=_QUERY, focused=True)]))
    runner = _wire_runner(sess)
    reg = ToolRegistry()
    register_browser_tools(
        reg,
        app_backend=MockAppBackend([_brave_app()]),
        window_backend=MockWindowAXBackend([_brave_win()]),
        element_store=sess.elements,
        command_runner=runner,
        quiet_settle_s=0.02,
    )
    out = asyncio.run(
        execute_browser_search_slice(
            reg,
            url="https://www.youtube.com",
            query=_QUERY,
            element_store=sess.elements,
            auth=AuthorizationContext(mode="background", dry_run=False, permissions=frozenset({"accessibility"})),
            bundle_id=_BRAVE,
            cancel=CancellationToken(),
        )
    )
    assert out["ok"] is False
    assert all(cmd.get("ax_only") is True for cmd in sess.executed if cmd.get("line") == "press return")


# 15. WireGate cannot be bypassed by setting session.confirmations = False.
def test_15_confirmations_false_cannot_bypass_tier2_tier3_or_out_of_scope() -> None:
    scope = make_public_search_scope(bundle_id=_BRAVE, url="https://www.youtube.com", query=_QUERY, timeout_s=15.0)

    # (a) Unscoped focused press -> force=True confirmation even when confirmations=False
    s_unscoped = _FakeWireSession(confirmations=False, confirm_reply=False, task_scope=None)
    _push(s_unscoped, _table("t1", 1, [_search_el(value=_QUERY, focused=True)]))
    r_unscoped = _wire_runner(s_unscoped)
    out_unscoped = asyncio.run(
        r_unscoped.execute_command(
            command=_press_cmd("t1", 1),
            bundle_id=_BRAVE,
            window_id=f"{_BRAVE}:{_PID}:1",
            pid=_PID,
            mode="background",
            confirmed=False,
            cancel=CancellationToken(),
        )
    )
    assert out_unscoped.ok is False
    assert len(s_unscoped.confirm_requests) == 1
    assert s_unscoped.executed == []

    # (b) Out-of-scope open -> force=True confirmation even when confirmations=False
    s_nav = _FakeWireSession(confirmations=False, confirm_reply=False, task_scope=scope)
    _push(s_nav, _table("t1", 1, [_search_el(value="", focused=False)]))
    r_nav = _wire_runner(s_nav)
    out_nav = asyncio.run(
        r_nav.execute_command(
            command=_open_cmd("https://evil.example"),
            bundle_id=_BRAVE,
            window_id=f"{_BRAVE}:{_PID}:1",
            pid=_PID,
            mode="background",
            confirmed=False,
            cancel=CancellationToken(),
        )
    )
    assert out_nav.ok is False
    assert len(s_nav.confirm_requests) == 1
    assert s_nav.executed == []

    # (c) Sensitive el_type -> force=True confirmation even when confirmations=False
    s_sens = _FakeWireSession(confirmations=False, confirm_reply=False, task_scope=None)
    _push(s_sens, _table("t1", 1, [_search_el(value="", focused=True)]))
    r_sens = _wire_runner(s_sens)
    out_sens = asyncio.run(
        r_sens.execute_command(
            command=_type_cmd("4111 2222 3333 4444", "t1"),
            bundle_id=_BRAVE,
            window_id=f"{_BRAVE}:{_PID}:1",
            pid=_PID,
            mode="background",
            confirmed=False,
            cancel=CancellationToken(),
        )
    )
    assert out_sens.ok is False
    assert len(s_sens.confirm_requests) == 1
    assert s_sens.executed == []

    # (d) High-impact Delete el_press -> force=True confirmation even when confirmations=False
    delete_btn = {"n": 5, "role": "AXButton", "title": "Delete", "enabled": True, "x": 100, "y": 200, "w": 80, "h": 30}
    s_del = _FakeWireSession(confirmations=False, confirm_reply=False, task_scope=scope)
    _push(s_del, _table("t1", 1, [_search_el(value="", focused=False), delete_btn]))
    r_del = _wire_runner(s_del)
    out_del = asyncio.run(
        r_del.execute_command(
            command=Command("el_press", {"el": 5, "element": delete_btn, "table": "t1"}, "press #5", 0),
            bundle_id=_BRAVE,
            window_id=f"{_BRAVE}:{_PID}:1",
            pid=_PID,
            mode="background",
            confirmed=False,
            cancel=CancellationToken(),
        )
    )
    assert out_del.ok is False
    assert len(s_del.confirm_requests) == 1
    assert s_del.executed == []
