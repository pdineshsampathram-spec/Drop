"""Offline P0.1.6 regression tests: deterministic, conservative search-button selection.

Covers all 16 required cases:
1. Exact Search button beats substring matches (incl. description/help/placeholder/id).
2. Voice-search button excluded.
3. Clear-search button excluded.
4. Tab-search button excluded.
5. Filter controls excluded.
6. Case/whitespace normalization on exact labels.
7. Unique exact Search button succeeds.
8. Multiple exact candidates disambiguated by same-row right-side proximity.
9. Ambiguous geometry (tied/overlapping/close) fails closed.
10. Missing/invalid geometry fails closed.
11. Disabled buttons rejected.
12. Autocomplete suggestions never selected.
13. Old element-table references rejected.
14. Query typed exactly once.
15. Submission occurs at most once.
16. Fresh `/results` verification stays mandatory.
"""

from __future__ import annotations

import asyncio
from collections import deque
from typing import Any

import brain_host
import pytest

from freefall.automation import ToolRegistry
from freefall.automation.contracts import AuthorizationContext
from freefall.automation.tools import AppIdentity, MockAppBackend, MockWindowAXBackend, WindowInfo
from freefall.automation.tools.browser import (
    _safe_post_type_search_buttons,
    execute_browser_search_slice,
    register_browser_tools,
)
from freefall.automation.tools.browser_wire import WireSinkBrowserCommandRunner
from freefall.capture.ring import FrameRing
from freefall.clock import SessionClock
from freefall.config import Config
from freefall.elements import ElementStore, ElementTable, parse_table
from freefall.safety.gate import TypedLine
from freefall.types import Frame

_BRAVE = "com.brave.Browser"
_PID = 964
_QUERY = "AI agent automation tutorials"


@pytest.fixture(autouse=True)
def _pin_macos_host(monkeypatch: pytest.MonkeyPatch) -> None:
    brain_host.as_brain_host(monkeypatch, "macos")


def _table(
    table_id: str, frame_seq: int, elements: list[dict[str, Any]], *, url: str = "https://www.youtube.com/"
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


def _input_el(
    *, n: int = 2, value: str = _QUERY, x: int = 300, y: int = 90, w: int = 360, h: int = 34
) -> dict[str, Any]:
    return {
        "n": n,
        "role": "AXComboBox",
        "placeholder": "Search",
        "value": value,
        "enabled": True,
        "x": x,
        "y": y,
        "w": w,
        "h": h,
    }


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


def _bg_auth() -> AuthorizationContext:
    return AuthorizationContext(mode="background", dry_run=False, permissions=frozenset({"accessibility"}))


class _FakeWireSession:
    def __init__(self, on_request: Any = None) -> None:
        self.id = "s_p016_test"
        self.cfg = Config(free_tier_only=True, provider="gemini:gemini-3.5-flash-lite", decider="local")
        self.ws: object | None = object()
        self.local = False
        self.mode = "background"
        self.modes = {"dry-run", "background"}
        self.consent = False
        self.platform = "macos"
        self.target_app = "Brave Browser"
        self.capture_mode = "app"
        self.confirmations = True
        self.clock = SessionClock()
        self.ring = FrameRing()
        self.elements = ElementStore()
        self.state: dict[str, Any] = {"held": []}
        self.held: set[str] = set()
        self.typed_line = TypedLine()
        self.serial = 0
        self.cmd_id = ""
        self.sent_cmd_id = ""
        self.status = "Listening"
        self.acted: deque[tuple[Any, ...]] = deque(maxlen=50)
        self.action_times: deque[dict[str, Any]] = deque(maxlen=50)
        self.last_scroll = None
        self.commands_sent: list[dict[str, Any]] = []
        self._on_request = on_request

    def validate_mode(self, mode: str) -> None:
        if mode not in self.modes:
            raise ValueError("mode unavailable")

    def frame_hold(self, _frame: Any = None) -> None:
        return None

    def scripted_ok(self, mode: str) -> bool:
        return mode == "dry-run"

    def held_message(self) -> str:
        return "frame held"

    async def emit(self, _kind: str, **_data: Any) -> None:
        return None

    async def label(self, value: str) -> None:
        self.status = value

    async def request(self, key: str, kind: str, timeout: float, **data: Any) -> dict[str, Any]:
        if kind == "computer.commands":
            self.commands_sent.append(dict(data["cmds"][0]))
        if self._on_request is not None:
            return await self._on_request(key, kind, timeout, **data)
        return {"ok": True, "at": 1.1, "observed": {"open": "url"}}


def _push(sess: _FakeWireSession, payload: dict[str, Any]) -> None:
    seq = int(payload["frame_seq"])
    sess.ring.push(Frame(b"jpeg", 1400, 900, 1.0 + seq * 0.01, seq=seq, meta={"display": 1}), seq=seq)
    sess.elements.put(parse_table(payload))


def _build(on_request: Any, *, settle_timeout_s: float = 0.5) -> tuple[_FakeWireSession, ToolRegistry]:
    sess = _FakeWireSession(on_request=on_request)
    _push(sess, _table("e0", 10, [], url=""))
    reg = ToolRegistry()
    register_browser_tools(
        reg,
        app_backend=MockAppBackend([_brave_app()]),
        window_backend=MockWindowAXBackend([_brave_win()]),
        element_store=sess.elements,
        command_runner=WireSinkBrowserCommandRunner(sess, enabled=True),
        settle_timeout_s=settle_timeout_s,
    )
    return sess, reg


# ------------------------------------------------------------------ Selector unit matrix


def test_1_2_3_4_5_6_11_12_exact_beats_substrings_and_excludes_unrelated() -> None:
    inp = _input_el()
    t = parse_table(
        _table(
            "t_sel",
            12,
            [
                inp,
                {"n": 3, "role": "AXButton", "title": "Search with your voice", "x": 740, "y": 90, "w": 40, "h": 34},
                {"n": 4, "role": "AXButton", "title": "Clear search query", "x": 620, "y": 90, "w": 30, "h": 34},
                {"n": 5, "role": "AXButton", "title": "Tab search", "x": 1200, "y": 10, "w": 30, "h": 24},
                {"n": 6, "role": "AXButton", "title": "Search filters", "x": 850, "y": 140, "w": 90, "h": 30},
                {
                    "n": 7,
                    "role": "AXButton",
                    "title": "Submit",
                    "help": "search button",
                    "x": 820,
                    "y": 90,
                    "w": 60,
                    "h": 34,
                },
                {
                    "n": 8,
                    "role": "AXButton",
                    "id": "search-icon-btn",
                    "placeholder": "search",
                    "x": 900,
                    "y": 90,
                    "w": 40,
                    "h": 34,
                },
                {"n": 9, "role": "AXButton", "title": "Search", "enabled": False, "x": 665, "y": 90, "w": 55, "h": 34},
                {
                    "n": 10,
                    "role": "AXButton",
                    "title": f"Search {_QUERY}",
                    "layer": "menu",
                    "x": 300,
                    "y": 130,
                    "w": 360,
                    "h": 30,
                },
                {"n": 11, "role": "AXLink", "title": "Search", "x": 665, "y": 90, "w": 55, "h": 34},
                {"n": 12, "role": "AXButton", "title": "  sEaRcH  ", "x": 665, "y": 90, "w": 60, "h": 34},
                {"n": 13, "role": "AXButton", "title": "Search YouTube", "x": 760, "y": 90, "w": 110, "h": 34},
            ],
        )
    )
    assert _safe_post_type_search_buttons(t, query=_QUERY, input_el=inp) == [12]


def test_excluded_controls_never_selected_even_if_only_buttons() -> None:
    inp = _input_el()
    t = parse_table(
        _table(
            "t_excl",
            12,
            [
                inp,
                {"n": 3, "role": "AXButton", "title": "Search with your voice", "x": 665, "y": 90, "w": 40, "h": 34},
                {"n": 4, "role": "AXButton", "title": "Clear search query", "x": 665, "y": 90, "w": 30, "h": 34},
                {"n": 5, "role": "AXButton", "title": "Tab search", "x": 1200, "y": 10, "w": 30, "h": 24},
                {"n": 6, "role": "AXButton", "title": "Search tabs", "x": 1240, "y": 10, "w": 30, "h": 24},
                {"n": 7, "role": "AXButton", "title": "Search filters", "x": 850, "y": 140, "w": 90, "h": 30},
                {
                    "n": 8,
                    "role": "AXButton",
                    "title": "Search",
                    "help": "microphone voice",
                    "x": 665,
                    "y": 90,
                    "w": 55,
                    "h": 34,
                },
            ],
        )
    )
    assert _safe_post_type_search_buttons(t, query=_QUERY, input_el=inp) == []


def test_8_multiple_exact_buttons_disambiguated_by_same_row_right_proximity() -> None:
    inp = _input_el(x=300, y=90, w=360, h=34)  # right edge = 660
    t = parse_table(
        _table(
            "t_prox",
            12,
            [
                inp,
                # Far-away exact "Search" in another region/row.
                {"n": 3, "role": "AXButton", "title": "Search", "x": 1100, "y": 90, "w": 60, "h": 34},
                {"n": 4, "role": "AXButton", "title": "Search", "x": 665, "y": 240, "w": 60, "h": 34},
                # Adjacent same-row non-overlapping button right after input right edge (gap = 4).
                {"n": 5, "role": "AXButton", "title": "Search", "x": 664, "y": 90, "w": 60, "h": 34},
            ],
        )
    )
    assert _safe_post_type_search_buttons(t, query=_QUERY, input_el=inp) == [5]


def test_9_ambiguous_or_overlapping_geometry_fails_closed() -> None:
    inp = _input_el(x=300, y=90, w=360, h=34)  # right edge = 660
    # Two buttons both right next to the input (within 1*h gap delta).
    t_close = parse_table(
        _table(
            "t_close",
            12,
            [
                inp,
                {"n": 3, "role": "AXButton", "title": "Search", "x": 664, "y": 90, "w": 50, "h": 34},
                {"n": 4, "role": "AXButton", "title": "Search", "x": 680, "y": 90, "w": 50, "h": 34},
            ],
        )
    )
    assert len(_safe_post_type_search_buttons(t_close, query=_QUERY, input_el=inp)) == 2

    # Overlapping candidate fails closed.
    t_overlap = parse_table(
        _table(
            "t_overlap",
            12,
            [
                inp,
                {"n": 3, "role": "AXButton", "title": "Search", "x": 640, "y": 90, "w": 50, "h": 34},
                {"n": 4, "role": "AXButton", "title": "Search", "x": 645, "y": 90, "w": 50, "h": 34},
            ],
        )
    )
    assert len(_safe_post_type_search_buttons(t_overlap, query=_QUERY, input_el=inp)) == 2


def test_10_missing_or_invalid_geometry_fails_closed() -> None:
    # Construct ElementTable directly to simulate missing/zero coordinates on one competing candidate.
    inp = _input_el()
    t_missing = ElementTable(
        table="t_miss",
        frame_seq=12,
        width=1400,
        height=900,
        elements={
            2: inp,
            3: {"role": "AXButton", "title": "Search", "x": 664, "y": 90, "w": 60, "h": 34},
            4: {"role": "AXButton", "title": "Search", "x": 700, "y": 90, "w": 0, "h": 34},
        },
    )
    assert len(_safe_post_type_search_buttons(t_missing, query=_QUERY, input_el=inp)) == 2
    assert len(_safe_post_type_search_buttons(t_missing, query=_QUERY, input_el=None)) == 2


def test_localized_telugu_exact_button_normalized() -> None:
    inp = _input_el()
    t = parse_table(
        _table(
            "t_te",
            12,
            [
                inp,
                {"n": 3, "role": "AXButton", "title": "Search filters", "x": 850, "y": 90, "w": 80, "h": 34},
                {"n": 4, "role": "AXButton", "label": "  వెతుకు ", "x": 664, "y": 90, "w": 60, "h": 34},
            ],
        )
    )
    assert _safe_post_type_search_buttons(t, query=_QUERY, input_el=inp) == [4]


# ------------------------------------------------------------------ End-to-end slice tests


def test_7_13_14_15_16_youtube_voice_clear_tab_filter_ignored_fresh_results_verified() -> None:
    box: dict[str, _FakeWireSession] = {}

    async def _on_req(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess = box["s"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(
                sess,
                _table(
                    "e1",
                    11,
                    [
                        _input_el(value=""),
                        {"n": 3, "role": "AXButton", "title": "Search", "x": 664, "y": 90, "w": 60, "h": 34},
                    ],
                ),
            )
            return {"ok": True, "at": 1.1, "observed": {"open": "url"}}
        if line.startswith("type "):
            # Realistic YouTube post-typing DOM: voice, clear, tab-search, filter, autocomplete, renumbered #9 Search.
            _push(
                sess,
                _table(
                    "e_post",
                    12,
                    [
                        _input_el(n=4, value=_QUERY),
                        {
                            "n": 5,
                            "role": "AXButton",
                            "title": "Clear search query",
                            "x": 620,
                            "y": 90,
                            "w": 30,
                            "h": 34,
                        },
                        {
                            "n": 6,
                            "role": "AXButton",
                            "title": "Search with your voice",
                            "x": 740,
                            "y": 90,
                            "w": 40,
                            "h": 34,
                        },
                        {"n": 7, "role": "AXButton", "title": "Tab search", "x": 1280, "y": 10, "w": 30, "h": 24},
                        {"n": 8, "role": "AXButton", "title": "Search filters", "x": 850, "y": 140, "w": 90, "h": 30},
                        {"n": 9, "role": "AXButton", "title": "Search", "x": 664, "y": 90, "w": 60, "h": 34},
                        {
                            "n": 10,
                            "role": "AXButton",
                            "title": f"Search {_QUERY} playlist",
                            "layer": "menu",
                            "x": 300,
                            "y": 130,
                            "w": 360,
                            "h": 30,
                        },
                    ],
                ),
            )
            return {"ok": True, "at": 1.2, "observed": {"via": "ax-insert"}}
        if line == "press #9":
            _push(
                sess,
                _table(
                    "e_res",
                    13,
                    [
                        {
                            "n": 11,
                            "role": "AXLink",
                            "title": "AI Agent Automation Tutorial",
                            "x": 200,
                            "y": 240,
                            "w": 420,
                            "h": 36,
                        }
                    ],
                    url="https://www.youtube.com/results?search_query=AI+agent+automation+tutorials",
                ),
            )
            return {"ok": True, "at": 1.3, "observed": {"via": "ax-press"}}
        return {"ok": True, "at": 1.4}

    sess, reg = _build(_on_req)
    box["s"] = sess
    out = asyncio.run(
        execute_browser_search_slice(
            reg,
            url="https://www.youtube.com",
            query=_QUERY,
            element_store=sess.elements,
            auth=_bg_auth(),
            bundle_id=_BRAVE,
        )
    )
    assert out["ok"] is True and out["stage"] == "succeeded"
    lines = [c["line"] for c in sess.commands_sent]
    assert lines == ['open "https://www.youtube.com"', f'type #2 "{_QUERY}"', "press #9"]
    assert sess.commands_sent[2]["element"]["table"] == "e_post"
    assert sess.commands_sent[2]["element"]["n"] == 9
    assert sum(1 for ln in lines if ln.startswith("type ")) == 1
    assert sum(1 for ln in lines if ln.startswith("press ")) == 1
    assert sess.status == "Listening"


def test_stale_table_and_unverified_results_still_fail_closed() -> None:
    box: dict[str, _FakeWireSession] = {}

    async def _on_req(_k: str, _kind: str, _t: float, **data: Any) -> dict[str, Any]:
        sess = box["s"]
        line = data["cmds"][0]["line"]
        if line.startswith("open "):
            _push(
                sess,
                _table(
                    "e1",
                    11,
                    [
                        _input_el(value=""),
                        {"n": 3, "role": "AXButton", "title": "Search", "x": 664, "y": 90, "w": 60, "h": 34},
                    ],
                ),
            )
        elif line.startswith("type "):
            _push(
                sess,
                _table(
                    "e_post",
                    12,
                    [
                        _input_el(value=_QUERY),
                        {"n": 3, "role": "AXButton", "title": "Search", "x": 664, "y": 90, "w": 60, "h": 34},
                    ],
                ),
            )
        elif line == "press #3":
            # Same seq=12 (not a fresh post-submit snapshot) -> results verification must fail closed!
            sess.elements.put(
                parse_table(
                    _table(
                        "e_stale_res",
                        12,
                        [{"n": 9, "role": "AXLink", "title": "Result", "x": 200, "y": 240, "w": 300, "h": 30}],
                        url="https://www.youtube.com/results?search_query=AI+agent+automation+tutorials",
                    )
                )
            )
        return {"ok": True, "at": 1.1}

    sess, reg = _build(_on_req, settle_timeout_s=0.2)
    box["s"] = sess
    out = asyncio.run(
        execute_browser_search_slice(
            reg,
            url="https://www.youtube.com",
            query=_QUERY,
            element_store=sess.elements,
            auth=_bg_auth(),
            bundle_id=_BRAVE,
        )
    )
    assert out["ok"] is False and out["stage"] == "submit_search" and out["error_code"] == "search_verification_timeout"
    assert [c["line"] for c in sess.commands_sent] == [
        'open "https://www.youtube.com"',
        f'type #2 "{_QUERY}"',
        "press #3",
    ]
