"""Sprint 1.8.1 Swift Browser Context Bridge + Python consumer integration tests (Scenarios A–Q).

Strictly offline: validates actual Swift protocol JSON shapes against
`protocol/freefall-protocol.v1.json` AND feeds them through:
`Session.receive("client.state" / "ax.elements")` → `ElementStore` →
`WireSinkBrowserCommandRunner.current_page_meta()` → `BrowserContextResolver` →
`BrowserBackedRecruitmentFetcher` → `extract_recruitment_notices_from_ax()` →
`scroll_and_collect_notices()` → `JobApplicationWorkflow`.
"""

from __future__ import annotations

import asyncio
import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

from jsonschema import Draft202012Validator

from freefall.automation.browser_context import (
    BrowserContextResolver,
    TaskScopedBrowserRef,
    redact_url_for_metadata,
)
from freefall.automation.job_application import (
    BrowserBackedRecruitmentFetcher,
    DemoGovtJobPortal,
    JobApplicationWorkflow,
    extract_recruitment_notices_from_ax,
    is_pdf_notification_url,
    scroll_and_collect_notices,
)
from freefall.automation.tools.backends import (
    AppIdentity,
    WindowDiscoveryReport,
    WindowInfo,
)
from freefall.automation.tools.browser import BrowserCommandOutcome
from freefall.automation.tools.browser_wire import (
    WireSinkBrowserCommandRunner,
    extract_url_from_element_table,
)
from freefall.automation.workflow_engine import WorkflowState
from freefall.config import Config
from freefall.elements import ElementStore, parse_table
from freefall.server.session import Session

SPEC_PATH = Path(__file__).resolve().parents[1] / "protocol" / "freefall-protocol.v1.json"
SPEC = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
VALIDATOR = Draft202012Validator(SPEC)


class _FakeWS:
    def __init__(self) -> None:
        self.sent: list[dict] = []

    async def send(self, msg) -> None:
        if isinstance(msg, str):
            self.sent.append(json.loads(msg))


class _FakeAppBackend:
    enabled = True

    def __init__(self, apps: list[AppIdentity]) -> None:
        self._apps = apps

    async def list_apps(self) -> list[AppIdentity]:
        return list(self._apps)


class _FakeWindowBackend:
    enabled = True
    allow_mutations = False

    def __init__(self, windows: list[WindowInfo]) -> None:
        self._windows = windows

    async def list_windows_report(self, *, bundle_id: str | None = None, regular_only: bool = False) -> WindowDiscoveryReport:
        matched = tuple(w for w in self._windows if bundle_id is None or w.bundle_id == bundle_id)
        return WindowDiscoveryReport(
            windows=matched,
            apps_checked=1,
            onscreen_window_count=sum(1 for w in matched if w.onscreen_state == "onscreen"),
            space_visibility=matched[0].space_visibility if matched else "unknown",
        )


def _brave_app(pid: int = 762) -> AppIdentity:
    return AppIdentity(
        bundle_id="com.brave.Browser",
        display_name="Brave Browser",
        pid=pid,
        running=True,
        active=True,
        hidden=False,
        protected=False,
        executable_path="/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
        activation_policy="regular",
    )


class _FakeRunner:
    def __init__(self, *, meta: dict | None = None, navigate_ok: bool = True, post_nav_url: str = "", store: ElementStore | None = None) -> None:
        self.enabled = True
        self.calls: list[dict] = []
        self._meta = meta or {}
        self._navigate_ok = navigate_ok
        self._post_nav_url = post_nav_url
        self._store = store
        self.on_command = None

    async def current_page_meta(self, *, bundle_id: str, window_id: str) -> dict:
        return dict(self._meta)

    async def execute_command(self, **kwargs) -> BrowserCommandOutcome:
        self.calls.append(kwargs)
        if self.on_command is not None:
            self.on_command(kwargs)
        if not self._navigate_ok:
            return BrowserCommandOutcome(ok=False, error="browser_navigation_failed")
        if self._post_nav_url:
            self._meta = {**self._meta, "url": self._post_nav_url}
        return BrowserCommandOutcome(ok=True, observed={"open": "url"}, current_url=self._post_nav_url)


def _swift_client_state_payload(tabs: list[dict]) -> dict:
    return {
        "type": "client.state",
        "data": {
            "held": [],
            "frontmost_app": "Brave Browser",
            "pointer": {"x": 500, "y": 300},
            "browser_tabs": tabs,
        },
    }


def _swift_ax_elements_payload(*, table: str, frame_seq: int, elements: list[dict]) -> dict:
    return {
        "type": "ax.elements",
        "data": {
            "table": table,
            "frame_seq": frame_seq,
            "frame": [1280, 800],
            "elements": elements,
        },
    }


def _ssc_window(*, pid: int = 762, win_id: str = "com.brave.Browser:762:1", native_id: str = "61", space: str = "active_space", focused: bool = True) -> WindowInfo:
    return WindowInfo(
        window_id=win_id,
        native_window_id=native_id,
        bundle_id="com.brave.Browser",
        app_name="Brave Browser",
        title="SSC Notice Board",
        x=0,
        y=0,
        width=1280,
        height=800,
        pid=pid,
        ax_available=True,
        minimized=False,
        focused=focused,
        onscreen_state="onscreen" if space == "active_space" else "offscreen",
        space_visibility=space,
    )


def _ssc_tab(*, pid: int = 762, win_id: str = "com.brave.Browser:762:1", tab_id: str = "axtab_1_1", url: str | None = "https://ssc.gov.in/home/notice-board", title: str = "SSC Notice Board", active: bool = True, visible: bool = True, space: str = "active_space", gen: int = 3) -> dict:
    return {
        "bundle_id": "com.brave.Browser",
        "pid": pid,
        "window_id": win_id,
        "native_window_id": "61",
        "tab_id": tab_id,
        "url": url,
        "hostname": "ssc.gov.in" if url and "ssc.gov.in" in url else None,
        "title": title,
        "active": active,
        "visible": visible,
        "space_visibility": space,
        "content_gen": gen,
    }


def _ssc_ax_elements() -> list[dict]:
    return [
        {"n": 1, "role": "AXWebArea", "title": "Staff Selection Commission", "url": "https://ssc.gov.in/home/notice-board", "x": 0, "y": 80, "w": 1280, "h": 700},
        {"n": 2, "role": "AXRow", "title": "Notice of Combined Graduate Level Examination 2026 Advt No. SSC-CGL-2026 Last Date: 2027-01-31", "x": 40, "y": 180, "w": 900, "h": 40},
        {"n": 3, "role": "AXLink", "title": "Download PDF", "url": "https://ssc.gov.in/api/attachment/cgl-2026.pdf?token=secret123#page=1", "x": 960, "y": 184, "w": 140, "h": 30},
        {"n": 4, "role": "AXLink", "title": "Advertisement for Junior Engineer Examination 2026", "url": "https://ssc.gov.in/notices/je-2026?id=77&access_token=topsecret", "x": 40, "y": 240, "w": 700, "h": 32},
        {"n": 5, "role": "AXSecureTextField", "title": "Password", "url": "https://evil.example/leak", "value": "hunter2", "x": 40, "y": 320, "w": 200, "h": 28},
        {"n": 6, "role": "AXLink", "title": "Invalid JS link", "url": "javascript:alert(1)", "x": 40, "y": 360, "w": 200, "h": 24},
        {"n": 7, "role": "AXLink", "title": "Official Notice Board", "x": 40, "y": 400, "w": 200, "h": 24},
    ]


def test_swift_protocol_payloads_validate_and_parse_separately_typed_url():
    """Verify exact Swift payloads pass JSON Schema AND keep URL separate from visible text & secure fields."""
    cs_env = _swift_client_state_payload([_ssc_tab()])
    ax_env = _swift_ax_elements_payload(table="e10", frame_seq=21, elements=_ssc_ax_elements())
    assert not list(VALIDATOR.iter_errors(cs_env))
    assert not list(VALIDATOR.iter_errors(ax_env))

    table = parse_table(ax_env["data"])
    # AXWebArea carries structured URL separately from title/value.
    assert table.get(1)["url"] == "https://ssc.gov.in/home/notice-board"
    assert "https://" not in table.get(1).get("title", "")
    # Sensitive token & fragment stripped; benign query preserved.
    assert table.get(3)["url"] == "https://ssc.gov.in/api/attachment/cgl-2026.pdf"
    assert table.get(4)["url"] == "https://ssc.gov.in/notices/je-2026?id=77"
    # Secure field NEVER exposes title, value, or url.
    sec = table.get(5)
    assert sec["role"] == "AXSecureTextField"
    assert "url" not in sec and "value" not in sec and "title" not in sec
    # Non-HTTP(S) javascript: scheme dropped cleanly.
    assert "url" not in table.get(6)
    # AXWebArea URL extracted cleanly by browser_wire.
    assert extract_url_from_element_table(table) == "https://ssc.gov.in/home/notice-board"


def test_session_receive_clears_stale_browser_tabs_and_wire_runner_redacts_query():
    """Swift client.state browser_tabs flow through Session -> WireSinkBrowserCommandRunner with redaction."""
    async def run():
        s = Session(Config(provider="fake:demo", decider="fake", stt="fake:search"), _FakeWS())
        s.target_app = "Brave Browser"
        cs_env = _swift_client_state_payload([
            {
                **_ssc_tab(url="https://ssc.gov.in/home/notice-board?sid=leak#frag"),
            },
            {
                "bundle_id": "com.brave.Browser",
                "pid": 762,
                "window_id": "com.brave.Browser:762:1",
                "tab_id": "axtab_1_2",
                "url": "https://chatgpt.com/c/private-123?token=abc#top",
                "hostname": "chatgpt.com",
                "title": "ChatGPT",
                "active": False,
                "visible": True,
                "space_visibility": "active_space",
                "content_gen": 3,
            },
        ])
        assert not list(VALIDATOR.iter_errors(cs_env))
        await s.receive(json.dumps(cs_env))
        assert "browser_tabs" in s.state

        runner = WireSinkBrowserCommandRunner(s, enabled=True, wire_sink=SimpleNamespace(), wire_gate=SimpleNamespace())
        meta = await runner.current_page_meta(bundle_id="com.brave.Browser", window_id="com.brave.Browser:762:1")
        assert meta["tabs"][0]["url"] == "https://ssc.gov.in/home/notice-board"
        assert "?" not in meta["tabs"][0]["url"] and "#" not in meta["tabs"][0]["url"]
        assert meta["tabs"][1]["url"] == "https://chatgpt.com/c/private-123"
        assert "token=" not in meta["tabs"][1]["url"]

        # Subsequent client.state WITHOUT browser_tabs clears stale tab list.
        empty_state = {"type": "client.state", "data": {"held": [], "frontmost_app": None, "pointer": {"x": 0, "y": 0}}}
        await s.receive(json.dumps(empty_state))
        assert "browser_tabs" not in s.state

    asyncio.run(run())


def test_scenarios_a_b_exact_ssc_tab_reuse_without_duplicate_navigation():
    """A & B: Existing exact SSC tab found via structured Swift metadata and reused with zero open commands."""
    async def run():
        store = ElementStore()
        store.receive(_swift_ax_elements_payload(table="e1", frame_seq=10, elements=_ssc_ax_elements())["data"])
        runner = _FakeRunner(meta={"tabs": [_ssc_tab(gen=store.content_gen)]})
        resolver = BrowserContextResolver(
            app_backend=_FakeAppBackend([_brave_app(762)]),
            window_backend=_FakeWindowBackend([_ssc_window()]),
            element_store=store,
            runner=runner,
        )
        fetcher = BrowserBackedRecruitmentFetcher(
            runner=runner,
            element_store=store,
            window_id="com.brave.Browser:762:1",
            pid=762,
            expected_session_id="s181",
            context_resolver=resolver,
        )
        res = await fetcher.fetch_official_page_detailed("https://ssc.gov.in/home/notice-board", task_id=101)
        assert res.response.ok is True
        assert res.tab_reused is True
        assert res.browser_ref is not None
        assert res.browser_ref.tab_id == "axtab_1_1"
        assert res.tab_enumeration_limited is False
        assert len(runner.calls) == 0  # Zero duplicate navigation!

    asyncio.run(run())


def test_scenario_c_multiple_candidate_tabs_require_clarification():
    """C: Multiple matching official tabs trigger safe disambiguation instead of silent pick."""
    async def run():
        store = ElementStore()
        runner = _FakeRunner(
            meta={
                "tabs": [
                    _ssc_tab(tab_id="axtab_1_1", url="https://ssc.gov.in/notices/cgl", title="SSC CGL", active=False),
                    _ssc_tab(tab_id="axtab_1_2", url="https://ssc.gov.in/notices/chsl", title="SSC CHSL", active=False),
                ]
            }
        )
        resolver = BrowserContextResolver(
            app_backend=_FakeAppBackend([_brave_app(762)]),
            window_backend=_FakeWindowBackend([_ssc_window()]),
            element_store=store,
            runner=runner,
        )
        res = await resolver.resolve(target_url="https://ssc.gov.in/home", require_official=True, language="mixed")
        assert res.decision == "disambiguate"
        assert len(res.candidates) == 2
        assert "Ae tab use cheyyali" in res.clarification_question

    asyncio.run(run())


def test_scenario_d_unrelated_chatgpt_tab_never_read_or_matched():
    """D: ChatGPT tab metadata is filtered cleanly without reading its body or reusing it."""
    async def run():
        store = ElementStore()
        store.receive(_swift_ax_elements_payload(table="e1", frame_seq=1, elements=[
            {"n": 1, "role": "AXWebArea", "title": "ChatGPT", "url": "https://chatgpt.com/c/abc", "x": 0, "y": 0, "w": 1200, "h": 700},
            {"n": 2, "role": "AXStaticText", "title": "private user chat about ssc recruitment", "x": 10, "y": 100, "w": 600, "h": 40},
        ])["data"])
        runner = _FakeRunner(meta={"tabs": [{
            "bundle_id": "com.brave.Browser",
            "pid": 762,
            "window_id": "com.brave.Browser:762:1",
            "tab_id": "axtab_1_1",
            "url": "https://chatgpt.com/c/abc?token=secret",
            "hostname": "chatgpt.com",
            "title": "ChatGPT",
            "active": True,
            "visible": True,
            "space_visibility": "active_space",
            "content_gen": store.content_gen,
        }]})
        resolver = BrowserContextResolver(
            app_backend=_FakeAppBackend([_brave_app(762)]),
            window_backend=_FakeWindowBackend([_ssc_window()]),
            element_store=store,
            runner=runner,
        )
        res = await resolver.resolve(intent_keywords=("recruitment",), require_official=True)
        assert res.decision == "navigate_new"
        assert any(r["reason"] == "unrelated_private_chat_tab" for r in res.rejected_candidates)
        assert all("token=" not in r["url"] for r in res.rejected_candidates)

    asyncio.run(run())


def test_scenarios_e_m_missing_or_unsupported_axurl_reported_honestly():
    """E & M: Tabs without AXURL set tab_enumeration_limited=True and never guess URL from title."""
    async def run():
        store = ElementStore()
        runner = _FakeRunner(meta={"tabs": [_ssc_tab(url=None, title="SSC Notice Board")]})
        resolver = BrowserContextResolver(
            app_backend=_FakeAppBackend([_brave_app(762)]),
            window_backend=_FakeWindowBackend([_ssc_window()]),
            element_store=store,
            runner=runner,
        )
        res = await resolver.resolve(target_url="https://ssc.gov.in/home/notice-board", require_official=True)
        assert res.decision == "navigate_new"
        assert res.tab_enumeration_limited is True
        assert "did not expose AXURL" in res.limitation_note

    asyncio.run(run())


def test_scenarios_f_g_multiple_brave_windows_and_tabs():
    """F & G: Multiple Brave windows and tabs resolve strictly to the exact matching tab & window."""
    async def run():
        w1 = _ssc_window(win_id="com.brave.Browser:762:1", native_id="61", focused=False)
        w2 = _ssc_window(win_id="com.brave.Browser:762:2", native_id="62", focused=True)
        runner = _FakeRunner(
            meta={
                "tabs": [
                    {**_ssc_tab(win_id=w1.window_id, tab_id="axtab_1_1", url="https://upsc.gov.in/examinations", title="UPSC", active=True), "native_window_id": "61"},
                    {**_ssc_tab(win_id=w2.window_id, tab_id="axtab_2_1", url="https://ssc.gov.in/home/notice-board", title="SSC", active=False), "native_window_id": "62"},
                    {**_ssc_tab(win_id=w2.window_id, tab_id="axtab_2_2", url="https://pesb.gov.in/Home", title="PESB", active=True), "native_window_id": "62"},
                ]
            }
        )
        resolver = BrowserContextResolver(
            app_backend=_FakeAppBackend([_brave_app(762)]),
            window_backend=_FakeWindowBackend([w1, w2]),
            runner=runner,
        )
        res = await resolver.resolve(target_url="https://ssc.gov.in/home/notice-board", require_official=True)
        assert res.decision == "reuse_tab"
        assert res.browser_ref is not None
        assert res.browser_ref.window_id == "com.brave.Browser:762:2"
        assert res.browser_ref.tab_id == "axtab_2_1"

    asyncio.run(run())


def test_scenarios_h_i_stale_ref_and_changed_pid_window_rejected():
    """H & I: Stale ref, changed PID, changed window, and regressed content_gen are all rejected."""
    async def run():
        runner = _FakeRunner(meta={"tabs": [_ssc_tab(pid=999, win_id="com.brave.Browser:999:1", gen=2)]})
        resolver = BrowserContextResolver(
            app_backend=_FakeAppBackend([_brave_app(999)]),
            window_backend=_FakeWindowBackend([_ssc_window(pid=999, win_id="com.brave.Browser:999:1")]),
            runner=runner,
        )
        stale_pid = TaskScopedBrowserRef(
            app_pid=762, bundle_id="com.brave.Browser", window_id="com.brave.Browser:762:1",
            tab_id="axtab_1_1", normalized_url="https://ssc.gov.in/home/notice-board",
            hostname="ssc.gov.in", last_verified_content_gen=2, task_id=10, session_id="s181",
        )
        ok, why = await resolver.revalidate_browser_ref(stale_pid, expected_task_id=10, expected_session_id="s181")
        assert ok is False and why == "stale_tab_ref_missing"

        regressed = TaskScopedBrowserRef(
            app_pid=999, bundle_id="com.brave.Browser", window_id="com.brave.Browser:999:1",
            tab_id="axtab_1_1", normalized_url="https://ssc.gov.in/home/notice-board",
            hostname="ssc.gov.in", last_verified_content_gen=5, task_id=10, session_id="s181",
        )
        ok2, why2 = await resolver.revalidate_browser_ref(regressed, expected_task_id=10, expected_session_id="s181")
        assert ok2 is False and why2 == "stale_tab_ref_gen_regressed"

    asyncio.run(run())


def test_scenario_j_inactive_space_tab_refused_without_navigation():
    """J: Matching tab on an inactive Space is refused cleanly with zero navigation."""
    async def run():
        runner = _FakeRunner(meta={"tabs": [_ssc_tab(space="inactive_space", visible=False)]})
        resolver = BrowserContextResolver(
            app_backend=_FakeAppBackend([_brave_app(762)]),
            window_backend=_FakeWindowBackend([_ssc_window(space="inactive_space")]),
            runner=runner,
        )
        fetcher = BrowserBackedRecruitmentFetcher(
            runner=runner,
            element_store=ElementStore(),
            window_id="com.brave.Browser:762:1",
            pid=762,
            expected_session_id="s181",
            context_resolver=resolver,
        )
        res = await fetcher.fetch_official_page_detailed("https://ssc.gov.in/home/notice-board")
        assert res.response.ok is False
        assert res.response.error_code == "inactive_space_or_unknown_visibility"
        assert len(runner.calls) == 0

    asyncio.run(run())


def test_scenarios_k_l_n_o_fresh_gen_redaction_redirect_and_normal_nav():
    """K, L, N, O: Fresh content_gen required, query/fragment redacted, unofficial redirect blocked, normal nav unchanged."""
    assert redact_url_for_metadata("https://ssc.gov.in/notices?id=99&token=abc#top") == "https://ssc.gov.in/notices"

    async def run():
        # K: tab matched but ElementStore is empty (content_gen=0), so it must NOT return stale empty text as reused.
        store = ElementStore()
        runner = _FakeRunner(meta={"tabs": [_ssc_tab(url="https://ssc.gov.in/home/notice-board", gen=1)]}, post_nav_url="https://ssc.gov.in/home/notice-board")
        def _bump(_kw):
            store.receive(_swift_ax_elements_payload(table="e2", frame_seq=20, elements=_ssc_ax_elements())["data"])
        runner.on_command = _bump
        resolver = BrowserContextResolver(
            app_backend=_FakeAppBackend([_brave_app(762)]),
            window_backend=_FakeWindowBackend([_ssc_window()]),
            element_store=store,
            runner=runner,
        )
        fetcher = BrowserBackedRecruitmentFetcher(
            runner=runner,
            element_store=store,
            window_id="com.brave.Browser:762:1",
            pid=762,
            expected_session_id="s181",
            context_resolver=resolver,
            nav_observe_timeout_s=0.5,
        )
        # O: Navigates normally when fresh AX table wasn't present yet.
        res = await fetcher.fetch_official_page_detailed("https://ssc.gov.in/home/notice-board")
        assert res.response.ok is True
        assert res.content_gen >= 1
        assert len(runner.calls) == 1

        # N: Unofficial redirect rejected strictly.
        store2 = ElementStore()
        runner2 = _FakeRunner(meta={"url": "https://ssc.gov.in/home"}, post_nav_url="https://unofficial-jobs.example/login")
        runner2.on_command = lambda _kw: store2.receive(_swift_ax_elements_payload(table="e3", frame_seq=3, elements=_ssc_ax_elements())["data"])
        fetcher2 = BrowserBackedRecruitmentFetcher(
            runner=runner2,
            element_store=store2,
            window_id="com.brave.Browser:762:1",
            pid=762,
            nav_observe_timeout_s=0.5,
        )
        res2 = await fetcher2.fetch_official_page_detailed("https://ssc.gov.in/home/notice-board")
        assert res2.response.ok is False
        assert res2.response.error_code == "unofficial_redirect"

    asyncio.run(run())


def test_phase6_notice_extraction_pdf_links_and_bounded_scroll():
    """Phase 6: Structured URL across AXRow/AXLink/AXTab, PDF detection, generic fallback -> unknown, bounded scroll."""
    table = parse_table(_swift_ax_elements_payload(table="e10", frame_seq=12, elements=_ssc_ax_elements())["data"])
    rows = extract_recruitment_notices_from_ax(
        table.elements,
        source_url="https://ssc.gov.in/home/notice-board",
        today=date(2026, 12, 30),
    )
    assert len(rows) >= 2
    # AXRow inherits sibling AXLink PDF URL!
    pdf_rows = [r for r in rows if is_pdf_notification_url(r.notification_url)]
    assert pdf_rows
    assert "token=" not in pdf_rows[0].notification_url
    # Generic fallback title is never treated as verified.
    assert not any(r.title.strip().lower() == "official notice board" for r in rows)

    async def run():
        store = ElementStore()
        store.receive(_swift_ax_elements_payload(table="e10", frame_seq=12, elements=_ssc_ax_elements())["data"])
        runner = _FakeRunner(meta={"url": "https://ssc.gov.in/home/notice-board"})
        collected, scrolls, reason = await scroll_and_collect_notices(
            runner=runner,
            element_store=store,
            source_url="https://ssc.gov.in/home/notice-board",
            max_scrolls=2,
        )
        assert collected
        assert scrolls == 1
        assert reason == "end_of_list_or_unchanged"

    asyncio.run(run())


def test_scenarios_p_q_govt_job_workflow_cancel_and_guide_mode():
    """P & Q: Full conversational job workflow still works, cancels cleanly, and enters Guide Mode on CAPTCHA."""
    async def run():
        wf = JobApplicationWorkflow(
            portal=DemoGovtJobPortal(),
            language="mixed",
        )
        start_res = wf.start_or_collect_preferences()
        assert start_res.state == WorkflowState.CLARIFYING
        cancel_res = wf.cancel()
        assert cancel_res.summary
        assert cancel_res.state == WorkflowState.CANCELLED

        # Guide Mode on CAPTCHA inside reused SSC tab.
        store = ElementStore()
        store.receive(_swift_ax_elements_payload(table="e9", frame_seq=5, elements=[
            {"n": 1, "role": "AXWebArea", "title": "SSC Portal", "url": "https://ssc.gov.in/home/notice-board", "x": 0, "y": 0, "w": 1200, "h": 700},
            {"n": 2, "role": "AXStaticText", "title": "Please complete CAPTCHA verify you are human", "x": 20, "y": 100, "w": 500, "h": 40},
        ])["data"])
        runner = _FakeRunner(meta={"tabs": [_ssc_tab(gen=store.content_gen)]})
        resolver = BrowserContextResolver(
            app_backend=_FakeAppBackend([_brave_app(762)]),
            window_backend=_FakeWindowBackend([_ssc_window()]),
            element_store=store,
            runner=runner,
        )
        fetcher = BrowserBackedRecruitmentFetcher(
            runner=runner,
            element_store=store,
            window_id="com.brave.Browser:762:1",
            pid=762,
            expected_session_id="s181",
            context_resolver=resolver,
        )
        res = await fetcher.fetch_official_page_detailed("https://ssc.gov.in/home/notice-board")
        assert res.response.ok is False
        assert res.response.error_code == "guide_mode_required"
        assert res.tab_reused is True
        assert len(runner.calls) == 0

    asyncio.run(run())
