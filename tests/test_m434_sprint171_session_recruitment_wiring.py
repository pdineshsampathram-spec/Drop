"""Offline integration tests for DROP Sprint 1.7.1:
Session Control + Browser Recruitment Wiring.

Zero live browser navigation, zero external network requests, zero restarts.
Verifies startup wiring, disabled-by-default behavior, `recruitment_discover`
control restrictions, Active-Space safety, stale re-grounding, cancellation,
and timeout handling.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from freefall.automation.tools.backends import AppIdentity, WindowDiscoveryReport, WindowInfo
from freefall.automation.tools.browser import BrowserCommandOutcome
from freefall.config import Config
from freefall.server.session import Session
from freefall.tasks import TaskStore


class _FakeAppBackend:
    def __init__(self, *, enabled: bool = True, apps: list[AppIdentity] | None = None) -> None:
        self.enabled = enabled
        self._apps = apps if apps is not None else [
            AppIdentity(
                bundle_id="com.brave.Browser",
                display_name="Brave Browser",
                pid=762,
                running=True,
                active=True,
                hidden=False,
                protected=False,
                executable_path="/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
                activation_policy="regular",
            )
        ]

    async def list_apps(self) -> list[AppIdentity]:
        return list(self._apps)


class _FakeWindowBackend:
    def __init__(
        self,
        *,
        enabled: bool = True,
        onscreen_state: str = "onscreen",
        space_visibility: str = "active_space",
        permission_blocked: bool = False,
        windows_empty: bool = False,
    ) -> None:
        self.enabled = enabled
        self.allow_mutations = False
        self._onscreen_state = onscreen_state
        self._space_visibility = space_visibility
        self._permission_blocked = permission_blocked
        self._windows_empty = windows_empty

    async def list_windows_report(self, *, bundle_id: str | None = None, regular_only: bool = False) -> WindowDiscoveryReport:
        if self._permission_blocked:
            return WindowDiscoveryReport(windows=(), permission_blocked=True, error_code="permission_blocked")
        if self._windows_empty:
            return WindowDiscoveryReport(windows=(), apps_checked=1, space_visibility="unknown")
        win = WindowInfo(
            window_id="com.brave.Browser:762:0",
            bundle_id="com.brave.Browser",
            app_name="Brave Browser",
            title="Notice Board - Brave",
            x=0,
            y=0,
            width=1280,
            height=800,
            ax_available=True,
            focused=True,
            minimized=False,
            pid=762,
            onscreen_state=self._onscreen_state,
            space_visibility=self._space_visibility,
        )
        return WindowDiscoveryReport(
            windows=(win,),
            apps_checked=1,
            onscreen_window_count=1 if self._onscreen_state == "onscreen" else 0,
            space_visibility=self._space_visibility,
        )


class _FakeSessionRunner:
    def __init__(
        self,
        session: Session,
        *,
        enabled: bool = True,
        pages: dict[str, dict[str, Any]] | None = None,
        fail_first_stale: bool = False,
        delay_s: float = 0.0,
    ) -> None:
        self.session = session
        self.enabled = enabled
        self.invalidated = False
        self.wire_sink = None
        self.wire_gate = None
        self._pages = pages or {}
        self._fail_first_stale = fail_first_stale
        self._stale_once = False
        self._delay_s = delay_s
        self._seq = 1
        self._current_url = "about:blank"
        self._current_title = ""
        self.executed: list[str] = []

    async def execute_command(self, *, command, bundle_id, window_id, pid, mode, confirmed, cancel):
        cancel.check()
        self.executed.append(command.raw)
        assert confirmed is False
        assert command.verb == "open"  # Never mutating form/upload/pay/submit verbs!
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
            cancel.check()
        if self._fail_first_stale and not self._stale_once:
            self._stale_once = True
            return BrowserCommandOutcome(ok=False, error="stale_target: table stale")
        url = str(command.args.get("text") or "").strip().strip('"')
        spec = self._pages.get(url)
        if spec is None:
            return BrowserCommandOutcome(ok=False, error="page_not_found")
        self._current_url = spec.get("final_url", url)
        self._current_title = spec.get("title", "")
        self._seq += 1
        self.session.elements.receive(
            {
                "table": f"t{self._seq}",
                "frame_seq": self._seq,
                "frame": [1280, 800],
                "elements": spec.get("elements", []),
            }
        )
        return BrowserCommandOutcome(ok=True, current_url=self._current_url, page_title=self._current_title)

    async def current_page_meta(self, *, bundle_id, window_id):
        return {"url": self._current_url, "title": self._current_title}


def _make_session(
    tmp_path: Path,
    *,
    web_research_enabled: bool = True,
    browser_runner_enabled: bool = True,
    mode: str = "background",
    app_backend=None,
    window_backend=None,
    pages=None,
    fail_first_stale: bool = False,
    delay_s: float = 0.0,
) -> tuple[Session, TaskStore, _FakeSessionRunner | None]:
    store = TaskStore(tmp_path / "s171.sqlite", persist_goals=False)
    cfg = Config(
        free_tier_only=True,
        stt="off",
        decider="local",
        provider="fake:scripted",
        web_research_enabled=web_research_enabled,
        browser_runner_enabled=browser_runner_enabled,
        browser_native_discovery_enabled=True,
    )
    holder: dict[str, _FakeSessionRunner] = {}

    def _factory(s: Session):
        r = _FakeSessionRunner(s, pages=pages, fail_first_stale=fail_first_stale, delay_s=delay_s)
        holder["runner"] = r
        return r

    session = Session(cfg, ws=None, task_store=store, browser_runner_factory=_factory)
    session.mode = mode
    session.target_app = "com.brave.Browser"
    if browser_runner_enabled:
        session.attach_browser_runner(
            enabled=True,
            enable_native_discovery=True,
            app_backend=app_backend if app_backend is not None else _FakeAppBackend(),
            window_backend=window_backend if window_backend is not None else _FakeWindowBackend(),
        )
    return session, store, holder.get("runner")


def test_startup_wiring_and_disabled_by_default(tmp_path: Path) -> None:
    async def run():
        # Disabled when web_research_enabled=False
        s_off, db_off, _ = _make_session(tmp_path / "off", web_research_enabled=False, browser_runner_enabled=True)
        try:
            assert s_off._job_discovery_adapter is None
            res = await s_off.call("recruitment_discover", url="https://ssc.gov.in/home/notice-board")
            assert res["ok"] is False and res["error_code"] == "web_research_disabled"
        finally:
            await s_off.close()
            db_off.close()

        # Disabled when browser_runner_enabled=False
        s_nobr, db_nobr, _ = _make_session(tmp_path / "nobr", web_research_enabled=True, browser_runner_enabled=False)
        try:
            assert s_nobr._job_discovery_adapter is None
            res = await s_nobr.call("recruitment_discover", url="https://ssc.gov.in/home/notice-board")
            assert res["ok"] is False and res["error_code"] == "browser_runner_disabled"
        finally:
            await s_nobr.close()
            db_nobr.close()

        # Enabled when BOTH flags True -> wires real BrowserRunner + ElementStore + read-only registry!
        s_on, db_on, runner = _make_session(tmp_path / "on", web_research_enabled=True, browser_runner_enabled=True)
        try:
            assert runner is not None
            assert s_on._job_discovery_adapter is not None
            assert s_on._recruitment_browser_fetcher is not None
            assert s_on._recruitment_browser_fetcher._runner is runner
            assert s_on._recruitment_browser_fetcher._element_store is s_on.elements
            # Verify ONLY read-only research tools exist on recruitment registry (zero mutation tools!).
            tool_ids = {spec.tool_id for spec in s_on._recruitment_registry.list_specs()}
            assert tool_ids == {"web.search", "web.fetch_page"}
        finally:
            await s_on.close()
            db_on.close()

    asyncio.run(run())


def test_recruitment_discover_dispatch_validation_and_reground(tmp_path: Path) -> None:
    async def run():
        url = "https://ssc.gov.in/home/notice-board"
        pages = {
            url: {
                "title": "SSC Notice Board",
                "final_url": url,
                "elements": [
                    {"n": 1, "role": "AXStaticText", "title": "Staff Selection Commission Notification No. SSC-171", "x": 10, "y": 10, "w": 500, "h": 30},
                    {"n": 2, "role": "AXStaticText", "title": "Published 01/12/2026. Last date 31 March 2027. Qualification: Graduate degree. Age limit 18 to 30 years.", "x": 10, "y": 50, "w": 600, "h": 30},
                    {"n": 3, "role": "AXLink", "title": "Notice link https://ssc.gov.in/notices/ssc-171", "x": 10, "y": 90, "w": 400, "h": 30},
                ],
            }
        }
        s, db, runner = _make_session(tmp_path, pages=pages, fail_first_stale=True)
        try:
            # Unexpected args (arbitrary command injection!) strictly rejected.
            bad_arg = await s.call("recruitment_discover", url=url, command_line="click #1")
            assert bad_arg["ok"] is False and bad_arg["error_code"] == "invalid_argument"

            # Non-HTTPS, private IP, unofficial, and spoofed domains strictly rejected.
            for bad_url, exp_code in [
                ("http://ssc.gov.in/home/notice-board", "unsafe_url"),
                ("https://127.0.0.1/admin", "unsafe_url"),
                ("https://free-jobs-blog.example.com/ssc", "unofficial_domain"),
                ("https://gov.in.evil.com/ssc", "unofficial_domain"),
                ("https://fakegov.in/ssc", "unofficial_domain"),
            ]:
                r_bad = await s.call("recruitment_discover", url=bad_url)
                assert r_bad["ok"] is False and r_bad["error_code"] == exp_code, (bad_url, r_bad)
            assert runner is not None and runner.executed == []

            # Session mismatch rejected.
            r_sm = await s.call("recruitment_discover", url=url, session_id="other_session")
            assert r_sm["ok"] is False and r_sm["error_code"] == "session_mismatch"

            # Valid call succeeds after stale-target re-grounding and preserves task/session identity!
            r_ok = await s.call("recruitment_discover", url=url, task_id=171)
            assert r_ok["ok"] is True
            assert r_ok["final_hostname"] == "ssc.gov.in"
            assert r_ok["task_id"] == 171
            assert r_ok["session_id"] == s.id
            assert r_ok["regrounded"] is True
            assert r_ok["retrieval_method"] == "browser_ax"
            assert r_ok["notification"]["notification_number"] == "SSC-171"
            assert r_ok["notification"]["deadline"] == "2027-03-31"
            assert r_ok["notification"]["age_cutoff_date"] == "unknown"
            assert "https://ssc.gov.in/notices/ssc-171" in r_ok["links"]
        finally:
            await s.close()
            db.close()

    asyncio.run(run())


def test_active_space_safety_and_timeout(tmp_path: Path) -> None:
    async def run():
        url = "https://ssc.gov.in/home/notice-board"

        # 1. Unknown visibility refused!
        s_unk, db_unk, r_unk = _make_session(
            tmp_path / "unk",
            window_backend=_FakeWindowBackend(onscreen_state="unknown", space_visibility="unknown"),
        )
        try:
            res = await s_unk.call("recruitment_discover", url=url)
            assert res["ok"] is False and res["error_code"] == "inactive_space_or_unknown_visibility"
            assert "active Desktop Space" in res["message"]
            assert r_unk is not None and r_unk.executed == []
        finally:
            await s_unk.close()
            db_unk.close()

        # 2. Inactive Space refused!
        s_ina, db_ina, r_ina = _make_session(
            tmp_path / "ina",
            window_backend=_FakeWindowBackend(onscreen_state="offscreen", space_visibility="inactive_space"),
        )
        try:
            res = await s_ina.call("recruitment_discover", url=url)
            assert res["ok"] is False and res["error_code"] == "inactive_space_or_unknown_visibility"
            assert r_ina is not None and r_ina.executed == []
        finally:
            await s_ina.close()
            db_ina.close()

        # 3. Timeout respected cleanly!
        s_to, db_to, _ = _make_session(tmp_path / "to", delay_s=0.4)
        try:
            res = await s_to.call("recruitment_discover", url=url, timeout_s=0.1)
            assert res["ok"] is False and res["error_code"] == "timeout"
            assert s_to._browser_cancel is None
        finally:
            await s_to.close()
            db_to.close()

        # 4. Missing native window integration refused cleanly!
        s_no_nat, db_no_nat, _ = _make_session(
            tmp_path / "nonat",
            window_backend=_FakeWindowBackend(enabled=False),
        )
        try:
            res = await s_no_nat.call("recruitment_discover", url=url)
            assert res["ok"] is False and res["error_code"] == "native_discovery_disabled"
        finally:
            await s_no_nat.close()
            db_no_nat.close()

        # 5. Cancellation during live read-only navigation stops cleanly!
        s_can, db_can, _ = _make_session(tmp_path / "can", delay_s=0.5)
        try:
            task = asyncio.create_task(s_can.call("recruitment_discover", url=url, timeout_s=5.0))
            await asyncio.sleep(0.05)
            assert s_can._browser_cancel is not None
            s_can._browser_cancel.cancel("user_cancelled")
            res = await task
            assert res["ok"] is False and res["error_code"] == "cancelled"
            assert s_can._browser_cancel is None
        finally:
            await s_can.close()
            db_can.close()

        # 6. dry-run and guide modes refuse live browser navigation!
        for bad_mode, exp_err in [("dry-run", "dry_run_mode"), ("guide", "guide_mode_refused")]:
            s_m, db_m, _ = _make_session(tmp_path / f"mode_{bad_mode}", mode=bad_mode)
            try:
                res = await s_m.call("recruitment_discover", url=url)
                assert res["ok"] is False and res["error_code"] == exp_err
            finally:
                await s_m.close()
                db_m.close()

    asyncio.run(run())
