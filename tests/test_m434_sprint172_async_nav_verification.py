"""Focused offline regression tests for DROP Sprint 1.7.2:
Async Browser Navigation Completion & Redirect Verification.

Covers scenarios A through H strictly offline (zero live browser navigation,
zero external network requests, zero restarts).
"""

from __future__ import annotations

import asyncio
from datetime import date
from typing import Any

import pytest

from freefall.automation.contracts import CancellationError, CancellationToken
from freefall.automation.job_application import (
    BrowserBackedRecruitmentFetcher,
    is_official_govt_domain,
)
from freefall.automation.tools.browser import BrowserCommandOutcome
from freefall.elements import ElementStore
from freefall.safety.validators import validate_safe_url


class _DelayedBrowserRunner:
    """Simulates macOS `open` returning immediately while browser URL & AX update later."""

    def __init__(
        self,
        *,
        store: ElementStore,
        initial_url: str = "https://chatgpt.com/c/existing-tab",
        initial_title: str = "ChatGPT",
        window_id: str = "win_target",
        pid: int = 762,
        report_window_identity: bool = True,
        on_open=None,
    ) -> None:
        self.enabled = True
        self._store = store
        self.url = initial_url
        self.title = initial_title
        self.window_id = window_id
        self.pid = pid
        self._report_window_identity = report_window_identity
        self._on_open = on_open
        self._seq = 1
        self._bg_tasks: list[asyncio.Task[Any]] = []
        # Seed pre-navigation table (gen=1)
        self._store.receive(
            {
                "table": "pre_t1",
                "frame_seq": 1,
                "frame": [1280, 800],
                "elements": [{"n": 1, "role": "AXTextArea", "title": "Ask ChatGPT", "x": 10, "y": 10, "w": 200, "h": 40}],
            }
        )

    def publish_page(self, *, url: str, title: str, elements: list[dict[str, Any]], window_id: str | None = None, pid: int | None = None) -> None:
        if window_id is not None:
            self.window_id = window_id
        if pid is not None:
            self.pid = pid
        self.url = url
        self.title = title
        self._seq += 1
        self._store.receive(
            {
                "table": f"t{self._seq}",
                "frame_seq": self._seq,
                "frame": [1280, 800],
                "elements": elements,
            }
        )

    async def execute_command(self, *, command, bundle_id, window_id, pid, mode, confirmed, cancel):
        cancel.check()
        if self._on_open is not None:
            t = asyncio.create_task(self._on_open(self))
            self._bg_tasks.append(t)
        # Immediately return old pre-navigation URL (reproduces real macOS live race!).
        return BrowserCommandOutcome(ok=True, current_url=self.url, page_title=self.title)

    async def current_page_meta(self, *, bundle_id, window_id):
        meta: dict[str, Any] = {"url": self.url, "title": self.title}
        if self._report_window_identity:
            meta["window_id"] = self.window_id
            meta["pid"] = self.pid
        return meta

    async def cleanup(self) -> None:
        for t in self._bg_tasks:
            if not t.done():
                t.cancel()
        if self._bg_tasks:
            await asyncio.gather(*self._bg_tasks, return_exceptions=True)


def test_a_delayed_navigation_waits_for_fresh_official_page() -> None:
    async def run():
        store = ElementStore()
        target = "https://ssc.gov.in/home/notice-board"

        async def _delayed_update(r: _DelayedBrowserRunner) -> None:
            await asyncio.sleep(0.08)
            r.publish_page(
                url=target,
                title="Notice Boards | SSC",
                elements=[
                    {"n": 1, "role": "AXStaticText", "title": "Staff Selection Commission Notification No. SSC-172", "x": 10, "y": 10, "w": 500, "h": 30},
                    {"n": 2, "role": "AXStaticText", "title": "Published 01/12/2026. Last date 31 March 2027. Qualification: Graduate degree.", "x": 10, "y": 50, "w": 500, "h": 30},
                ],
            )

        runner = _DelayedBrowserRunner(store=store, on_open=_delayed_update)
        try:
            bf = BrowserBackedRecruitmentFetcher(
                runner=runner,
                element_store=store,
                bundle_id="com.brave.Browser",
                window_id="win_target",
                pid=762,
                nav_observe_timeout_s=1.0,
                nav_poll_interval_s=0.02,
            )
            res = await bf.fetch_official_page_detailed(target, task_id=172)
            assert res.response.ok is True
            assert res.response.final_url == target
            assert res.content_gen >= 2
            assert res.task_id == 172
            assert "SSC-172" in res.response.body.decode("utf-8")
        finally:
            await runner.cleanup()

    asyncio.run(run())


def test_b_genuine_external_redirect_still_rejected() -> None:
    async def run():
        store = ElementStore()

        async def _external_redirect(r: _DelayedBrowserRunner) -> None:
            await asyncio.sleep(0.04)
            r.publish_page(
                url="https://external-phish.example.com/login",
                title="Login",
                elements=[{"n": 1, "role": "AXStaticText", "title": "fake login", "x": 10, "y": 10, "w": 200, "h": 30}],
            )

        runner = _DelayedBrowserRunner(store=store, initial_url="https://ssc.gov.in/", on_open=_external_redirect)
        try:
            bf = BrowserBackedRecruitmentFetcher(
                runner=runner,
                element_store=store,
                window_id="win_target",
                pid=762,
                nav_observe_timeout_s=0.5,
                nav_poll_interval_s=0.02,
            )
            res = await bf.fetch_official_page_detailed("https://ssc.gov.in/home/notice-board")
            assert res.response.ok is False
            assert res.response.error_code == "unofficial_redirect"
            assert "external-phish.example.com" in res.response.final_url
        finally:
            await runner.cleanup()

    asyncio.run(run())


def test_c_no_navigation_returns_navigation_observation_timeout() -> None:
    async def run():
        store = ElementStore()
        runner = _DelayedBrowserRunner(store=store, initial_url="https://chatgpt.com/c/existing-tab")
        try:
            bf = BrowserBackedRecruitmentFetcher(
                runner=runner,
                element_store=store,
                window_id="win_target",
                pid=762,
                nav_observe_timeout_s=0.15,
                nav_poll_interval_s=0.02,
            )
            res = await bf.fetch_official_page_detailed("https://ssc.gov.in/home/notice-board")
            assert res.response.ok is False
            # Must NOT misclassify pre-navigation chatgpt.com as an external redirect!
            assert res.response.error_code == "navigation_observation_timeout"
        finally:
            await runner.cleanup()

    asyncio.run(run())


def test_d_partial_navigation_url_without_gen_refused() -> None:
    async def run():
        store = ElementStore()

        async def _url_only(r: _DelayedBrowserRunner) -> None:
            await asyncio.sleep(0.03)
            r.url = "https://ssc.gov.in/home/notice-board"  # AX table NOT updated!

        runner = _DelayedBrowserRunner(store=store, on_open=_url_only)
        try:
            bf = BrowserBackedRecruitmentFetcher(
                runner=runner,
                element_store=store,
                window_id="win_target",
                pid=762,
                nav_observe_timeout_s=0.15,
                nav_poll_interval_s=0.02,
            )
            res = await bf.fetch_official_page_detailed("https://ssc.gov.in/home/notice-board")
            assert res.response.ok is False
            assert res.response.error_code == "stale_accessibility_snapshot"
        finally:
            await runner.cleanup()

    asyncio.run(run())


def test_e_gen_changes_without_url_change_refused() -> None:
    async def run():
        store = ElementStore()

        async def _gen_only(r: _DelayedBrowserRunner) -> None:
            await asyncio.sleep(0.03)
            r.publish_page(
                url="https://chatgpt.com/c/existing-tab",  # Same old URL!
                title="ChatGPT updated",
                elements=[{"n": 1, "role": "AXStaticText", "title": "unrelated content", "x": 10, "y": 10, "w": 200, "h": 30}],
            )

        runner = _DelayedBrowserRunner(store=store, initial_url="https://chatgpt.com/c/existing-tab", on_open=_gen_only)
        try:
            bf = BrowserBackedRecruitmentFetcher(
                runner=runner,
                element_store=store,
                window_id="win_target",
                pid=762,
                nav_observe_timeout_s=0.15,
                nav_poll_interval_s=0.02,
            )
            res = await bf.fetch_official_page_detailed("https://ssc.gov.in/home/notice-board")
            assert res.response.ok is False
            assert res.response.error_code == "missing_final_url"
        finally:
            await runner.cleanup()

    asyncio.run(run())


def test_f_cancellation_stops_observation_wait_cleanly() -> None:
    async def run():
        store = ElementStore()
        runner = _DelayedBrowserRunner(store=store)
        tok = CancellationToken()

        async def _cancel_soon() -> None:
            await asyncio.sleep(0.05)
            tok.cancel("user_cancelled")

        ct = asyncio.create_task(_cancel_soon())
        try:
            bf = BrowserBackedRecruitmentFetcher(
                runner=runner,
                element_store=store,
                window_id="win_target",
                pid=762,
                nav_observe_timeout_s=2.0,
                nav_poll_interval_s=0.02,
            )
            with pytest.raises(CancellationError):
                await bf.fetch_official_page_detailed("https://ssc.gov.in/home/notice-board", cancel=tok)
        finally:
            await ct
            await runner.cleanup()

    asyncio.run(run())


def test_g_wrong_active_window_snapshot_never_accepted() -> None:
    async def run():
        store = ElementStore()

        async def _wrong_window(r: _DelayedBrowserRunner) -> None:
            await asyncio.sleep(0.03)
            r.publish_page(
                url="https://ssc.gov.in/home/notice-board",
                title="Wrong Window",
                elements=[{"n": 1, "role": "AXStaticText", "title": "Notice from wrong window", "x": 10, "y": 10, "w": 200, "h": 30}],
                window_id="win_unrelated",
            )

        runner = _DelayedBrowserRunner(store=store, window_id="win_target", pid=762, on_open=_wrong_window)
        try:
            bf = BrowserBackedRecruitmentFetcher(
                runner=runner,
                element_store=store,
                window_id="win_target",
                pid=762,
                nav_observe_timeout_s=0.15,
                nav_poll_interval_s=0.02,
            )
            res = await bf.fetch_official_page_detailed("https://ssc.gov.in/home/notice-board")
            assert res.response.ok is False
            assert res.response.error_code == "window_identity_mismatch"
        finally:
            await runner.cleanup()

    asyncio.run(run())


def test_h_domain_https_spoof_and_guide_mode_invariants() -> None:
    async def run():
        assert validate_safe_url("http://ssc.gov.in/home/notice-board") is not None
        assert validate_safe_url("https://127.0.0.1/notice") is not None
        assert is_official_govt_domain("https://gov.in.evil.com/notice")[0] is False
        assert is_official_govt_domain("https://fakegov.in/notice")[0] is False
        assert is_official_govt_domain("https://ssc.gov.in/home/notice-board")[0] is True

        # CAPTCHA page observed after fresh delayed navigation transitions to guide_mode_required!
        store = ElementStore()

        async def _captcha_page(r: _DelayedBrowserRunner) -> None:
            await asyncio.sleep(0.03)
            r.publish_page(
                url="https://ssc.gov.in/home/notice-board",
                title=f"SSC {date.today().year}",
                elements=[{"n": 1, "role": "AXStaticText", "title": "Please complete CAPTCHA check", "x": 10, "y": 10, "w": 300, "h": 30}],
            )

        runner = _DelayedBrowserRunner(store=store, on_open=_captcha_page)
        try:
            bf = BrowserBackedRecruitmentFetcher(
                runner=runner,
                element_store=store,
                window_id="win_target",
                pid=762,
                nav_observe_timeout_s=0.5,
                nav_poll_interval_s=0.02,
            )
            res = await bf.fetch_official_page_detailed("https://ssc.gov.in/home/notice-board")
            assert res.response.ok is False
            assert res.response.error_code == "guide_mode_required"
        finally:
            await runner.cleanup()

    asyncio.run(run())
