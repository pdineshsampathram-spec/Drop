"""Offline integration tests for DROP Sprint 1.7:
Browser-Backed Official Recruitment Discovery.

Zero live browser navigation, zero external network requests, zero real portal
mutations. Reuses mocked `BrowserCommandRunner`, `ElementStore`, `ToolRegistry`,
`doc.extract_text`, and real `Session.handle_turn()`.
"""

from __future__ import annotations

import asyncio
import socket
import ssl
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest

from freefall.automation.contracts import CancellationError, CancellationToken
from freefall.automation.job_application import (
    BrowserBackedRecruitmentFetcher,
    OfficialRecruitmentDiscoveryAdapter,
    extract_official_pdf_notification,
)
from freefall.automation.registry import ToolRegistry
from freefall.automation.tools.browser import BrowserCommandOutcome
from freefall.automation.tools.documents import register_document_tools
from freefall.automation.tools.research import (
    WebFetchResponse,
    classify_http_transport_error,
    register_research_tools,
)
from freefall.config import Config
from freefall.conversation import ConversationResponder
from freefall.elements import ElementStore
from freefall.intent_router import IntentRouter
from freefall.server.session import Session
from freefall.tasks import TaskStore


class _FakeSearch:
    def __init__(self, results: list[dict[str, str]]) -> None:
        self._results = results

    async def search(self, query: str, *, max_results: int, token: CancellationToken) -> dict[str, Any]:
        token.check()
        return {"ok": True, "provider": "mock_ddg", "status_code": 200, "results": self._results[:max_results]}


class _FakeFetch:
    def __init__(self, responses: dict[str, WebFetchResponse]) -> None:
        self._responses = responses

    async def fetch(self, url: str, *, max_bytes: int, timeout_s: float, token: CancellationToken) -> WebFetchResponse:
        token.check()
        return self._responses[url]


class _FakeBrowserRunner:
    """Offline mock over `BrowserCommandRunner` simulating redirects, stale tables, and AX updates."""

    def __init__(
        self,
        *,
        store: ElementStore,
        pages: dict[str, dict[str, Any]],
        fail_first_stale: bool = False,
        enabled: bool = True,
    ) -> None:
        self.enabled = enabled
        self._store = store
        self._pages = pages
        self._fail_first_stale = fail_first_stale
        self._stale_failed_once = False
        self._seq = 1
        self._current_url = "about:blank"
        self._current_title = ""
        self.executed_commands: list[str] = []

    async def execute_command(self, *, command, bundle_id, window_id, pid, mode, confirmed, cancel):
        cancel.check()
        self.executed_commands.append(command.raw)
        assert confirmed is False  # Tier-0 read-only discovery never demands repeated confirmation.
        if self._fail_first_stale and not self._stale_failed_once:
            self._stale_failed_once = True
            return BrowserCommandOutcome(ok=False, error="stale_target: table outdated")
        raw_url = str(command.args.get("text") or command.args.get("target") or command.args.get("url") or "").strip().strip('"')
        spec = self._pages.get(raw_url)
        if spec is None:
            return BrowserCommandOutcome(ok=False, error="navigation_failed")
        self._current_url = spec.get("final_url", raw_url)
        self._current_title = spec.get("title", "")
        if spec.get("publish_table", True):
            self._seq += 1
            self._store.receive(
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


class _FakePdfExtractor:
    name = "mock_pdfkit"

    def __init__(self, text: str = "", error_code: str = "") -> None:
        self._text = text
        self._error_code = error_code

    def is_available(self) -> bool:
        return True

    def extract(self, path: Path, *, max_pages: int, max_chars: int) -> dict[str, Any]:
        if self._error_code:
            return {"ok": False, "error_code": self._error_code, "message": self._error_code}
        return {"ok": True, "backend": self.name, "text": self._text, "page_count": 2, "pages_read": 2}


def test_classify_http_transport_errors_distinguishes_all_causes() -> None:
    tls_exc = httpx.ConnectError("cert failed")
    tls_exc.__cause__ = ssl.SSLCertVerificationError(1, "unable to get local issuer certificate")
    assert classify_http_transport_error(tls_exc)[0] == "tls_cert_error"

    dns_exc = httpx.ConnectError("dns fail")
    dns_exc.__cause__ = socket.gaierror(8, "nodename nor servname provided")
    assert classify_http_transport_error(dns_exc)[0] == "dns_error"

    reset_exc = httpx.ReadError("connection reset by peer")
    assert classify_http_transport_error(reset_exc)[0] == "connection_reset"

    refused_exc = httpx.ConnectError("conn refused")
    refused_exc.__cause__ = ConnectionRefusedError()
    assert classify_http_transport_error(refused_exc)[0] == "connection_refused"

    to_exc = httpx.ReadTimeout("timed out")
    assert classify_http_transport_error(to_exc)[0] == "connection_timeout"


def test_browser_fallback_extraction_reground_redirect_and_stale_rejection() -> None:
    async def run():
        url_ok = "https://ssc.gov.in/notices/jsa-2026"
        url_redir = "https://upsc.gov.in/notices/redir"
        url_stale = "https://pesb.gov.in/notices/title-only"
        url_unofficial = "https://free-jobs-blog.example.com/notice"
        url_spoof = "https://gov.in.evil.com/notice"
        url_pdf = "https://ssc.gov.in/notices/full.pdf"

        store = ElementStore()
        runner = _FakeBrowserRunner(
            store=store,
            fail_first_stale=True,
            pages={
                url_ok: {
                    "title": "Junior Systems Assistant",
                    "final_url": url_ok,
                    "elements": [
                        {"n": 1, "role": "AXStaticText", "title": "Staff Selection Commission Advt. No. SSC-2026/09", "x": 10, "y": 10, "w": 500, "h": 30},
                        {"n": 2, "role": "AXStaticText", "title": "Published 01/12/2026. Opening date 05/12/2026. Last date 31 March 2027.", "x": 10, "y": 50, "w": 600, "h": 30},
                        {"n": 3, "role": "AXStaticText", "title": "Qualification: Graduate Degree (B.Tech or B.Sc). Age limit 18 to 30 years. Age cutoff as on 2026-08-01.", "x": 10, "y": 90, "w": 600, "h": 30},
                        {"n": 4, "role": "AXStaticText", "title": "Application fee Rs. 100. Required: degree certificate, photograph, signature.", "x": 10, "y": 130, "w": 600, "h": 30},
                        {"n": 5, "role": "AXLink", "title": "Apply online at https://ssc.gov.in/apply/jsa-2026", "x": 10, "y": 170, "w": 500, "h": 30},
                    ],
                },
                url_redir: {
                    "title": "Phishing Redirect",
                    "final_url": "https://evil-portal.example.com/login",
                    "elements": [{"n": 1, "role": "AXStaticText", "title": "fake", "x": 10, "y": 10, "w": 100, "h": 20}],
                },
                url_stale: {
                    "title": "PESB Notice Title Only",
                    "final_url": url_stale,
                    "publish_table": False,  # Simulates unchanged AX table!
                },
            },
        )
        bf = BrowserBackedRecruitmentFetcher(
            runner=runner,
            element_store=store,
            bundle_id="com.brave.Browser",
            window_id="w1",
            nav_observe_timeout_s=0.2,
            nav_poll_interval_s=0.02,
        )
        reg = ToolRegistry()
        register_research_tools(
            reg,
            search_backend=_FakeSearch(
                [
                    {"url": url_ok, "title": "SSC JSA"},
                    {"url": url_redir, "title": "UPSC Redir"},
                    {"url": url_stale, "title": "PESB Stale"},
                    {"url": url_unofficial, "title": "Blog"},
                    {"url": url_spoof, "title": "Spoof"},
                    {"url": url_pdf, "title": "Full PDF Notice"},
                ]
            ),
            fetch_backend=_FakeFetch(
                {
                    url_ok: WebFetchResponse(ok=False, final_url=url_ok, error_code="tls_cert_error", message="missing local issuer CA"),
                    url_redir: WebFetchResponse(ok=False, final_url=url_redir, error_code="tls_cert_error", message="missing local issuer CA"),
                    url_stale: WebFetchResponse(ok=False, final_url=url_stale, error_code="tls_cert_error", message="missing local issuer CA"),
                    url_pdf: WebFetchResponse(ok=False, final_url=url_pdf, content_type="application/pdf", error_code="unsupported_content_type", message="PDF"),
                }
            ),
        )
        adapter = OfficialRecruitmentDiscoveryAdapter(
            registry=reg,
            browser_fetcher=bf,
            max_fetch_pages=6,
            today=date(2026, 12, 30),
        )
        rep = await adapter.discover({"level": "central", "job_category": "any"}, task_id=42)

        # 1. Valid official portal recovered via browser fallback after stale re-ground!
        assert len(rep.verified_notifications) == 1
        note = rep.verified_notifications[0]
        assert note.retrieval_method == "browser_ax"
        assert note.notification_number == "SSC-2026/09"
        assert note.publication_date == "2026-12-01"
        assert note.deadline == "2027-03-31"
        assert note.age_cutoff_date == "2026-08-01"
        assert note.application_fee_inr == 100
        assert note.portal_url == "https://ssc.gov.in/apply/jsa-2026"
        assert {"degree_certificate", "photograph", "signature"}.issubset(set(note.required_documents))
        assert note.field_status["notification_number"] == "verified"
        assert any(ev["regrounded"] is True for ev in rep.browser_fallback_events)

        # 2. Unofficial, spoofed, and cross-domain browser redirects ALL rejected!
        assert len(rep.rejected_unofficial) == 3
        # 3. Unchanged AX table rejected (never relies on title alone!).
        assert any(x["error_code"] == "stale_accessibility_snapshot" for x in rep.inaccessible_notifications)
        # 4. PDF notification flagged for scoped approval (never auto-downloaded!).
        assert len(rep.pdf_notifications) == 1
        assert rep.pdf_notifications[0]["pdf_approval_required"] is True

    asyncio.run(run())


def test_pdf_extraction_via_doc_extract_text_and_honest_failures(tmp_path: Path) -> None:
    async def run():
        pdf_ok = tmp_path / "ssc_notice.pdf"
        pdf_ok.write_bytes(b"%PDF-1.4\n% synthetic notice\n")

        reg_ok = ToolRegistry()
        register_document_tools(
            reg_ok,
            approved_roots=(tmp_path,),
            pdf_extractor=_FakePdfExtractor(
                text=(
                    "Staff Selection Commission Notification No. SSC-PDF-2026. "
                    "Published 2026-12-01. Qualification: Graduate degree required. "
                    "Age limit 18 to 32 years. Last date 2027-02-28. Application fee Rs. 100."
                )
            ),
        )
        res = await extract_official_pdf_notification(
            pdf_ok,
            source_url="https://ssc.gov.in/notices/ssc_notice.pdf",
            registry=reg_ok,
            approved_roots=(tmp_path,),
            today=date(2026, 12, 30),
        )
        assert res["ok"] is True
        assert res["notification"].notification_number == "SSC-PDF-2026"
        assert res["notification"].retrieval_method == "pdf_local"
        assert len(res["original_sha256"]) == 64

        # Unofficial PDF URL rejected!
        bad_dom = await extract_official_pdf_notification(
            pdf_ok,
            source_url="https://evil.example.com/notice.pdf",
            registry=reg_ok,
            approved_roots=(tmp_path,),
        )
        assert bad_dom["ok"] is False and bad_dom["error_code"] == "unofficial_domain"

        # Scanned PDF without OCR fails honestly!
        reg_scan = ToolRegistry()
        register_document_tools(
            reg_scan,
            approved_roots=(tmp_path,),
            pdf_extractor=_FakePdfExtractor(error_code="pdf_no_extractable_text"),
        )
        scan_res = await extract_official_pdf_notification(
            pdf_ok,
            source_url="https://ssc.gov.in/notices/scanned.pdf",
            registry=reg_scan,
            approved_roots=(tmp_path,),
        )
        assert scan_res["ok"] is False and scan_res["error_code"] == "pdf_no_extractable_text"

    asyncio.run(run())


def test_session_job_workflow_guide_mode_and_cancel_recovery(tmp_path: Path) -> None:
    async def run():
        url_cap = "https://ssc.gov.in/notices/captcha-gate"
        store_el = ElementStore()
        runner = _FakeBrowserRunner(
            store=store_el,
            pages={
                url_cap: {
                    "title": "Verification Gate",
                    "final_url": url_cap,
                    "elements": [
                        {"n": 1, "role": "AXStaticText", "title": "Please complete CAPTCHA verification to continue.", "x": 10, "y": 10, "w": 400, "h": 30},
                    ],
                }
            },
        )
        bf = BrowserBackedRecruitmentFetcher(runner=runner, element_store=store_el, bundle_id="com.brave.Browser", window_id="w1")
        reg = ToolRegistry()
        register_research_tools(
            reg,
            search_backend=_FakeSearch([{"url": url_cap, "title": "SSC Notice"}]),
            fetch_backend=_FakeFetch({url_cap: WebFetchResponse(ok=False, final_url=url_cap, error_code="tls_cert_error", message="cert")}),
        )
        adapter = OfficialRecruitmentDiscoveryAdapter(registry=reg, browser_fetcher=bf, today=date(2026, 12, 30))

        db = TaskStore(tmp_path / "s17.sqlite", persist_goals=False)
        try:
            class _NoopProvider:
                name = "fake:scripted"
                supports_images = False
                supports_audio_in = False

                async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
                    yield "ok"

            cfg = Config(free_tier_only=True, stt="off", decider="local", provider="fake:scripted")
            session = Session(cfg, ws=None, task_store=db)
            session.intent_router = IntentRouter(allow_classifier=False)
            session.responder = ConversationResponder(_NoopProvider())
            session.configure_job_application_workflow(
                portal_factory=None,
                discovery_adapter=adapter,
                ask_job_category=False,
            )

            t1 = await session.handle_turn("Naku government job apply cheyyali. Help cheyyi.")
            tid = t1["job_application"]["task_id"]
            await session.handle_turn("central")
            await session.handle_turn("B.Tech")
            t_disc = await session.handle_turn("2024")

            # Browser fallback detected CAPTCHA -> workflow entered GUIDE_MODE preserving task_id!
            assert t_disc["job_application"]["state"] == "guide_mode"
            assert t_disc["job_application"]["guide_blocker"] == "captcha"
            assert t_disc["job_application"]["task_id"] == tid

            # Cancellation preserves checkpoint for safe recovery inspection!
            t_cancel = await session.handle_turn("cancel")
            assert t_cancel["job_application"]["state"] == "cancelled"
            rec = session.recover_job_workflow(tid)
            assert rec["ok"] is True and rec["status"] == "cancelled" and rec["auto_replayed"] is False

            await session.close()
        finally:
            db.close()

    asyncio.run(run())


def test_cancellation_stops_browser_fetcher_cleanly() -> None:
    async def run():
        store = ElementStore()
        runner = _FakeBrowserRunner(store=store, pages={})
        bf = BrowserBackedRecruitmentFetcher(runner=runner, element_store=store)
        tok = CancellationToken()
        tok.cancel("user_cancelled")
        with pytest.raises(CancellationError):
            await bf.fetch_official_page_detailed("https://ssc.gov.in/", cancel=tok)

    asyncio.run(run())
