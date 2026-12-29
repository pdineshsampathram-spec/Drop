"""Master acceptance tests & controlled demo fixture for DROP Sprint 1.8:
Browser Context Intelligence + Notice Extraction + AX JobPortalBackend + Telugu Flow.

Covers ALL 16 acceptance items from Part 12 and the complete Part 11 demo
walkthrough using 100% synthetic fake applicant data, mocked browser runners,
and isolated `tmp_path` SQLite storage. Zero live navigation, zero real submissions.
"""

from __future__ import annotations

import asyncio
import json
from datetime import date
from pathlib import Path
from typing import Any

from freefall.automation.browser_context import BrowserContextResolver
from freefall.automation.browser_portal import FreefallAXJobPortalBackend
from freefall.automation.job_application import (
    BrowserBackedRecruitmentFetcher,
    DemoGovtJobPortal,
    _parse_notification_from_text,
    extract_recruitment_notices_from_ax,
)
from freefall.automation.tools.backends import AppIdentity, WindowDiscoveryReport, WindowInfo
from freefall.automation.tools.browser import BrowserCommandOutcome
from freefall.config import Config
from freefall.conversation import ConversationResponder
from freefall.elements import ElementStore
from freefall.intent_router import IntentRouter
from freefall.server.session import Session
from freefall.tasks import TaskStore


class _FakeAppBackend:
    enabled = True

    async def list_apps(self) -> list[AppIdentity]:
        return [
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


class _FakeWinBackend:
    enabled = True
    allow_mutations = False

    async def list_windows_report(self, *, bundle_id: str | None = None, regular_only: bool = False) -> WindowDiscoveryReport:
        win = WindowInfo(
            window_id="com.brave.Browser:762:1",
            bundle_id="com.brave.Browser",
            app_name="Brave Browser",
            title="SSC Notice Board - Brave",
            x=0,
            y=0,
            width=1280,
            height=800,
            ax_available=True,
            focused=True,
            minimized=False,
            pid=762,
            native_window_id="61",
            onscreen_state="onscreen",
            space_visibility="active_space",
        )
        return WindowDiscoveryReport(
            windows=(win,),
            apps_checked=1,
            onscreen_window_count=1,
            space_visibility="active_space",
        )


class _TabRunner:
    def __init__(self, *, store: ElementStore, tabs: list[dict[str, Any]], session: Session | None = None) -> None:
        self.enabled = True
        self.invalidated = False
        self.session = session
        self.wire_sink = None
        self.wire_gate = None
        self._store = store
        self._tabs = tabs
        self.executed: list[str] = []

    async def execute_command(self, *, command, bundle_id, window_id, pid, mode, confirmed, cancel):
        cancel.check()
        self.executed.append(command.raw)
        if command.verb in ("type", "el_type"):
            n = command.args.get("el", command.args.get("n"))
            val = str(command.args.get("text") or "")
            snap = self._store.snapshot()
            if snap is not None and n in snap.elements:
                els = []
                for k, el in snap.elements.items():
                    copy_el = dict(el)
                    copy_el["n"] = k
                    if k == n:
                        copy_el["value"] = val
                    els.append(copy_el)
                self._store.receive(
                    {
                        "table": f"{snap.table}_u",
                        "frame_seq": snap.frame_seq + 1,
                        "frame": [1280, 800],
                        "elements": els,
                    }
                )
        return BrowserCommandOutcome(ok=True, current_url=self._tabs[0]["url"] if self._tabs else "", page_title="")

    async def current_page_meta(self, *, bundle_id, window_id):
        active = next((t for t in self._tabs if t.get("active")), self._tabs[0] if self._tabs else {})
        return {"url": active.get("url", ""), "title": active.get("title", ""), "tabs": list(self._tabs)}


def test_browser_context_resolver_reuse_disambiguate_and_privacy_isolation() -> None:
    async def run():
        ssc_url = "https://ssc.gov.in/home/notice-board"
        store = ElementStore()
        store.receive(
            {
                "table": "ssc_t1",
                "frame_seq": 10,
                "frame": [1280, 800],
                "elements": [
                    {"n": 1, "role": "AXWebArea", "title": "Notice Board", "value": ssc_url, "x": 10, "y": 10, "w": 600, "h": 40},
                    {"n": 2, "role": "AXRow", "title": "Junior Systems Assistant Recruitment Advt. No. SSC-2026/18 https://ssc.gov.in/notices/jsa-18", "x": 10, "y": 60, "w": 700, "h": 30},
                    {"n": 3, "role": "AXRow", "title": "Senior Data Analyst Vacancy Notification No. SSC-2026/19 https://ssc.gov.in/notices/sda-19", "x": 10, "y": 100, "w": 700, "h": 30},
                ],
            }
        )

        # 1-3 & 5. Exact SSC tab reused (ZERO duplicate open!), ChatGPT tab isolated & ignored!
        runner = _TabRunner(
            store=store,
            tabs=[
                {"tab_id": "t_chat", "url": "https://chatgpt.com/c/private", "title": "SSC notice chat", "active": False},
                {"tab_id": "t_ssc", "url": ssc_url, "title": "SSC Notice Board", "active": True},
            ],
        )
        resolver = BrowserContextResolver(
            app_backend=_FakeAppBackend(),
            window_backend=_FakeWinBackend(),
            element_store=store,
            runner=runner,
        )
        res = await resolver.resolve(target_url=ssc_url, task_id=18, session_id="s18")
        assert res.decision == "reuse_tab"
        assert res.selected is not None and res.selected.tab_id == "t_ssc"
        assert res.reason == "exact_url"
        assert any(r["reason"] == "unrelated_private_chat_tab" for r in res.rejected_candidates)

        # Passing resolver to BrowserBackedRecruitmentFetcher reuses tab with ZERO open commands!
        bf = BrowserBackedRecruitmentFetcher(
            runner=runner,
            element_store=store,
            bundle_id="com.brave.Browser",
            window_id="com.brave.Browser:762:1",
            pid=762,
            expected_session_id="s18",
            context_resolver=resolver,
        )
        f_res = await bf.fetch_official_page_detailed(ssc_url, task_id=18)
        assert f_res.response.ok is True
        assert f_res.tab_reused is True
        assert f_res.browser_ref is not None
        assert runner.executed == []  # Duplicate navigation prevented!

        # Revalidation rejects stale/mismatched task reference!
        assert await resolver.revalidate_browser_ref(f_res.browser_ref, expected_task_id=18, expected_session_id="s18") == (True, "valid")
        assert (await resolver.revalidate_browser_ref(f_res.browser_ref, expected_task_id=99))[0] is False

        # 4. Multiple matching official tabs (neither active) -> safe disambiguation in Telugu!
        runner_multi = _TabRunner(
            store=store,
            tabs=[
                {"tab_id": "t_a", "url": "https://ssc.gov.in/notices/a", "title": "Notice A", "active": False},
                {"tab_id": "t_b", "url": "https://upsc.gov.in/notices/b", "title": "Notice B", "active": False},
            ],
        )
        resolver_multi = BrowserContextResolver(
            app_backend=_FakeAppBackend(),
            window_backend=_FakeWinBackend(),
            element_store=store,
            runner=runner_multi,
        )
        res_multi = await resolver_multi.resolve(target_url="", task_id=18, session_id="s18", language="te")
        assert res_multi.decision == "disambiguate"
        assert len(res_multi.candidates) == 2
        assert "ట్యాబ్" in res_multi.clarification_question

    asyncio.run(run())


def test_ax_multi_notice_extraction_and_generic_title_fix() -> None:
    ssc_url = "https://ssc.gov.in/home/notice-board"
    elements = {
        1: {"role": "AXRow", "title": "Advt. No. SSC-2026/11 Junior Systems Assistant Last date 31 March 2027 https://ssc.gov.in/notices/ssc-11"},
        2: {"role": "AXRow", "title": "Notification No. SSC-2026/12 Technical Assistant Published 01/12/2026 https://ssc.gov.in/notices/ssc-12"},
        3: {"role": "AXStaticText", "title": "Welcome header"},
    }
    rows = extract_recruitment_notices_from_ax(elements, source_url=ssc_url, today=date(2026, 12, 30))
    assert len(rows) == 2
    assert rows[0].notification_number == "SSC-2026/11"
    assert rows[0].deadline == "2027-03-31"
    assert rows[0].notification_url == "https://ssc.gov.in/notices/ssc-11"
    assert rows[1].notification_number == "SSC-2026/12"
    assert rows[1].publication_date == "2026-12-01"

    # Generic fallback title MUST be marked "unknown", NOT "verified"!
    generic = _parse_notification_from_text(
        job_id="G1",
        url=ssc_url,
        title="Official Recruitment Notice",
        text="Staff Selection Commission notice board.",
        level_hint="central",
        state_hint="",
        today=date(2026, 12, 30),
    )
    assert generic.field_status["title"] == "unknown"
    assert generic.title == "unknown"
    assert "title" not in generic.evidence_by_field


def test_freefall_ax_job_portal_backend_semantics_and_fail_closed_submit() -> None:
    async def run():
        store = ElementStore()
        store.receive(
            {
                "table": "form_t1",
                "frame_seq": 5,
                "frame": [1280, 800],
                "elements": [
                    {"n": 1, "role": "AXWebArea", "title": "Application", "value": "https://ssc.gov.in/apply/jsa", "x": 10, "y": 10, "w": 500, "h": 30},
                    {"n": 2, "role": "AXTextField", "label": "Full Name", "value": "", "x": 10, "y": 50, "w": 300, "h": 30},
                    {"n": 3, "role": "AXTextField", "label": "Date of Birth", "value": "", "x": 10, "y": 90, "w": 300, "h": 30},
                    {"n": 4, "role": "AXCheckBox", "label": "I declare all facts are true", "value": "", "x": 10, "y": 130, "w": 300, "h": 30},
                    {"n": 5, "role": "AXTextField", "label": "Enter CAPTCHA", "value": "", "x": 10, "y": 170, "w": 200, "h": 30},
                    {"n": 6, "role": "AXSecureTextField", "label": "Password", "x": 10, "y": 210, "w": 200, "h": 30},
                ],
            }
        )
        runner = _TabRunner(store=store, tabs=[{"tab_id": "f1", "url": "https://ssc.gov.in/apply/jsa", "active": True}])
        portal = FreefallAXJobPortalBackend(runner=runner, element_store=store, window_id="w1", pid=762)
        fields = portal.inspect_form("J1")
        by_key = {f.field_key: f for f in fields}
        assert "password" not in by_key  # Secure field skipped!
        assert by_key["date_of_birth"].input_type == "date"
        assert by_key["i_declare_all_facts_are_true"].sensitivity == "declaration"
        assert by_key["enter_captcha"].input_type == "captcha"

        # Unapproved fill refused!
        assert await portal.fill_field_async("J1", by_key["full_name"].element_id, "Fake User", expected_page_version=1, scoped_approved=False) == (False, "approval_required")
        # Legal declaration NEVER auto-ticked!
        assert await portal.fill_field_async("J1", by_key["i_declare_all_facts_are_true"].element_id, "checked", expected_page_version=1, scoped_approved=True) == (False, "human_declaration_never_auto_ticked")
        # CAPTCHA NEVER bypassed!
        assert await portal.fill_field_async("J1", by_key["enter_captcha"].element_id, "1234", expected_page_version=1, scoped_approved=True) == (False, "manual_verification_required")
        # Approved ordinary field fills via AX runner and verifies readback!
        ok, err = await portal.fill_field_async("J1", by_key["full_name"].element_id, "Fake User", expected_page_version=1, scoped_approved=True)
        assert ok is True and err == ""
        # Payment & final submission strictly fail-closed!
        assert portal.pay_fee("J1", 100) == (False, "live_payment_disabled")
        assert portal.submit_application("J1") == (False, "live_submission_disabled")

    asyncio.run(run())


def test_complete_sprint18_telugu_demo_with_existing_tab_reuse(tmp_path: Path) -> None:
    """Part 11 complete controlled demo: SSC tab reuse + Telugu Session + Guide Mode + approvals + ack."""

    async def run():
        ssc_url = "https://ssc.gov.in/home/notice-board"
        fake_degree = tmp_path / "fake_degree.pdf"
        fake_degree.write_bytes(b"%PDF-1.4\n% synthetic\n")
        store = TaskStore(tmp_path / "s18_demo.sqlite", persist_goals=False)
        holder: dict[str, Any] = {}

        class _NoopLLM:
            name = "fake:scripted"
            supports_images = False
            supports_audio_in = False

            async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
                yield "ok"

        def _portal_factory():
            p = DemoGovtJobPortal()
            holder["portal"] = p
            return p

        def _runner_factory(s: Session):
            r = _TabRunner(
                store=s.elements,
                session=s,
                tabs=[
                    {"tab_id": "t_chat", "url": "https://chatgpt.com/c/unrelated", "title": "Chat", "active": False},
                    {"tab_id": "t_ssc", "url": ssc_url, "title": "SSC Notice Board", "active": True},
                ],
            )
            holder["runner"] = r
            return r

        try:
            cfg = Config(
                free_tier_only=True,
                stt="off",
                decider="local",
                provider="fake:scripted",
                web_research_enabled=True,
                browser_runner_enabled=True,
                browser_native_discovery_enabled=True,
            )
            session = Session(cfg, ws=None, task_store=store, browser_runner_factory=_runner_factory)
            session.mode = "background"
            session.target_app = "com.brave.Browser"
            session.intent_router = IntentRouter(allow_classifier=False)
            session.responder = ConversationResponder(_NoopLLM())
            session.attach_browser_runner(
                enabled=True,
                enable_native_discovery=True,
                app_backend=_FakeAppBackend(),
                window_backend=_FakeWinBackend(),
            )
            # Pre-populate open official SSC notice board tab in ElementStore.
            session.elements.receive(
                {
                    "table": "ssc_live_demo",
                    "frame_seq": 50,
                    "frame": [1280, 800],
                    "elements": [
                        {"n": 1, "role": "AXWebArea", "title": "Notice Board", "value": ssc_url, "x": 10, "y": 10, "w": 600, "h": 30},
                        {"n": 2, "role": "AXRow", "title": "Staff Selection Commission Advt. No. SSC-2026/22 Junior Assistant Last date 31 March 2027 https://ssc.gov.in/notices/22", "x": 10, "y": 50, "w": 700, "h": 30},
                    ],
                }
            )
            # 1. Existing SSC tab reused via `recruitment_discover` (ZERO open navigation!)
            rd = await session.call("recruitment_discover", url=ssc_url, bundle_id="com.brave.Browser", session_id=session.id, timeout_s=10.0)
            assert rd["ok"] is True
            assert rd["tab_reused"] is True
            assert len(rd["notice_rows"]) == 1
            assert holder["runner"].executed == []

            # 2. Full Telugu conversational job workflow -> approvals -> Guide Mode -> mock acknowledgement!
            session.configure_job_application_workflow(
                portal_factory=_portal_factory,
                trusted_demo_domains=frozenset({DemoGovtJobPortal.DEMO_DOMAIN}),
                ack_output_dir=tmp_path / "acks",
            )
            t1 = await session.handle_turn("నాకు ప్రభుత్వ ఉద్యోగానికి దరఖాస్తు చేయాలి. నాకు సహాయం చేయి.")
            tid = t1["job_application"]["task_id"]
            assert t1["job_application"]["language"] == "te"
            await session.handle_turn("కేంద్ర ప్రభుత్వ ఉద్యోగాలు")
            await session.handle_turn("B.Tech")
            await session.handle_turn("2024")
            t_disc = await session.handle_turn("ఇంజనీరింగ్")
            assert len(t_disc["job_application"]["payload"]["notifications"]) == 1
            await session.handle_turn("మొదటి")
            await session.handle_turn("2002-05-15")
            await session.handle_turn("Fake Telugu User")
            await session.handle_turn("fake@example.com")
            await session.handle_turn("Hyderabad")
            t_fill = await session.handle_turn(str(fake_degree))
            assert t_fill["job_application"]["approval_purpose"] == "job_form_fill"
            portal = holder["portal"]
            await session.handle_turn(f"అవును, {DemoGovtJobPortal.DEMO_DOMAIN} పై ఫారమ్ నింపు")
            assert portal.values["el_name"] == "Fake Telugu User"
            t_up = await session.handle_turn(f"అవును, {DemoGovtJobPortal.DEMO_DOMAIN} కు అప్‌లోడ్ చేయి")
            assert t_up["job_application"]["guide_blocker"] == "captcha"
            portal.values["el_cap"] = "CAP-OK"
            t_decl = await session.handle_turn("పూర్తి చేశాను")
            assert t_decl["job_application"]["guide_blocker"] == "human_declaration"
            portal.values["el_decl"] = "checked"
            t_pay = await session.handle_turn("పూర్తి చేశాను")
            assert t_pay["job_application"]["approval_purpose"] == "application_fee_payment"
            t_sub = await session.handle_turn(f"అవును, {DemoGovtJobPortal.DEMO_DOMAIN} కు ఫీజు చెల్లించు")
            assert t_sub["job_application"]["approval_purpose"] == "final_application_submission"
            t_done = await session.handle_turn(f"అవును, {DemoGovtJobPortal.DEMO_DOMAIN} కు సమర్పించు")
            assert t_done["job_application"]["state"] == "completed"
            assert t_done["job_application"]["payload"]["reference"] == "DEMO-APP-2026-0042"
            assert Path(t_done["job_application"]["payload"]["ack_path"]).exists()

            # Privacy check: zero applicant PII in checkpoint or events!
            blob = json.dumps(store.load_task_checkpoint(tid)) + " " + " ".join(e.detail for e in store.task_events(tid, limit=50))
            assert "Fake Telugu User" not in blob
            assert "fake@example.com" not in blob
            assert "2002-05-15" not in blob

            await session.close()
        finally:
            store.close()

    asyncio.run(run())
