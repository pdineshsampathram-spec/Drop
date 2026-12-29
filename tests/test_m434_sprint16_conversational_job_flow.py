"""Comprehensive offline tests for DROP Sprint 1.6:
Complete Conversational Autonomous Workflow Integration.

Exercises all 16 conversational demo steps through the real `Session.handle_turn()`
and `ToolRegistry` pipelines using 100% synthetic fake applicant data and isolated
`tmp_path` SQLite storage. Zero real submissions, zero live network calls.
"""

from __future__ import annotations

import asyncio
import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

from freefall.automation.job_application import (
    DemoGovtJobPortal,
    OfficialRecruitmentDiscoveryAdapter,
)
from freefall.automation.registry import ToolRegistry
from freefall.automation.tools.research import WebFetchResponse, register_research_tools
from freefall.commands import parse_line
from freefall.config import Config
from freefall.conversation import ConversationResponder
from freefall.elements import ElementStore
from freefall.intent_router import IntentRouter
from freefall.safety.gate import Verdict
from freefall.server.dispatch import WireGate
from freefall.server.session import Session
from freefall.tasks import TaskStore


class _FakeGemini:
    name = "gemini:gemini-3.5-flash-lite"
    supports_images = False
    supports_audio_in = False

    def __init__(self, reply: str = "") -> None:
        self.reply = reply
        self.seen_prompts: list[str] = []

    async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
        self.seen_prompts.append("\n".join(m.content for m in messages))
        yield self.reply


class _MockSearchBackend:
    def __init__(self, results):
        self._results = results

    async def search(self, query: str, *, max_results: int, token):
        token.check()
        return {"ok": True, "provider": "mock_ddg", "results": self._results[:max_results]}


class _MockFetchBackend:
    def __init__(self, pages: dict[str, WebFetchResponse]):
        self._pages = pages

    async def fetch(self, url: str, *, max_bytes: int, timeout_s: float, token):
        token.check()
        return self._pages.get(
            url,
            WebFetchResponse(ok=False, status_code=404, final_url=url, error_code="page_inaccessible", message="HTTP 404"),
        )


def _make_registry(results, pages) -> ToolRegistry:
    reg = ToolRegistry()
    register_research_tools(
        reg,
        search_backend=_MockSearchBackend(results),
        fetch_backend=_MockFetchBackend(pages),
    )
    return reg


def test_official_discovery_adapter_filters_rejects_and_anti_hallucination() -> None:
    async def run():
        current_url = "https://ssc.gov.in/notices/jsa-2026"
        incomplete_url = "https://upsc.gov.in/notices/incomplete-2026"
        outdated_url = "https://ap.gov.in/notices/old-2025"
        blocked_url = "https://tspsc.gov.in/notices/blocked"
        unofficial_url = "https://free-sarkari-blog.example.com/jsa-2026"

        results = [
            {"url": current_url, "title": "Junior Systems Assistant 2026", "snippet": "official"},
            {"url": incomplete_url, "title": "Officer Notice", "snippet": "official"},
            {"url": outdated_url, "title": "Old 2025 Clerk Notice", "snippet": "official"},
            {"url": blocked_url, "title": "Blocked Notice", "snippet": "official"},
            {"url": unofficial_url, "title": "Unofficial Aggregator", "snippet": "blog"},
        ]
        pages = {
            current_url: WebFetchResponse(
                ok=True,
                status_code=200,
                final_url=current_url,
                content_type="text/html",
                body=(
                    "<html><title>Junior Systems Assistant 2026</title><body>"
                    "Published on 2026-11-01. Opening date 2026-11-05. "
                    "Qualification: Graduate Degree (B.Tech or B.Sc) required. "
                    "Age limit 18 to 30 years. Age cutoff as on 2026-08-01. "
                    "Application fee Rs. 100. Last date to apply 2027-03-31."
                    "</body></html>"
                ).encode("utf-8"),
            ),
            incomplete_url: WebFetchResponse(
                ok=True,
                status_code=200,
                final_url=incomplete_url,
                content_type="text/html",
                body=(
                    "<html><title>Officer Notice</title><body>"
                    "Qualification: Graduate degree. Details to be announced later."
                    "</body></html>"
                ).encode("utf-8"),
            ),
            outdated_url: WebFetchResponse(
                ok=True,
                status_code=200,
                final_url=outdated_url,
                content_type="text/html",
                body=(
                    "<html><title>Old 2025 Clerk Notice</title><body>"
                    "Qualification: Graduate degree. Age limit 18 to 32 years. "
                    "Last date to apply 2025-12-31."
                    "</body></html>"
                ).encode("utf-8"),
            ),
            blocked_url: WebFetchResponse(
                ok=False,
                status_code=403,
                final_url=blocked_url,
                error_code="page_blocked",
                message="HTTP 403 blocked",
            ),
        }

        reg = _make_registry(results, pages)
        # LLM returns a HALLUCINATED deadline whose quote is NOT in the page text -> MUST be ignored!
        fake_llm = _FakeGemini(
            json.dumps(
                {
                    "deadline": "2099-01-01",
                    "evidence": {"deadline": "this quote does not exist anywhere on the page"},
                }
            )
        )
        adapter = OfficialRecruitmentDiscoveryAdapter(
            registry=reg,
            provider=fake_llm,
            today=date(2026, 12, 30),
        )
        report = await adapter.discover(
            {"level": "central", "job_category": "engineering/IT"},
            education={"qualification": "B.Tech"},
        )
        assert len(report.verified_notifications) == 1
        assert report.verified_notifications[0].deadline == "2027-03-31"  # hallucination rejected!
        assert report.verified_notifications[0].age_cutoff_date == "2026-08-01"
        assert report.verified_notifications[0].application_fee_inr == 100
        assert "deadline" in report.verified_notifications[0].evidence_by_field
        assert len(report.incomplete_notifications) == 1
        assert len(report.outdated_notifications) == 1
        assert len(report.inaccessible_notifications) == 1
        assert report.inaccessible_notifications[0]["status_code"] == 403
        assert len(report.rejected_unofficial) == 1
        assert "free-sarkari-blog.example.com" in report.rejected_unofficial[0]["url"]

    asyncio.run(run())


def test_full_16_step_conversational_demo_through_session_handle_turn(tmp_path: Path) -> None:
    """Drive the ENTIRE government job workflow via `Session.handle_turn()` only."""

    async def run():
        store = TaskStore(tmp_path / "conv_demo.sqlite", persist_goals=False)
        fake_llm = _FakeGemini("Redacted summary ok.")
        fake_degree = tmp_path / "fake_degree.pdf"
        fake_degree.write_bytes(b"%PDF-1.4\n% fake demo cert\n")
        holder: dict[str, DemoGovtJobPortal] = {}

        def _portal_factory():
            p = DemoGovtJobPortal()
            holder["portal"] = p
            return p

        try:
            cfg = Config(free_tier_only=True, stt="off", decider="local", provider="fake:scripted")
            session = Session(cfg, ws=None, task_store=store)
            session.intent_router = IntentRouter(allow_classifier=False)
            session.responder = ConversationResponder(fake_llm)
            session.configure_job_application_workflow(
                portal_factory=_portal_factory,
                trusted_demo_domains=frozenset({DemoGovtJobPortal.DEMO_DOMAIN}),
                ack_output_dir=tmp_path / "acks",
            )

            # 1. Initial Tenglish request
            t1 = await session.handle_turn("Naku government job apply cheyyali. Help cheyyi.")
            ja1 = t1["job_application"]
            tid = ja1["task_id"]
            assert ja1["state"] == "clarifying"
            assert ja1["clarification_field"] == "level"
            assert ja1["language"] == "mixed"
            assert ja1["session_id"] == session.id
            assert ja1["conversation_id"] == session.conversation_id

            # 2. Invalid preference rejected, then valid multi-turn clarifications (one at a time!)
            t_bad_lvl = await session.handle_turn("maybe anything")
            assert t_bad_lvl["job_application"]["error_code"] == "invalid_answer"
            assert t_bad_lvl["job_application"]["task_id"] == tid

            t_lvl = await session.handle_turn("state")
            assert t_lvl["job_application"]["clarification_field"] == "state_location"

            t_st = await session.handle_turn("Telangana")
            assert t_st["job_application"]["clarification_field"] == "qualification"

            t_qual = await session.handle_turn("B.Tech Computer Science")
            assert t_qual["job_application"]["clarification_field"] == "passing_year"

            t_bad_yr = await session.handle_turn("2099")
            assert t_bad_yr["job_application"]["error_code"] == "invalid_answer"

            t_yr = await session.handle_turn("2024")
            assert t_yr["job_application"]["clarification_field"] == "job_category"

            # 3 & 4. Final preference triggers official demo discovery & eligibility evaluation!
            t_disc = await session.handle_turn("engineering")
            ja_disc = t_disc["job_application"]
            assert ja_disc["state"] == "awaiting_user_input"
            assert ja_disc["task_id"] == tid
            assert len(ja_disc["payload"]["notifications"]) == 1
            assert len(ja_disc["payload"]["rejected"]) == 1
            note_ev = ja_disc["payload"]["notifications"][0]
            assert note_ev["status"] == "needs_clarification"
            assert any("missing_info" in r for r in note_ev["matrix"])

            # 14. Status query MID-TASK does NOT destroy or block active workflow!
            t_stat = await session.handle_turn("status")
            assert t_stat["job_application"]["kind"] == "job_status"
            assert t_stat["job_application"]["task_id"] == tid
            assert session._active_job_workflow is not None

            # Unrelated YouTube task does NOT clobber active job workflow either!
            t_yt = await session.handle_turn("Search YouTube for Python tutorials")
            assert "job_application" not in t_yt
            assert session._active_job_workflow is not None
            assert session._active_job_workflow.tracker.task_id == tid
            if getattr(session, "task", None) is not None and not session.task.done():
                session.task.cancel()
                try:
                    await session.task
                except BaseException:
                    pass

            # 5. User selects vacancy (Tenglish ordinal) -> missing DOB clarification (never guessed!)
            t_sel = await session.handle_turn("modati")
            assert t_sel["job_application"]["state"] == "awaiting_user_input"
            assert t_sel["job_application"]["clarification_field"] == "date_of_birth"
            assert t_sel["job_application"]["task_id"] == tid

            # Invalid DOB rejected
            t_bad_dob = await session.handle_turn("2090-01-01")
            assert t_bad_dob["job_application"]["error_code"] == "invalid_answer"

            # 6 & 7. Valid DOB -> checklist + ONE-at-a-time missing form field clarifications!
            t_dob = await session.handle_turn("2002-05-15")
            assert t_dob["job_application"]["clarification_field"] == "full_name"
            assert "checklist" in t_dob["job_application"]["payload"]
            assert t_dob["job_application"]["payload"]["checklist"]["application_fee_inr"] == 100

            t_name = await session.handle_turn("Fake Applicant")
            assert t_name["job_application"]["clarification_field"] == "email"

            t_email = await session.handle_turn("fake.applicant@example.com")
            assert t_email["job_application"]["clarification_field"] == "preferred_exam_city"

            t_city = await session.handle_turn("Hyderabad")
            assert t_city["job_application"]["clarification_field"] == "degree_certificate"

            # 8. Providing degree file leads to ONE scoped Tier-2 fill approval (NOT per-field!)
            t_fill_apr = await session.handle_turn(str(fake_degree))
            assert t_fill_apr["job_application"]["state"] == "awaiting_approval"
            assert t_fill_apr["job_application"]["approval_purpose"] == "job_form_fill"
            assert t_fill_apr["job_application"]["task_id"] == tid

            # Bare yes & cross-scope approval REFUSED!
            t_bare = await session.handle_turn("yes")
            assert t_bare["job_application"]["error_code"] == "bare_yes"
            t_wrong_scope = await session.handle_turn("yes, submit application")
            assert t_wrong_scope["job_application"]["error_code"] == "scope_mismatch"
            t_wrong_dom = await session.handle_turn("yes, fill form on evil.example.com")
            assert t_wrong_dom["job_application"]["error_code"] == "scope_mismatch"

            # Valid scoped fill approval fills ALL 4 fields in one turn -> separate upload approval!
            portal = holder["portal"]
            portal.page_version = 2  # dynamic re-ground check!
            t_filled = await session.handle_turn(f"yes, fill form on {DemoGovtJobPortal.DEMO_DOMAIN}")
            assert t_filled["job_application"]["state"] == "awaiting_approval"
            assert t_filled["job_application"]["approval_purpose"] == "document_upload"
            assert portal.values["el_name"] == "Fake Applicant"
            assert portal.values["el_email"] == "fake.applicant@example.com"
            assert portal.values["el_dob"] == "2002-05-15"
            assert portal.values["el_state"] == "Hyderabad"

            # 9. Separate document upload approval -> enters Guide Mode for CAPTCHA!
            t_up = await session.handle_turn(f"yes, upload degree_certificate.pdf to {DemoGovtJobPortal.DEMO_DOMAIN}")
            assert t_up["job_application"]["state"] == "guide_mode"
            assert t_up["job_application"]["guide_blocker"] == "captcha"

            # Premature "done" while CAPTCHA is STILL empty -> stays in Guide Mode!
            t_cap_still = await session.handle_turn("done")
            assert t_cap_still["job_application"]["state"] == "guide_mode"
            assert t_cap_still["job_application"]["kind"] == "job_guide_still_blocked"
            assert t_cap_still["job_application"]["guide_blocker"] == "captcha"

            # Complete CAPTCHA manually -> Tenglish completion advances to legal declaration Guide Mode!
            portal.values["el_cap"] = "MANUAL-CAP-OK"
            t_decl_mode = await session.handle_turn("complete chesanu")
            assert t_decl_mode["job_application"]["state"] == "guide_mode"
            assert t_decl_mode["job_application"]["guide_blocker"] == "human_declaration"

            # 10. Manual declaration tick -> native Telugu completion advances to separate PAYMENT approval!
            portal.values["el_decl"] = "checked"
            t_pay_apr = await session.handle_turn("పూర్తి చేశాను")
            assert t_pay_apr["job_application"]["state"] == "ready_for_final_approval"
            assert t_pay_apr["job_application"]["approval_purpose"] == "application_fee_payment"

            # 11. Cannot confuse submit with payment!
            t_pay_mismatch = await session.handle_turn(f"yes, submit application to {DemoGovtJobPortal.DEMO_DOMAIN}")
            assert t_pay_mismatch["job_application"]["error_code"] == "scope_mismatch"
            assert not portal.fee_paid

            # Separate payment approval -> separate FINAL SUBMISSION approval!
            t_sub_apr = await session.handle_turn(f"yes, pay INR 100 to {DemoGovtJobPortal.DEMO_DOMAIN}")
            assert portal.fee_paid is True
            assert t_sub_apr["job_application"]["state"] == "ready_for_final_approval"
            assert t_sub_apr["job_application"]["approval_purpose"] == "final_application_submission"

            # 12 & 13. Separate final submission approval -> mock confirmation reference + ack file!
            t_done = await session.handle_turn(f"yes, submit application to {DemoGovtJobPortal.DEMO_DOMAIN}")
            assert t_done["job_application"]["state"] == "completed"
            assert t_done["job_application"]["payload"]["reference"] == "DEMO-APP-2026-0042"
            assert Path(t_done["job_application"]["payload"]["ack_path"]).exists()
            assert portal.submit_calls == 1
            assert session._active_job_workflow is None

            # Privacy check: zero applicant PII / fake creds in SQLite checkpoint or events!
            ckpt = store.load_task_checkpoint(tid)
            evs = store.task_events(tid, limit=50)
            blob = json.dumps(ckpt) + " " + " ".join(e.detail for e in evs)
            for forbidden in ("Fake Applicant", "fake.applicant@example.com", "2002-05-15", "MANUAL-CAP-OK"):
                assert forbidden not in blob

            # 15 & 16. Cancel & safe recovery + native Telugu session!
            t_te_start = await session.handle_turn("నాకు ప్రభుత్వ ఉద్యోగానికి దరఖాస్తు చేయాలి. నాకు సహాయం చేయి.")
            assert t_te_start["job_application"]["language"] == "te"
            cancel_tid = t_te_start["job_application"]["task_id"]
            t_te_lvl = await session.handle_turn("కేంద్ర ప్రభుత్వ ఉద్యోగాలు")
            assert t_te_lvl["job_application"]["clarification_field"] == "qualification"
            t_te_cancel = await session.handle_turn("రద్దు")
            assert t_te_cancel["job_application"]["state"] == "cancelled"
            assert session._active_job_workflow is None

            rec = session.recover_job_workflow(cancel_tid)
            assert rec["ok"] is True
            assert rec["status"] == "cancelled"
            assert rec["auto_replayed"] is False

            await session.close()
        finally:
            store.close()

    asyncio.run(run())


def test_wiregate_ask_integrates_classify_return_context_and_preserves_chatgpt_invariant(monkeypatch) -> None:
    import brain_host

    brain_host.as_brain_host(monkeypatch, "macos")

    async def run():
        recorded: list[dict] = []

        class _FakeSession:
            def __init__(self, target_app: str, url: str, el: dict | None):
                self.cfg = SimpleNamespace(risk_threshold=0.5, risk_timeout_s=5.0, risk_check="mutating", risk_fast_path=True)
                self.mode = "drive"
                self.confirmations = True
                self.platform = "macos"
                self.held = set()
                self.typed_line = ""
                self.target_app = target_app
                self.state = {"held": [], "frontmost_app": target_app, "current_url": url}
                self.cmd_id = "cmd_1"
                self.current = "t1"
                self.elements = ElementStore()
                if el is not None:
                    self.elements.receive({"table": "t1", "frame_seq": 1, "frame": [1280, 800], "elements": [el]})

            async def label(self, _txt):
                return None

            def active_reply_language(self):
                return "en"

            def register_pending_confirmation(self, **kwargs):
                recorded.append(kwargs)
                return kwargs

            async def request(self, key, kind, timeout, **kwargs):
                return False

            async def finish_pending_confirmation(self, key, outcome=""):
                return None

        # 1. ChatGPT plain Return -> STILL confirms with exact floor invariant + rich return_context!
        chat_el = {"n": 1, "role": "AXTextArea", "title": "Ask ChatGPT", "focused": True, "x": 10, "y": 10, "w": 300, "h": 60}
        fs = _FakeSession("com.brave.Browser", "https://chatgpt.com/", chat_el)
        wg = WireGate(fs, decider=None)
        cmd = parse_line("press return")
        verdict = Verdict("confirm", 'the focused element is textarea "Ask ChatGPT", where Return may send', 0.1, 1.0, "local")
        approved = await wg.ask(cmd, verdict)
        assert approved is False
        assert len(recorded) == 1
        assert "where Return may send" in recorded[0]["summary"]
        rc = recorded[0]["return_context"]
        assert rc["context"] == "chatgpt_or_chat_send"
        assert rc["requires_confirmation"] is True
        assert rc["prefer_semantic_control"] is True

        # 2. Final Submit button -> classified as Tier 3 strong confirmation!
        btn_el = {"n": 2, "role": "AXButton", "title": "Final Submit", "focused": True, "x": 10, "y": 10, "w": 100, "h": 30}
        fs2 = _FakeSession("com.brave.Browser", "https://demo-jobs.example.gov.in/apply", btn_el)
        wg2 = WireGate(fs2, decider=None)
        cmd2 = parse_line("press return")
        verdict2 = Verdict("confirm", 'target is button "Final Submit"', 0.9, 1.0, "local", force=True)
        await wg2.ask(cmd2, verdict2)
        rc2 = recorded[1]["return_context"]
        assert rc2["context"] == "submit_button_activation"
        assert rc2["tier"] == 3
        assert rc2["strong_confirmation"] is True

    asyncio.run(run())


def test_ddg_challenge_detection_alternate_queries_and_date_validation() -> None:
    from freefall.automation.contracts import CancellationToken
    from freefall.automation.job_application import _parse_notification_from_text, is_official_govt_domain
    from freefall.automation.tools.research import DuckDuckGoHtmlSearchBackend

    async def run():
        # 1. HTTP 202 anti-bot page must report search_blocked_or_captcha, NOT empty ok=True!
        ddg_202 = DuckDuckGoHtmlSearchBackend(
            enabled=True,
            fetcher=_MockFetchBackend(
                {
                    "https://html.duckduckgo.com/html/?q=test": WebFetchResponse(
                        ok=True,
                        status_code=202,
                        final_url="https://html.duckduckgo.com/html/?q=test",
                        content_type="text/html",
                        body=b"<html><div class='anomaly-modal'>Unfortunately, bots use DuckDuckGo too.</div></html>",
                    )
                }
            ),
        )
        res_202 = await ddg_202.search("test", max_results=5, token=CancellationToken())
        assert res_202["ok"] is False
        assert res_202["error_code"] == "search_blocked_or_captcha"

        # 2. Valid DDG HTML parses exact result__a links while ignoring unrelated classes!
        good_html = (
            "<html><body>"
            "<a class='result__a-ignored' href='https://evil.example.com'>Ignored</a>"
            "<a class='result__a' href='//duckduckgo.com/l/?uddg=https%3A%2F%2Fssc.gov.in%2Fnotice'>SSC Notice</a>"
            "<div class='result__snippet'>Official recruitment 2026</div>"
            "</body></html>"
        ).encode("utf-8")
        ddg_ok = DuckDuckGoHtmlSearchBackend(
            enabled=True,
            fetcher=_MockFetchBackend(
                {
                    "https://html.duckduckgo.com/html/?q=ssc": WebFetchResponse(
                        ok=True,
                        status_code=200,
                        final_url="https://html.duckduckgo.com/html/?q=ssc",
                        content_type="text/html",
                        body=good_html,
                    )
                }
            ),
        )
        res_ok = await ddg_ok.search("ssc", max_results=5, token=CancellationToken())
        assert res_ok["ok"] is True
        assert res_ok["result_count"] == 1
        assert res_ok["results"][0]["url"] == "https://ssc.gov.in/notice"

        # 3. Alternate queries omit `site:` operator and exclude sensitive data.
        adapter = OfficialRecruitmentDiscoveryAdapter(registry=ToolRegistry(), today=date(2026, 12, 30))
        qs_central = adapter.build_alternate_queries(
            {"level": "central", "job_category": "engineering/IT"},
            education={"qualification": "B.Tech"},
        )
        assert 1 <= len(qs_central) <= 3
        assert all("site:" not in q.lower() for q in qs_central)
        qs_state = adapter.build_alternate_queries({"level": "state", "state_location": "Telangana", "job_category": "teaching"})
        assert all("site:" not in q.lower() for q in qs_state)
        assert any("Telangana" in q for q in qs_state)

        # 4. Strict domain spoofing rejection (gov.in.evil.com, fakegov.in, http://).
        assert is_official_govt_domain("https://ssc.gov.in/notice")[0] is True
        assert is_official_govt_domain("https://tspsc.nic.in/notice")[0] is True
        assert is_official_govt_domain("https://gov.in.evil.com/notice")[0] is False
        assert is_official_govt_domain("https://fakegov.in/notice")[0] is False
        assert is_official_govt_domain("http://ssc.gov.in/notice")[0] is False

        # 5. Text / DMY date parsing + publication/closing date order validation.
        n_dmy = _parse_notification_from_text(
            job_id="J_DMY",
            url="https://ssc.gov.in/n1",
            title="Notice",
            text="Published 01/12/2026. Qualification: Graduate degree. Age limit 18 to 30 years. Last date 31 March 2027.",
            level_hint="central",
            state_hint="",
            today=date(2026, 12, 30),
        )
        assert n_dmy.publication_date == "2026-12-01"
        assert n_dmy.deadline == "2027-03-31"
        assert n_dmy.freshness_status == "current"

        n_bad_order = _parse_notification_from_text(
            job_id="J_BAD",
            url="https://ssc.gov.in/n2",
            title="Bad Order Notice",
            text="Published 2027-05-01. Qualification: Graduate degree. Age limit 18 to 30 years. Last date 2027-02-01.",
            level_hint="central",
            state_hint="",
            today=date(2026, 12, 30),
        )
        assert n_bad_order.freshness_status == "incomplete"
        assert n_bad_order.evidence_by_field.get("date_validation") == "deadline_before_publication_or_start"

    asyncio.run(run())
