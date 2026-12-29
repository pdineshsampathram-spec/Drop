"""End-to-end offline tests for DROP Sprint 1.5: Autonomous Workflow Engine + Govt Job Assistant.

All fixtures use 100% synthetic fake applicant data and mock portals.
Zero real government submissions, zero live network calls, zero restarts,
zero sensitive real identity data.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from freefall.automation.feedback import format_rich_approval_prompt
from freefall.automation.job_application import (
    ApplicantProfile,
    DemoGovtJobPortal,
    FormField,
    NEVER_INFER_FIELDS,
    RecruitmentNotification,
    build_demo_govt_job_fixture,
    evaluate_eligibility,
    is_official_govt_domain,
    map_form_fields,
)
from freefall.automation.voice_map import parse_job_application_request
from freefall.automation.workflow_engine import (
    AutonomousWorkflowTracker,
    ScopedApproval,
    WorkflowState,
    scrub_sensitive_checkpoint_data,
    validate_transition,
)
from freefall.config import Config
from freefall.conversation import ConversationResponder
from freefall.intent_router import IntentRouter
from freefall.safety.risk_policy import (
    RiskTier,
    classify_action,
    classify_return_context,
    make_form_fill_scope,
)
from freefall.server.session import Session
from freefall.tasks import TaskStore


class _FakeGemini:
    name = "gemini:gemini-3.5-flash-lite"
    supports_images = False
    supports_audio_in = False

    def __init__(self, reply: str = "Eligibility summary based on non-sensitive data.") -> None:
        self.reply = reply
        self.seen_prompts: list[str] = []

    async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
        self.seen_prompts.append("\n".join(m.content for m in messages))
        yield self.reply


def test_en_te_tenglish_job_goal_recognition_and_plan_only_exclusion() -> None:
    examples = [
        "I want to apply for a government job. Help me.",
        "Find suitable government jobs based on my qualifications.",
        "Help me complete this job application.",
        "Naku government job apply cheyyali. Naaku help cheyyi.",
        "Na qualification ki suitable government jobs find cheyyi.",
        "Application form fill cheyadaniki help cheyyi.",
        "నాకు ప్రభుత్వ ఉద్యోగానికి దరఖాస్తు చేయాలి. నాకు సహాయం చేయి.",
        "నా అర్హతలకు సరిపోయే ప్రభుత్వ ఉద్యోగాలను కనుగొను.",
        "ఈ ఉద్యోగ దరఖాస్తు ఫారమ్ నింపడానికి సహాయం చేయి.",
    ]
    for phrase in examples:
        intent = parse_job_application_request(phrase)
        assert intent is not None, f"missed: {phrase}"

    assert parse_job_application_request("Make a plan to apply for a government job.") is None
    assert parse_job_application_request("Search YouTube for government job tutorials.") is None


def test_return_context_classification_and_rich_approval_prompt() -> None:
    # 1. ChatGPT composer plain Return -> consequential external send (confirm!)
    chat_el = {"role": "AXTextArea", "title": "Ask ChatGPT"}
    c_send = classify_return_context(chat_el, bundle_id="com.brave.Browser", current_url="https://chatgpt.com/", focus_verified=True)
    assert c_send.context == "chatgpt_or_chat_send"
    assert c_send.requires_confirmation is True
    assert c_send.prefer_semantic_control is True

    # 2. ChatGPT Shift+Return multiline newline -> Tier 1 safe newline
    c_nl = classify_return_context(chat_el, bundle_id="com.brave.Browser", keys_down={"shift", "return"}, focus_verified=True)
    assert c_nl.context == "multiline_editor_newline"
    assert c_nl.requires_confirmation is False

    # 3. Local editor multiline textarea -> Tier 1 newline
    c_ed = classify_return_context({"role": "AXTextArea", "title": "Notes"}, bundle_id="com.apple.TextEdit", focus_verified=True)
    assert c_ed.context == "multiline_editor_newline"
    assert c_ed.requires_confirmation is False

    # 4. Single-line search field -> Tier 1
    c_srch = classify_return_context({"role": "AXSearchField", "title": "Search"}, focus_verified=True)
    assert c_srch.context == "single_line_search"
    assert c_srch.requires_confirmation is False

    # 5. Final Submit button -> Tier 3 strong confirmation
    c_sub = classify_return_context({"role": "AXButton", "title": "Final Submit"}, focus_verified=True)
    assert c_sub.context == "submit_button_activation"
    assert c_sub.tier == RiskTier.TIER_3_HIGH_IMPACT
    assert c_sub.strong_confirmation is True

    # 6. Form input with submit button -> Tier 2 semantic preference
    c_form = classify_return_context({"role": "AXTextField", "title": "Full Name"}, has_associated_submit_button=True, focus_verified=True)
    assert c_form.context == "form_field_confirm"
    assert c_form.prefer_semantic_control is True

    # 7. Unknown focus -> fail closed
    c_unk = classify_return_context(None, focus_verified=False)
    assert c_unk.context == "unknown_focus" and c_unk.requires_confirmation is True

    # Rich 5-element prompts (EN / TE / Tenglish)
    for lang in ("en", "te", "mixed"):
        p = format_rich_approval_prompt(
            action_summary="fill 3 fields",
            target_site_or_app="demo-jobs.example.gov.in",
            data_affected="full_name, email",
            reversible=True,
            approval_phrase="yes, fill form",
            lang=lang,
        )
        assert "demo-jobs.example.gov.in" in p and "yes, fill form" in p


def test_scoped_risk_policy_and_scoped_approval_validation() -> None:
    scope = make_form_fill_scope(
        bundle_id="com.brave.Browser",
        domain="demo-jobs.example.gov.in",
        allowed_fields=("full_name", "email", "preferred_exam_city"),
        task_id="t1",
    )
    # Tier 0 read-only auto-allowed
    a_ro = classify_action(verb="inspect", bundle_id="com.brave.Browser")
    assert a_ro.tier == RiskTier.TIER_0_READ_ONLY and a_ro.auto_allowed is True

    # Approved field inside scope auto-allowed (no field-by-field re-prompt!)
    a_ok = classify_action(
        verb="el_type",
        bundle_id="com.brave.Browser",
        current_url="https://demo-jobs.example.gov.in/apply",
        target_element={"role": "AXTextField", "field_key": "full_name"},
        text="Aarav Demo",
        task_scope=scope,
    )
    assert a_ok.auto_allowed is True and a_ok.task_scoped is True

    # Unapproved field refused -> confirmation required
    a_bad_field = classify_action(
        verb="el_type",
        bundle_id="com.brave.Browser",
        current_url="https://demo-jobs.example.gov.in/apply",
        target_element={"role": "AXTextField", "field_key": "other_field"},
        text="value",
        task_scope=scope,
    )
    assert a_bad_field.auto_allowed is False and a_bad_field.requires_confirmation is True

    # Wrong domain refused
    a_bad_dom = classify_action(
        verb="el_type",
        bundle_id="com.brave.Browser",
        current_url="https://evil.example.com/apply",
        target_element={"role": "AXTextField", "field_key": "full_name"},
        text="Aarav Demo",
        task_scope=scope,
    )
    assert a_bad_dom.auto_allowed is False

    # Tier 3 payment / submit ALWAYS forces strong confirmation even inside active scope!
    a_pay = classify_action(
        verb="el_type",
        bundle_id="com.brave.Browser",
        current_url="https://demo-jobs.example.gov.in/apply",
        target_element={"role": "AXButton", "title": "Pay Now"},
        task_scope=scope,
    )
    assert a_pay.tier == RiskTier.TIER_3_HIGH_IMPACT and a_pay.strong_confirmation is True and a_pay.auto_allowed is False

    # ScopedApproval checks domain, action, files, session, exhaustion, expiry, digest
    apr = ScopedApproval(
        purpose="upload",
        task_id=1,
        session_id="s1",
        conversation_id="c1",
        target_domain="demo-jobs.example.gov.in",
        allowed_actions=frozenset({"upload_document"}),
        selected_files=frozenset({"/tmp/degree.pdf"}),
        max_uses=1,
        ttl_s=60.0,
    )
    assert apr.validate_use(action="upload_document", domain="evil.com", session_id="s1", task_id=1, files=("/tmp/degree.pdf",)) == (False, "domain_mismatch")
    assert apr.validate_use(action="submit_application", domain="demo-jobs.example.gov.in", session_id="s1", task_id=1) == (False, "action_not_in_scope")
    assert apr.validate_use(action="upload_document", domain="demo-jobs.example.gov.in", session_id="s1", task_id=1, files=("/tmp/other.pdf",)) == (False, "file_not_in_scope")
    assert apr.validate_use(action="upload_document", domain="demo-jobs.example.gov.in", session_id="s2", task_id=1) == (False, "session_mismatch")
    assert apr.validate_use(action="upload_document", domain="demo-jobs.example.gov.in", session_id="s1", task_id=1, files=("/tmp/degree.pdf",), consume=True) == (True, "allowed")
    assert apr.validate_use(action="upload_document", domain="demo-jobs.example.gov.in", session_id="s1", task_id=1, files=("/tmp/degree.pdf",)) == (False, "approval_exhausted")


def test_workflow_state_machine_and_privacy_controls(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        validate_transition(WorkflowState.UNDERSTANDING, WorkflowState.COMPLETED)

    store = TaskStore(tmp_path / "wf.sqlite", persist_goals=False)
    try:
        tracker = AutonomousWorkflowTracker(tasks=store, session_id="s1", conversation_id="c1", objective="Demo")
        tracker.transition(WorkflowState.PLANNING)
        tracker.transition(WorkflowState.EXECUTING)
        tracker.transition(WorkflowState.VALIDATING)
        # Cannot mark COMPLETED without verified evidence!
        with pytest.raises(ValueError):
            tracker.transition(WorkflowState.COMPLETED)
        tracker.record_verified_result(kind="ref", summary="ok", count=1)
        tracker.transition(WorkflowState.COMPLETED)
        assert store.get(tracker.task_id).status == "done"

        # Privacy scrubber strips identity numbers and forbidden keys
        scrubbed = scrub_sensitive_checkpoint_data(
            {
                "ok": True,
                "aadhaar": "9999 8888 7777",
                "otp": "123456",
                "note": "fake id 1234 5678 9012 and ABCDE1234F",
            }
        )
        assert "aadhaar" not in scrubbed and "otp" not in scrubbed
        assert "1234 5678 9012" not in scrubbed["note"]
        assert "ABCDE1234F" not in scrubbed["note"]
    finally:
        store.close()

    # Profile NEVER_INFER & NEVER_SEND_TO_GEMINI
    prof = ApplicantProfile()
    for field_name in sorted(NEVER_INFER_FIELDS):
        with pytest.raises(ValueError):
            prof.set_field("sensitive_declarations", field_name, "guessed", user_confirmed=False, inferred=True)
    prof.set_field("education", "qualification", "B.Tech")
    prof.set_field("identity", "aadhaar", "0000 0000 0000", user_confirmed=True)
    prof.set_field("sensitive_declarations", "caste_category", "DECLARED_FAKE", user_confirmed=True)
    redacted = prof.redact_for_llm()
    assert "aadhaar" not in json.dumps(redacted)
    assert "caste_category" not in json.dumps(redacted)
    assert redacted["education"]["qualification"] == "B.Tech"


def test_official_domain_and_eligibility_uncertainty() -> None:
    assert is_official_govt_domain("https://ssc.gov.in/notice.pdf")[0] is True
    assert is_official_govt_domain("https://random-jobs.example.com/notice")[0] is False
    assert is_official_govt_domain("http://ssc.gov.in/notice.pdf")[0] is False

    note = RecruitmentNotification(
        job_id="J1",
        title="Analyst",
        organization="Demo Dept",
        portal_url="https://ssc.gov.in/apply",
        notification_url="https://ssc.gov.in/notice.pdf",
        level="central",
        state_or_location="All India",
        required_qualification="Graduate",
        min_age=18,
        max_age=30,
        age_cutoff_date="2026-08-01",
        official_verified=True,
    )
    prof = ApplicantProfile()
    # Missing qualification & DOB -> NEVER declared eligible!
    status, _ = evaluate_eligibility(note, prof)
    assert status == "needs_clarification"

    # Provide degree + valid DOB -> appears_eligible
    prof.set_field("education", "qualification", "B.Tech Computer Science")
    prof.set_field("identity", "date_of_birth", "2000-07-01")
    status2, _ = evaluate_eligibility(note, prof)
    assert status2 == "appears_eligible"

    # Outside age cutoff -> appears_ineligible
    prof.set_field("identity", "date_of_birth", "1990-01-01")
    status3, _ = evaluate_eligibility(note, prof)
    assert status3 == "appears_ineligible"

    # Unverified unofficial source -> cannot_verify
    note_unv = RecruitmentNotification(**{**note.__dict__, "official_verified": False})
    prof.set_field("identity", "date_of_birth", "2000-07-01")
    assert evaluate_eligibility(note_unv, prof)[0] == "cannot_verify"

    # Declaration checkbox never auto-ticked; CAPTCHA/OTP routed to Guide Mode
    fields = [
        FormField("f1", "captcha", "CAPTCHA", "AXTextField", "captcha"),
        FormField("f2", "legal_declaration", "I declare facts are true", "AXCheckBox", "checkbox"),
    ]
    _, _, guides = map_form_fields(fields, prof)
    assert {g.blocker for g in guides} == {"captcha", "human_declaration"}


def test_full_demo_govt_job_application_end_to_end_and_session_entry(tmp_path: Path) -> None:
    async def run():
        store = TaskStore(tmp_path / "demo.sqlite", persist_goals=False)
        fake_llm = _FakeGemini()
        fake_degree = tmp_path / "fake_degree.pdf"
        fake_degree.write_bytes(b"%PDF-1.4\n% synthetic demo degree\n")

        try:
            # 1. Verify Session.handle_turn() recognizes Tenglish entry point!
            cfg = Config(free_tier_only=True, stt="off", decider="local", provider="fake:scripted")
            session = Session(cfg, ws=None, task_store=store)
            session.intent_router = IntentRouter(allow_classifier=False)
            session.responder = ConversationResponder(fake_llm)
            # Unconfigured portal fails honestly (no fake live jobs)
            t_unconf = await session.handle_turn("Naku government job apply cheyyali. Help cheyyi.")
            assert t_unconf["job_application"]["error_code"] == "portal_backend_unavailable"

            # Wire controlled demo portal fixture
            session.configure_job_application_workflow(
                portal_factory=DemoGovtJobPortal,
                trusted_demo_domains=frozenset({DemoGovtJobPortal.DEMO_DOMAIN}),
                ack_output_dir=tmp_path / "acks",
            )
            t_entry = await session.handle_turn("Naku government job apply cheyyali. Help cheyyi.")
            assert t_entry["job_application"]["state"] == "clarifying"
            assert t_entry["job_application"]["clarification_field"] == "level"
            assert t_entry["job_application"]["language"] == "mixed"

            # 2. Full controlled 21-step workflow run
            wf, portal = build_demo_govt_job_fixture(
                tasks=store,
                provider=fake_llm,
                session_id=session.id,
                conversation_id=session.conversation_id,
                language="mixed",
                ack_output_dir=tmp_path / "acks",
            )
            # One-at-a-time clarification questions
            assert wf.start_or_collect_preferences().clarification.field_name == "level"
            wf.profile.set_field("preferences", "level", "central")
            assert wf.start_or_collect_preferences().clarification.field_name == "qualification"
            wf.profile.set_field("education", "qualification", "B.Tech")
            assert wf.start_or_collect_preferences().clarification.field_name == "passing_year"
            wf.profile.set_field("education", "passing_year", "2024")

            # Discover official jobs (rejects unofficial aggregator!)
            r_disc = wf.start_or_collect_preferences()
            assert r_disc.state == WorkflowState.AWAITING_USER_INPUT
            assert len(r_disc.payload["notifications"]) == 1
            assert len(r_disc.payload["rejected"]) == 1

            # Select vacancy -> missing DOB clarification (never guessed!)
            r_sel = wf.select_job("DEMO-SSC-2026-01")
            assert r_sel.state == WorkflowState.AWAITING_USER_INPUT
            assert r_sel.clarification.field_name == "date_of_birth"

            # Provide fake applicant data (NEVER real identity info!)
            wf.profile.set_field("identity", "date_of_birth", "2002-05-15")
            wf.profile.set_field("identity", "aadhaar", "0000 1111 2222", user_confirmed=True)
            wf.profile.set_field("contact", "full_name", "Fake Applicant")
            wf.profile.set_field("contact", "email", "fake.applicant@example.com")
            wf.profile.set_field("preferences", "preferred_exam_city", "Hyderabad")
            wf.profile.set_field("document_refs", "degree_certificate", str(fake_degree))

            # Re-select -> eligibility verified -> Gemini summary (redacted!) -> Tier 2 fill approval
            r_fill_wait = wf.select_job("DEMO-SSC-2026-01")
            assert r_fill_wait.state == WorkflowState.AWAITING_APPROVAL
            await wf.summarize_eligibility_with_llm()
            assert "0000 1111 2222" not in "\n".join(fake_llm.seen_prompts)

            # Wrong domain rejected on approval!
            assert wf.approve_form_fill(domain="evil.example.com")[0] is False
            assert wf.approve_form_fill(domain=DemoGovtJobPortal.DEMO_DOMAIN)[0] is True

            # Simulate dynamic page version bump -> auto re-ground fills verified values!
            portal.page_version = 2
            r_up_wait = wf.fill_approved_fields()
            assert r_up_wait.state == WorkflowState.AWAITING_APPROVAL
            assert r_up_wait.approval_required["purpose"] == "document_upload"

            # Separate document upload approval -> hits CAPTCHA Guide Mode!
            r_guide_cap = wf.approve_and_upload_documents(
                domain=DemoGovtJobPortal.DEMO_DOMAIN,
                selected_files=(str(fake_degree),),
            )
            assert r_guide_cap.state == WorkflowState.GUIDE_MODE
            assert r_guide_cap.guide_mode.blocker == "captcha"

            # User completes CAPTCHA manually -> hits legal declaration Guide Mode (never auto-ticked!)
            portal.values["el_cap"] = "MANUAL-CAPTCHA-DONE"
            r_guide_decl = wf.resume_from_guide_mode()
            assert r_guide_decl.state == WorkflowState.GUIDE_MODE
            assert r_guide_decl.guide_mode.blocker == "human_declaration"

            # User ticks declaration manually -> separate PAYMENT approval (INR 100)!
            portal.values["el_decl"] = "checked"
            r_pay_wait = wf.resume_from_guide_mode()
            assert r_pay_wait.state == WorkflowState.READY_FOR_FINAL_APPROVAL
            assert r_pay_wait.payload["payment_required"] is True
            # Cannot submit before separate payment approval!
            assert wf.approve_and_submit(domain=DemoGovtJobPortal.DEMO_DOMAIN).error_code == "approval_required"

            # Separate payment -> separate FINAL SUBMISSION approval!
            r_sub_wait = wf.approve_and_pay_fee(domain=DemoGovtJobPortal.DEMO_DOMAIN)
            assert r_sub_wait.state == WorkflowState.READY_FOR_FINAL_APPROVAL
            assert r_sub_wait.approval_required["purpose"] == "final_application_submission"

            # Final submit -> verified mock ref + ack file!
            r_done = wf.approve_and_submit(domain=DemoGovtJobPortal.DEMO_DOMAIN)
            assert r_done.state == WorkflowState.COMPLETED
            assert r_done.payload["reference"] == "DEMO-APP-2026-0042"
            assert Path(r_done.payload["ack_path"]).exists()
            assert portal.submit_calls == 1

            # Duplicate submission prevented!
            r_dup = wf.approve_and_submit(domain=DemoGovtJobPortal.DEMO_DOMAIN)
            assert r_dup.error_code == "duplicate_submission_prevented"
            assert portal.submit_calls == 1

            # Privacy check: zero fake Aadhaar/name/email in SQLite checkpoint or task_events!
            ckpt = store.load_task_checkpoint(wf.tracker.task_id)
            evs = store.task_events(wf.tracker.task_id, limit=50)
            blob = json.dumps(ckpt) + " " + " ".join(e.detail for e in evs)
            assert "0000 1111 2222" not in blob
            assert "fake.applicant@example.com" not in blob
            assert "Fake Applicant" not in blob
            assert store.get(wf.tracker.task_id).status == "done"

            await session.close()
        finally:
            store.close()

    asyncio.run(run())
