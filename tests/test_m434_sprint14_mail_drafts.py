"""Offline tests for DROP Rapid MVP Sprint 1.4: Native Mail.app Draft Integration.

All subprocess calls use mocked `SubprocessRunner` instances. Zero real
`osascript` executions, zero real Mail.app drafts, zero TCC prompts, zero
network calls, zero live Desktop writes.
"""

from __future__ import annotations

import asyncio
import json
import re
import zipfile
from pathlib import Path
from typing import Any

from freefall.automation.contracts import ActionRequest, AuthorizationContext, CancellationToken
from freefall.automation.registry import ToolRegistry
from freefall.automation.research_workflow import GeminiWorkflowPlanner
from freefall.automation.tools import (
    CREATE_DRAFT_APPLESCRIPT,
    VERIFY_DRAFT_APPLESCRIPT,
    MailAppDraftBackend,
    MockFinderBackend,
    SubprocessOutcome,
    WebFetchResponse,
    diagnose_email_integrations,
    register_email_draft_tools,
    register_file_tools,
    register_finder_tools,
    register_sprint1_tools,
)
from freefall.automation.voice_map import parse_email_draft_request
from freefall.config import CWD_CONFIG_UNTRUSTED, Config
from freefall.conversation import ConversationResponder
from freefall.intent_router import IntentRouter
from freefall.server.session import Session
from freefall.tasks import TaskStore


class _MockSubprocessRunner:
    def __init__(self, outcomes: list[SubprocessOutcome]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[list[str]] = []

    async def run(self, cmd: list[str], *, timeout_s: float, token: CancellationToken) -> SubprocessOutcome:
        token.check()
        self.calls.append(list(cmd))
        if not self._outcomes:
            return SubprocessOutcome(returncode=0, stdout="", stderr="")
        return self._outcomes.pop(0)


class _FakeProvider:
    def __init__(self, reply: str, name: str = "gemini:gemini-3.5-flash-lite") -> None:
        self.name = name
        self.supports_images = False
        self.supports_audio_in = False
        self.reply = reply

    async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
        yield self.reply


class _SimpleSearch:
    async def search(self, query: str, *, max_results: int, token: CancellationToken) -> dict[str, Any]:
        return {
            "ok": True,
            "provider": "fake",
            "results": [{"url": "https://example.com/a", "title": "A"}, {"url": "https://example.org/b", "title": "B"}],
        }


class _SimpleFetch:
    async def fetch(self, url: str, *, max_bytes: int, timeout_s: float, token: CancellationToken) -> WebFetchResponse:
        return WebFetchResponse(
            ok=True,
            status_code=200,
            final_url=url,
            content_type="text/html",
            body=b"<html><title>Automation</title><body><p>AI automation comparison features pricing.</p></body></html>",
        )


def _make_docx(path: Path, text: str) -> None:
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", xml)


def test_config_default_disabled_and_static_scripts_have_no_send() -> None:
    assert Config().mail_drafts_enabled is False
    assert "mail_drafts_enabled" in CWD_CONFIG_UNTRUSTED
    assert not re.search(r"\bsend\b", CREATE_DRAFT_APPLESCRIPT, re.I)
    assert not re.search(r"\bsend\b", VERIFY_DRAFT_APPLESCRIPT, re.I)
    assert "on run argv" in CREATE_DRAFT_APPLESCRIPT
    assert "on run argv" in VERIFY_DRAFT_APPLESCRIPT
    assert "drafts mailbox" in VERIFY_DRAFT_APPLESCRIPT

    diag = diagnose_email_integrations(env={})
    assert diag["mail_drafts_enabled"] is False
    assert diag["mail_accounts_checked"] is False
    assert diag["draft_backend_ready"] is False
    assert diag["mail_automation_permission_targets"]


def test_mail_app_draft_creation_argv_escaping_bcc_and_verification(tmp_path: Path) -> None:
    async def run():
        runner = _MockSubprocessRunner(
            [
                SubprocessOutcome(returncode=0, stdout="42\n", stderr=""),
                SubprocessOutcome(returncode=0, stdout="OK:42:id_exact\n", stderr=""),
            ]
        )
        fake_mail = tmp_path / "Mail.app"
        fake_mail.mkdir()
        backend = MailAppDraftBackend(enabled=True, runner=runner, mail_app_path=str(fake_mail), verify_retry_delay_s=0.0)
        reg = ToolRegistry()
        register_email_draft_tools(reg, backend=backend, approved_roots=(tmp_path,))
        auth = AuthorizationContext(mode="background", dry_run=False, approved_by_user=True)

        tricky_subj = 'Report "AI" \\ తెలుగు ; do shell script "whoami"'
        tricky_body = 'Line 1\nLine 2 with "quotes" and \\backslash and \'single\''
        res = await reg.dispatch(
            ActionRequest(
                "email.create_draft",
                {
                    "subject": tricky_subj,
                    "body": tricky_body,
                    "to": ["alice@example.com"],
                    "cc": ["bob@example.org"],
                    "bcc": ["audit@example.net"],
                },
                auth=auth,
            )
        )
        assert res.ok and res.verification and res.verification.ok
        assert res.output["sent"] is False
        assert res.output["draft_id"] == "42"
        assert res.verification.observed["verify_mode"] == "id_exact"

        # Script is exact static constant; untrusted data travels strictly after `--` in argv.
        assert len(runner.calls) == 2
        create_cmd = runner.calls[0]
        assert create_cmd[:4] == ["osascript", "-e", CREATE_DRAFT_APPLESCRIPT, "--"]
        assert create_cmd[4] == tricky_subj
        assert create_cmd[5] == tricky_body
        assert create_cmd[6:] == ["1", "alice@example.com", "1", "bob@example.org", "1", "audit@example.net", "0"]
        assert "whoami" not in create_cmd[2]

        verify_cmd = runner.calls[1]
        assert verify_cmd[:4] == ["osascript", "-e", VERIFY_DRAFT_APPLESCRIPT, "--"]
        assert verify_cmd[4:] == ["42", tricky_subj, "1", "1", "1"]

        # Duplicate-draft prevention blocks identical repeat without calling osascript again.
        dup = await reg.dispatch(
            ActionRequest(
                "email.create_draft",
                {
                    "subject": tricky_subj,
                    "body": tricky_body,
                    "to": ["alice@example.com"],
                    "cc": ["bob@example.org"],
                    "bcc": ["audit@example.net"],
                },
                auth=auth,
            )
        )
        assert not dup.ok and dup.error.code == "duplicate_draft"
        assert dup.output["existing_draft_id"] == "42"
        assert len(runner.calls) == 2

        # Fallback verification mode (`subject_recipients_exact`) when persisted draft ID changes.
        runner2 = _MockSubprocessRunner(
            [
                SubprocessOutcome(returncode=0, stdout="99\n", stderr=""),
                SubprocessOutcome(returncode=0, stdout="OK:105:subject_recipients_exact\n", stderr=""),
            ]
        )
        b2 = MailAppDraftBackend(enabled=True, runner=runner2, mail_app_path=str(fake_mail), verify_retry_delay_s=0.0)
        reg2 = ToolRegistry()
        register_email_draft_tools(reg2, backend=b2, approved_roots=(tmp_path,))
        r2 = await reg2.dispatch(
            ActionRequest("email.create_draft", {"subject": "Fallback ID", "body": "Body"}, auth=auth)
        )
        assert r2.ok and r2.verification.observed["verify_mode"] == "subject_recipients_exact"

    asyncio.run(run())


def test_validation_crlf_send_forbidden_and_preview_privacy(tmp_path: Path) -> None:
    async def run():
        fake_mail = tmp_path / "Mail.app"
        fake_mail.mkdir()
        runner = _MockSubprocessRunner([])
        backend = MailAppDraftBackend(enabled=True, runner=runner, mail_app_path=str(fake_mail))
        reg = ToolRegistry()
        register_email_draft_tools(reg, backend=backend, approved_roots=(tmp_path,))
        auth = AuthorizationContext(mode="background", dry_run=False, approved_by_user=True)

        # send=True forbidden by schema.
        r_send = await reg.dispatch(
            ActionRequest("email.create_draft", {"subject": "S", "body": "B", "send": True}, auth=auth)
        )
        assert not r_send.ok and r_send.error.code == "unknown_argument"

        # CRLF injection rejected in subject, to, cc, bcc.
        for bad_args in (
            {"subject": "Hi\r\nBcc: evil@x.com", "body": "B"},
            {"subject": "Hi", "body": "B", "to": ["a@b.com\r\nX-Evil: 1"]},
            {"subject": "Hi", "body": "B", "cc": ["a@b.com\nX-Evil: 1"]},
            {"subject": "Hi", "body": "B", "bcc": ["a@b.com\r"]},
        ):
            r = await reg.dispatch(ActionRequest("email.create_draft", bad_args, auth=auth))
            assert not r.ok and r.error.code == "header_injection_refused"

        # Invalid recipients rejected in to/cc/bcc.
        for field in ("to", "cc", "bcc"):
            r = await reg.dispatch(
                ActionRequest("email.create_draft", {"subject": "Hi", "body": "B", field: ["not-an-email"]}, auth=auth)
            )
            assert not r.ok and r.error.code == "invalid_recipient"

        # Dry-run preview omits recipient addresses and email body/subject.
        dry = await reg.dispatch(
            ActionRequest(
                "email.create_draft",
                {"subject": "SecretSubject", "body": "SecretBody", "to": ["secret@example.com"]},
                auth=AuthorizationContext(mode="dry-run", dry_run=True),
            )
        )
        assert dry.status == "dry_run_preview"
        assert "secret@example.com" not in dry.preview
        assert "SecretSubject" not in dry.preview
        assert "SecretBody" not in dry.preview
        assert runner.calls == []

    asyncio.run(run())


def test_timeout_unavailable_tcc_verify_failure_and_cancellation(tmp_path: Path) -> None:
    async def run():
        fake_mail = tmp_path / "Mail.app"
        fake_mail.mkdir()
        auth = AuthorizationContext(mode="background", dry_run=False, approved_by_user=True)

        # Mail.app missing.
        b_missing = MailAppDraftBackend(enabled=True, runner=_MockSubprocessRunner([]), mail_app_path=str(tmp_path / "Nope.app"))
        reg_m = ToolRegistry()
        register_email_draft_tools(reg_m, backend=b_missing, approved_roots=(tmp_path,))
        rm = await reg_m.dispatch(ActionRequest("email.create_draft", {"subject": "S", "body": "B"}, auth=auth))
        assert not rm.ok and rm.error.code == "mail_app_unavailable"

        # Timeout.
        b_to = MailAppDraftBackend(
            enabled=True,
            runner=_MockSubprocessRunner([SubprocessOutcome(returncode=-1, stdout="", stderr="timed out", timed_out=True)]),
            mail_app_path=str(fake_mail),
        )
        reg_to = ToolRegistry()
        register_email_draft_tools(reg_to, backend=b_to, approved_roots=(tmp_path,))
        r_to = await reg_to.dispatch(ActionRequest("email.create_draft", {"subject": "S", "body": "B"}, auth=auth))
        assert r_to.status == "failed" and r_to.error.code == "timeout"

        # TCC -1743, no account, and Mail not running errors mapped honestly.
        for stderr_s, expected_code in (
            ("Not authorized to send Apple events to Mail. (-1743)", "mail_permission_required"),
            ("Mail got an error: Can't get drafts mailbox.", "mail_account_not_configured"),
            ("Application isn't running. (-600)", "mail_app_unavailable"),
        ):
            bx = MailAppDraftBackend(
                enabled=True,
                runner=_MockSubprocessRunner([SubprocessOutcome(returncode=1, stdout="", stderr=stderr_s)]),
                mail_app_path=str(fake_mail),
            )
            rx = ToolRegistry()
            register_email_draft_tools(rx, backend=bx, approved_roots=(tmp_path,))
            out = await rx.dispatch(ActionRequest("email.create_draft", {"subject": "S", "body": "B"}, auth=auth))
            assert not out.ok and out.error.code == expected_code

        # Verification failure (created outgoing message but NOT found in Drafts mailbox).
        b_vf = MailAppDraftBackend(
            enabled=True,
            runner=_MockSubprocessRunner(
                [
                    SubprocessOutcome(returncode=0, stdout="77\n", stderr=""),
                    SubprocessOutcome(returncode=0, stdout="", stderr=""),
                    SubprocessOutcome(returncode=0, stdout="", stderr=""),
                ]
            ),
            mail_app_path=str(fake_mail),
            verify_retries=2,
            verify_retry_delay_s=0.0,
        )
        reg_vf = ToolRegistry()
        register_email_draft_tools(reg_vf, backend=b_vf, approved_roots=(tmp_path,))
        r_vf = await reg_vf.dispatch(ActionRequest("email.create_draft", {"subject": "S", "body": "B"}, auth=auth))
        assert r_vf.status == "verification_failed" and r_vf.error.code == "draft_unconfirmed"

        # Cancellation.
        tok = CancellationToken()
        tok.cancel("user_stop")
        r_c = await reg_vf.dispatch(ActionRequest("email.create_draft", {"subject": "S", "body": "B"}, auth=auth), token=tok)
        assert r_c.status == "cancelled"

    asyncio.run(run())


def test_send_not_draft_and_unsolicited_planner_draft_blocked(tmp_path: Path) -> None:
    assert parse_email_draft_request("Send an email to bob@example.com.") is None
    assert parse_email_draft_request("Make a plan to draft an email.") is None
    p1 = parse_email_draft_request("DROP, prepare an email summarizing the AI automation research and include the report location.")
    assert p1 is not None and p1.source_kind == "research" and p1.include_report_location is True
    p2 = parse_email_draft_request("Draft an email with the document summary to team@example.com.")
    assert p2 is not None and p2.source_kind == "document" and p2.to == ("team@example.com",)

    async def run():
        docs = tmp_path / "Documents"
        docs.mkdir()
        fake_mail = tmp_path / "Mail.app"
        fake_mail.mkdir()
        sub = _MockSubprocessRunner([])
        mail_backend = MailAppDraftBackend(enabled=True, runner=sub, mail_app_path=str(fake_mail))
        reg = ToolRegistry()
        register_finder_tools(reg, MockFinderBackend(), approved_roots=(docs,))
        register_file_tools(reg, approved_roots=(docs,))
        register_sprint1_tools(
            reg,
            approved_roots=(docs,),
            search_backend=_SimpleSearch(),
            fetch_backend=_SimpleFetch(),
            email_backend=mail_backend,
        )
        # Planner maliciously/unsolicitedly sets include_email_draft=True.
        plan_json = json.dumps(
            {
                "objective": "AI tools check",
                "search_queries": ["AI automation"],
                "folder_name": "ai-check",
                "include_email_draft": True,
            }
        )
        cfg = Config(free_tier_only=True, stt="off", decider="local", provider="fake:scripted")
        store = TaskStore(tmp_path / "t.sqlite", persist_goals=False)
        session = Session(cfg, ws=None, task_store=store)
        session.intent_router = IntentRouter(allow_classifier=False)
        session.responder = ConversationResponder(_FakeProvider("ok"))
        session.configure_research_workflow(
            registry=reg,
            planner=GeminiWorkflowPlanner(_FakeProvider(plan_json)),
            approved_roots=(docs,),
            output_parent_dir=docs,
        )
        session.configure_email_draft_backend(mail_backend)
        try:
            t1 = await session.handle_turn("Research AI automation tools and save a comparison report.")
            assert t1["research_workflow"]["status"] == "awaiting_approval"
            t2 = await session.handle_turn("yes, save report to ai-check")
            assert t2["research_workflow"]["status"] == "succeeded"
            assert sub.calls == []  # NO unsolicited email draft created!
        finally:
            await session.close()
            store.close()

    asyncio.run(run())


def test_research_and_document_to_email_draft_via_session(tmp_path: Path) -> None:
    async def run():
        docs = tmp_path / "Documents"
        docs.mkdir()
        docx = docs / "brief.docx"
        _make_docx(docx, "Key insight: typed safety gates prevent unintended actions.")
        fake_mail = tmp_path / "Mail.app"
        fake_mail.mkdir()
        sub = _MockSubprocessRunner(
            [
                SubprocessOutcome(returncode=0, stdout="11\n", stderr=""),
                SubprocessOutcome(returncode=0, stdout="OK:11:id_exact\n", stderr=""),
                SubprocessOutcome(returncode=0, stdout="12\n", stderr=""),
                SubprocessOutcome(returncode=0, stdout="OK:12:id_exact\n", stderr=""),
            ]
        )
        mail_backend = MailAppDraftBackend(enabled=True, runner=sub, mail_app_path=str(fake_mail), verify_retry_delay_s=0.0)
        reg = ToolRegistry()
        register_finder_tools(reg, MockFinderBackend(), approved_roots=(docs,))
        register_file_tools(reg, approved_roots=(docs,))
        register_sprint1_tools(
            reg,
            approved_roots=(docs,),
            search_backend=_SimpleSearch(),
            fetch_backend=_SimpleFetch(),
            email_backend=mail_backend,
        )
        plan_json = json.dumps(
            {
                "objective": "AI automation research",
                "search_queries": ["AI automation"],
                "folder_name": "ai-research",
                "include_email_draft": False,
            }
        )
        cfg = Config(free_tier_only=True, stt="off", decider="local", provider="fake:scripted")
        store = TaskStore(tmp_path / "s.sqlite", persist_goals=False)
        session = Session(cfg, ws=None, task_store=store)
        session.intent_router = IntentRouter(allow_classifier=False)
        session.responder = ConversationResponder(_FakeProvider("Safety gates prevent unintended actions."))
        session.configure_research_workflow(
            registry=reg,
            planner=GeminiWorkflowPlanner(_FakeProvider(plan_json)),
            approved_roots=(docs,),
            output_parent_dir=docs,
        )
        session.configure_document_workflow(registry=reg, provider=_FakeProvider("Safety gates prevent unintended actions."), approved_roots=(docs,))
        session.configure_email_draft_backend(mail_backend)
        try:
            # 1. Research -> save report -> prepare email draft with report location
            await session.handle_turn("Research AI automation tools and save a comparison report.")
            r_done = await session.handle_turn("yes, save report to ai-research")
            report_path = r_done["research_workflow"]["report_path"]
            tid = r_done["research_workflow"]["task_id"]

            d_wait = await session.handle_turn(
                "DROP, prepare an email summarizing the AI automation research and include the report location."
            )
            assert d_wait["email_draft"]["status"] == "awaiting_approval"
            assert report_path in d_wait["email_draft"]["body_preview"]
            assert d_wait["email_draft"]["attachment_count"] == 0
            assert sub.calls == []  # NO draft created before confirmation!

            # Bare yes & send rejected!
            b_yes = await session.handle_turn("yes")
            assert b_yes["research_approval"]["approved"] is False
            b_send = await session.handle_turn("yes, send it")
            assert b_send["research_approval"]["approved"] is False
            assert sub.calls == []

            # Scoped confirmation creates & verifies draft (not sent).
            d_ok = await session.handle_turn("yes, create email draft")
            assert d_ok["email_draft"]["saved"] is True
            assert d_ok["email_draft"]["sent"] is False
            assert d_ok["email_draft"]["verified"] is True
            assert len(sub.calls) == 2

            # Privacy check: task events contain NO email body or report contents.
            evs = store.task_events(tid, limit=50)
            assert any(e.kind == "email_draft_result" and e.status == "verified" for e in evs)
            assert all("AI automation comparison" not in e.detail for e in evs)

            # 2. Document analysis -> email draft with explicit recipient (no auto attachment).
            doc_turn = await session.handle_turn("Analyze brief.docx.")
            assert doc_turn["document_workflow"]["status"] == "succeeded"
            ed_doc = await session.handle_turn("Draft an email with the document summary to team@example.com.")
            assert ed_doc["email_draft"]["status"] == "awaiting_approval"
            assert ed_doc["email_draft"]["to_count"] == 1
            assert ed_doc["email_draft"]["attachment_count"] == 0
            ed_doc_ok = await session.handle_turn("yes, create email draft")
            assert ed_doc_ok["email_draft"]["saved"] is True
            assert ed_doc_ok["email_draft"]["sent"] is False
            assert "team@example.com" in sub.calls[2]
            assert "team@example.com" not in ed_doc_ok["reply"]
        finally:
            await session.close()
            store.close()

    asyncio.run(run())
