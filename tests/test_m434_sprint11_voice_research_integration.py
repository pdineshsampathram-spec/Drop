"""Full Session + workflow integration tests for DROP Rapid MVP Sprint 1.1.

Covers scenarios A through I end-to-end through `Session.handle_turn()`,
`IntentRouter`, `ResearchWorkflowRunner`, `ToolRegistry`, and `TaskStore`
using isolated `tmp_path` directories and controlled offline mocks.
Zero live Desktop writes, zero network calls, zero `.env` reads.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest

from freefall.automation.contracts import ActionRequest, AuthorizationContext, CancellationToken
from freefall.automation.registry import ToolRegistry
from freefall.automation.research_workflow import GeminiWorkflowPlanner, ResearchWorkflowRunner, WorkflowPlan
from freefall.automation.tools import (
    DuckDuckGoHtmlSearchBackend,
    HttpxWebFetchBackend,
    MacOSPDFKitExtractor,
    MailAppDraftBackend,
    MockFinderBackend,
    UnconfiguredEmailDraftBackend,
    WebFetchResponse,
    diagnose_email_integrations,
    register_file_tools,
    register_finder_tools,
    register_sprint1_tools,
)
from freefall.automation.voice_map import parse_research_workflow_request, parse_scoped_research_approval
from freefall.config import Config
from freefall.conversation import ConversationResponder
from freefall.intent_router import IntentRouter
from freefall.server.session import Session
from freefall.tasks import TaskStore


class _CountingPlannerProvider:
    def __init__(self, plan_payload: dict[str, Any], name: str = "gemini:gemini-3.5-flash-lite") -> None:
        self.name = name
        self.supports_images = False
        self.supports_audio_in = False
        self._payload = plan_payload
        self.calls = 0

    async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
        self.calls += 1
        yield json.dumps(self._payload)


class _CountingConvProvider:
    name = "gemini:gemini-3.5-flash-lite"
    supports_images = False
    supports_audio_in = False

    def __init__(self, reply_text: str) -> None:
        self.reply_text = reply_text
        self.calls = 0

    async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
        self.calls += 1
        yield self.reply_text


class _CountingSearch:
    def __init__(self, hits: list[dict[str, Any]]) -> None:
        self.hits = hits
        self.calls = 0

    async def search(self, query: str, *, max_results: int, token: CancellationToken) -> dict[str, Any]:
        token.check()
        self.calls += 1
        return {"ok": True, "provider": "controlled_test", "results": self.hits[:max_results]}


class _CountingFetch:
    def __init__(self, pages: dict[str, WebFetchResponse], *, cancel_on: str = "", token: CancellationToken | None = None) -> None:
        self.pages = pages
        self.cancel_on = cancel_on
        self.token = token
        self.calls = 0

    async def fetch(self, url: str, *, max_bytes: int, timeout_s: float, token: CancellationToken) -> WebFetchResponse:
        token.check()
        self.calls += 1
        if self.cancel_on and url == self.cancel_on and self.token is not None:
            self.token.cancel("user_cancelled")
            token.check()
        if url in self.pages:
            return self.pages[url]
        return WebFetchResponse(
            ok=False,
            status_code=404,
            final_url=url,
            error_code="page_inaccessible",
            message="HTTP 404",
        )


def _setup_session(
    tmp_path: Path,
    *,
    folder_name: str = "ai-automation-tools",
    include_email_draft: bool = False,
    conv_reply: str = "Here is a step-by-step plan (no actions executed).",
    with_404: bool = True,
):
    approved = tmp_path / "Documents"
    approved.mkdir(exist_ok=True)
    u1 = "https://example.com/tool-a"
    u2 = "https://example.org/tool-b"
    u3 = "https://dead.example.net/gone"
    unsafe = "http://10.0.0.5/internal"
    hits = [
        {"url": u1, "title": "Tool A"},
        {"url": u2, "title": "Tool B"},
        {"url": unsafe, "title": "Private Admin"},
    ]
    if with_404:
        hits.append({"url": u3, "title": "Missing Page"})
    search = _CountingSearch(hits)
    fetch = _CountingFetch(
        {
            u1: WebFetchResponse(
                ok=True,
                status_code=200,
                final_url=u1,
                content_type="text/html",
                body=b"<html><title>Tool A Review</title><body><h1>Tool A</h1><p>Automation workflow engine with typed safety checks.</p></body></html>",
            ),
            u2: WebFetchResponse(
                ok=True,
                status_code=200,
                final_url=u2,
                content_type="text/html",
                body=b"<html><title>Tool B Review</title><body><h1>Tool B</h1><p>Reliable automation engine supporting safety validation and docs.</p></body></html>",
            ),
        }
    )
    reg = ToolRegistry()
    register_finder_tools(reg, MockFinderBackend(), approved_roots=(approved,))
    register_file_tools(reg, approved_roots=(approved,))
    register_sprint1_tools(
        reg,
        approved_roots=(approved,),
        search_backend=search,
        fetch_backend=fetch,
        email_backend=UnconfiguredEmailDraftBackend(),
    )
    plan_payload = {
        "objective": "Compare AI automation tools",
        "search_queries": ["AI automation tools comparison"],
        "folder_name": folder_name,
        "report_filename": "report.md",
        "sources_filename": "sources.md",
        "include_email_draft": include_email_draft,
        "email_subject": "AI Automation Comparison",
        "selected_tools": [
            "web.search",
            "web.fetch_page",
            "fs.stat",
            "fs.create_folder",
            "fs.write_file",
            "fs.read_file",
            "email.create_draft",
        ],
    }
    planner_prov = _CountingPlannerProvider(plan_payload)
    conv_prov = _CountingConvProvider(conv_reply)
    cfg = Config(free_tier_only=True, stt="off", decider="local", provider="fake:scripted")
    store = TaskStore(tmp_path / "tasks.sqlite", persist_goals=False)
    session = Session(cfg, ws=None, task_store=store)
    session.intent_router = IntentRouter(allow_classifier=False)
    session.responder = ConversationResponder(conv_prov)
    session.configure_research_workflow(
        registry=reg,
        planner=GeminiWorkflowPlanner(planner_prov),
        approved_roots=(approved,),
        output_parent_dir=approved,
    )
    return session, store, approved, search, fetch, planner_prov, conv_prov, u1, u2, u3


def _make_minimal_pdf(path: Path, text: str) -> bytes:
    esc = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({esc}) Tj ET\n".encode("latin-1")
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> >> /MediaBox [0 0 612 792] /Contents 5 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1") + stream + b"endstream\nendobj\n",
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offs = [0]
    for obj in objs:
        offs.append(len(buf))
        buf.extend(obj)
    xref = len(buf)
    buf.extend(f"xref\n0 {len(offs)}\n0000000000 65535 f \n".encode("latin-1"))
    for o in offs[1:]:
        buf.extend(f"{o:010d} 00000 n \n".encode("latin-1"))
    buf.extend(f"trailer\n<< /Size {len(offs)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("latin-1"))
    data = bytes(buf)
    path.write_bytes(data)
    return data


def test_parser_en_te_tenglish_distinguishes_plan_youtube_questions_and_ambiguous() -> None:
    # Explicit English / Tenglish / Telugu
    r_en = parse_research_workflow_request("Research AI automation tools and save a comparison report.")
    assert r_en is not None and r_en.status == "run" and "ai automation tools" in r_en.topic.lower() and r_en.include_comparison

    r_en2 = parse_research_workflow_request("Research AI agents from multiple sources and create a report.")
    assert r_en2 is not None and r_en2.status == "run" and "ai agents" in r_en2.topic.lower()

    r_te_en = parse_research_workflow_request("AI automation tools research chesi comparison report save cheyyi.")
    assert r_te_en is not None and r_te_en.status == "run" and "ai automation tools" in r_te_en.topic.lower()

    r_te = parse_research_workflow_request("AI ఆటోమేషన్ టూల్స్ గురించి పరిశోధించి పోలికల నివేదికను సేవ్ చేయి.")
    assert r_te is not None and r_te.status == "run" and "ఆటోమేషన్" in r_te.topic and r_te.include_comparison

    # Ambiguous (missing subject) -> clarification
    r_amb1 = parse_research_workflow_request("Multiple sources nunchi research chesi report create cheyyi.")
    assert r_amb1 is not None and r_amb1.status == "ambiguous"
    r_amb2 = parse_research_workflow_request("Compare three approaches and save the results.")
    assert r_amb2 is not None and r_amb2.status == "ambiguous"

    # Must NOT steal plan-only, YouTube-only, or ordinary questions
    assert parse_research_workflow_request("Make a plan to research AI tools and save a report.") is None
    assert parse_research_workflow_request("Search YouTube for AI automation tutorials.") is None
    assert parse_research_workflow_request("Research AI agents on YouTube.") is None
    assert parse_research_workflow_request("What is AI automation?") is None

    # Scoped approval rules: bare yes never approves; unrelated action rejected
    assert parse_scoped_research_approval("yes", folder_name="ai-automation-tools").decision == "bare_affirmative_insufficient"
    assert parse_scoped_research_approval("avunu", folder_name="ai-automation-tools").decision == "bare_affirmative_insufficient"
    assert parse_scoped_research_approval("అవును", folder_name="ai-automation-tools").decision == "bare_affirmative_insufficient"
    assert parse_scoped_research_approval("yes, send the email", folder_name="ai-automation-tools").decision == "scope_mismatch"
    assert parse_scoped_research_approval("yes, save to /etc/bad", folder_name="ai-automation-tools").decision == "scope_mismatch"
    assert parse_scoped_research_approval("yes, save report to ai-automation-tools", folder_name="ai-automation-tools").decision == "approve"
    assert parse_scoped_research_approval("avunu, ai-automation-tools lo report save cheyyi", folder_name="ai-automation-tools").decision == "approve"
    assert parse_scoped_research_approval("వద్దు", folder_name="ai-automation-tools").decision == "deny"


def test_scenario_a_plan_only_stays_conversational_zero_tasks(tmp_path: Path) -> None:
    async def run():
        session, store, approved, search, fetch, planner_prov, conv_prov, *_ = _setup_session(tmp_path)
        try:
            turn = await session.handle_turn("Make a plan to research AI tools and save a report. Do not execute yet.")
            assert turn["decision"]["category"] == "conversation"
            assert turn["decision"]["routing_reason"] == "plan_only_request"
            assert conv_prov.calls == 1
            assert planner_prov.calls == 0
            assert search.calls == 0
            assert fetch.calls == 0
            assert store.list() == []
            assert list(approved.iterdir()) == []
        finally:
            await session.close()
            store.close()

    asyncio.run(run())


def test_scenarios_b_c_d_e_i_full_voice_approval_and_verification_lifecycle(tmp_path: Path) -> None:
    async def run():
        session, store, approved, search, fetch, planner_prov, conv_prov, u1, u2, u3 = _setup_session(
            tmp_path, include_email_draft=True
        )
        try:
            # B + C: Voice intent -> Gemini plan -> read-only research -> verify -> compare -> await scoped approval
            t1 = await session.handle_turn(
                "Research AI automation tools and save a comparison report and draft an email."
            )
            assert t1["research_workflow"]["status"] == "awaiting_approval"
            assert t1["expects_reply"] is True
            tid = t1["pending_research_approval"]["task_id"]
            assert planner_prov.calls == 1
            assert search.calls == 1
            assert fetch.calls == 3  # u1, u2, u3 (private IP rejected during search!)
            assert t1["research_workflow"]["verified_source_count"] == 2
            assert t1["research_workflow"]["failed_source_count"] == 1
            assert store.get(tid).status == "paused"
            assert list(approved.iterdir()) == []  # ZERO writes before approval!

            # D1: Bare "yes" MUST NOT authorize mutations
            t_bare = await session.handle_turn("yes")
            assert t_bare["research_approval"]["approved"] is False
            assert t_bare["research_approval"]["reason"] == "bare_yes_not_scoped"
            assert list(approved.iterdir()) == []

            # D2: Scope mismatch MUST NOT authorize mutations
            t_mis = await session.handle_turn("yes, send the email instead")
            assert t_mis["research_approval"]["approved"] is False
            assert t_mis["research_approval"]["reason"] == "unrelated_or_disallowed_action"
            assert list(approved.iterdir()) == []

            # Status query passes through WITHOUT consuming or cancelling pending approval
            t_stat = await session.handle_turn("What is the current progress?")
            assert t_stat["decision"]["category"] == "task_control"
            assert session._pending_research_approval is not None

            # D3: Valid scoped approval resumes SAME task_id without duplicate web calls
            t_ok = await session.handle_turn("yes, save report to ai-automation-tools")
            assert t_ok["research_approval"]["approved"] is True
            assert t_ok["research_approval"]["task_id"] == tid
            assert search.calls == 1  # precollected reused!
            assert fetch.calls == 3   # precollected reused!

            # I: Email draft unconfigured -> honest partial status (never fake saved)
            rw = t_ok["research_workflow"]
            assert rw["status"] == "partial"
            assert rw["email_draft"]["saved"] is False
            assert rw["email_draft"]["sent"] is False
            assert rw["email_draft"]["error_code"] == "email_integration_unavailable"
            assert store.get(tid).status == "partial"

            # E: Read-back & SHA-256 verification on saved files
            r_path = Path(rw["report_path"])
            s_path = Path(rw["sources_path"])
            assert hashlib.sha256(r_path.read_bytes()).hexdigest() == rw["report_sha256"]
            assert hashlib.sha256(s_path.read_bytes()).hexdigest() == rw["sources_sha256"]
            r_text = r_path.read_text(encoding="utf-8")
            s_text = s_path.read_text(encoding="utf-8")
            assert u1 in r_text and u2 in r_text and u3 in r_text
            assert "automation" in rw["comparison"]["shared_themes"]
            assert "10.0.0.5" in s_text and "unsafe_url" in s_text

            # Replayed approval cannot re-execute anything
            assert session._pending_research_approval is None
            assert "email integration" in t_ok["reply"].lower() or "email draft" in t_ok["reply"].lower()
        finally:
            await session.close()
            store.close()

    asyncio.run(run())


def test_scenarios_f_g_followup_cancel_and_resume_no_duplicates(tmp_path: Path) -> None:
    async def run():
        approved = tmp_path / "Documents"
        approved.mkdir()
        u1 = "https://example.com/a"
        u2 = "https://example.org/b"
        tok = CancellationToken()
        search = _CountingSearch([{"url": u1, "title": "A"}, {"url": u2, "title": "B"}])
        fetch_cancel = _CountingFetch(
            {
                u1: WebFetchResponse(ok=True, status_code=200, final_url=u1, content_type="text/html", body=b"<html><title>A</title><p>Verified A.</p></html>"),
                u2: WebFetchResponse(ok=True, status_code=200, final_url=u2, content_type="text/html", body=b"<html><title>B</title><p>Verified B.</p></html>"),
            },
            cancel_on=u2,
            token=tok,
        )
        reg = ToolRegistry()
        register_finder_tools(reg, MockFinderBackend(), approved_roots=(approved,))
        register_file_tools(reg, approved_roots=(approved,))
        register_sprint1_tools(reg, approved_roots=(approved,), search_backend=search, fetch_backend=fetch_cancel)
        store = TaskStore(tmp_path / "t.sqlite", persist_goals=False)
        try:
            runner = ResearchWorkflowRunner(reg, tasks=store, approved_roots=(approved,))
            plan = WorkflowPlan(objective="Recovery test", search_queries=("q",), folder_name="recover-dir")
            cancelled = await runner.run(
                "research q",
                output_parent_dir=approved,
                plan=plan,
                auth=AuthorizationContext(mode="background", dry_run=False, approved_by_user=True),
                token=tok,
            )
            assert cancelled.status == "cancelled"
            assert store.get(cancelled.task_id).status == "cancelled"
            assert not (approved / "recover-dir").exists()

            # Pre-populate verified folder + report checkpoint and resume.
            out_dir = approved / "recover-dir"
            out_dir.mkdir()
            report = out_dir / "report.md"
            orig = f"# Research Report: Recovery test\n\n{u1}\n{u2}\n"
            report.write_text(orig, encoding="utf-8")
            store.save_task_checkpoint(
                cancelled.task_id,
                {
                    "objective": "Recovery test",
                    "current_stage": "report_written",
                    "target_website_or_path": str(out_dir),
                    "completed_actions": [
                        {"action": "create_folder", "verified": True, "evidence": "dir_verified"},
                        {"action": "write_report", "verified": True, "evidence": "sha256_verified"},
                    ],
                    "pending_actions": [{"action": "write_sources", "mutating": True, "requires_verification": True}],
                },
            )
            fetch_ok = _CountingFetch(
                {
                    u1: WebFetchResponse(ok=True, status_code=200, final_url=u1, content_type="text/html", body=b"<html><title>A</title><p>Verified A.</p></html>"),
                    u2: WebFetchResponse(ok=True, status_code=200, final_url=u2, content_type="text/html", body=b"<html><title>B</title><p>Verified B.</p></html>"),
                }
            )
            reg2 = ToolRegistry()
            register_finder_tools(reg2, MockFinderBackend(), approved_roots=(approved,))
            register_file_tools(reg2, approved_roots=(approved,))
            register_sprint1_tools(reg2, approved_roots=(approved,), search_backend=search, fetch_backend=fetch_ok)
            runner2 = ResearchWorkflowRunner(reg2, tasks=store, approved_roots=(approved,))
            resumed = await runner2.run(
                "resume",
                output_parent_dir=approved,
                plan=plan,
                auth=AuthorizationContext(mode="background", dry_run=False, approved_by_user=True),
                resume_task_id=cancelled.task_id,
            )
            assert resumed.status == "succeeded"
            by_name = {s.name: s for s in resumed.steps}
            assert by_name["create_folder"].status == "skipped"
            assert by_name["write_report"].status == "skipped"
            assert report.read_text(encoding="utf-8") == orig

            # F: Follow-up append preserves original bytes
            follow = await runner2.append_followup(
                task_id=cancelled.task_id,
                report_path=report,
                heading="Next Steps",
                content="Review security boundaries before live deployment.",
                auth=AuthorizationContext(mode="background", dry_run=False, approved_by_user=True),
            )
            assert follow["ok"] is True and follow["prefix_preserved"] is True
            assert report.read_text(encoding="utf-8").startswith(orig)
        finally:
            store.close()

    asyncio.run(run())


def test_scenario_h_telugu_tenglish_routing_decline_and_clarification(tmp_path: Path) -> None:
    async def run():
        # 1. Tenglish run -> Telugu/Tenglish approval
        session, store, approved, *_ = _setup_session(tmp_path, folder_name="ai-automation-tools", with_404=False)
        try:
            t1 = await session.handle_turn("AI automation tools research chesi comparison report save cheyyi.")
            assert t1["research_workflow"]["status"] == "awaiting_approval"
            t2 = await session.handle_turn("avunu, ai-automation-tools lo report save cheyyi")
            assert t2["research_approval"]["approved"] is True
            assert t2["research_workflow"]["status"] == "succeeded"
            assert Path(t2["research_workflow"]["report_path"]).exists()
        finally:
            await session.close()
            store.close()

        # 2. Telugu script run -> decline ("వద్దు") -> zero files written
        sub2 = tmp_path / "case2"
        sub2.mkdir()
        session2, store2, approved2, *_ = _setup_session(sub2, folder_name="te-report", with_404=False)
        try:
            t1 = await session2.handle_turn("AI ఆటోమేషన్ టూల్స్ గురించి పరిశోధించి పోలికల నివేదికను సేవ్ చేయి.")
            assert t1["research_workflow"]["status"] == "awaiting_approval"
            t2 = await session2.handle_turn("వద్దు")
            assert t2["research_approval"]["approved"] is False
            assert list(approved2.iterdir()) == []
        finally:
            await session2.close()
            store2.close()

        # 3. Ambiguous topic clarification -> follow-up topic resumes into workflow
        sub3 = tmp_path / "case3"
        sub3.mkdir()
        session3, store3, approved3, *_ = _setup_session(sub3, folder_name="clarified-report", with_404=False)
        try:
            t1 = await session3.handle_turn("Multiple sources nunchi research chesi report create cheyyi.")
            assert t1.get("pending_clarification") is True
            assert list(approved3.iterdir()) == []
            t2 = await session3.handle_turn("AI agent safety")
            assert t2["research_workflow"]["status"] == "awaiting_approval"
            assert list(approved3.iterdir()) == []
        finally:
            await session3.close()
            store3.close()

    asyncio.run(run())


def test_all_document_formats_and_disabled_live_backends(tmp_path: Path) -> None:
    async def run():
        approved = tmp_path / "Documents"
        approved.mkdir()
        reg = ToolRegistry()
        register_sprint1_tools(reg, approved_roots=(approved,), pdf_extractor=MacOSPDFKitExtractor())
        auth = AuthorizationContext(mode="background", dry_run=False)

        samples = {
            "a.txt": "plain text sample",
            "b.md": "# Heading\nmarkdown sample",
            "c.csv": "name,score\nalpha,10\n",
            "d.json": '{"tool": "drop", "ok": true}',
            "e.yaml": "tool: drop\nmode: local\n",
        }
        for name, content in samples.items():
            p = approved / name
            p.write_text(content, encoding="utf-8")
            raw = p.read_bytes()
            res = await reg.dispatch(ActionRequest("doc.extract_text", {"path": str(p)}, auth=auth))
            assert res.ok, (name, res.error)
            assert res.output["original_preserved"] is True
            assert p.read_bytes() == raw

        docx = approved / "f.docx"
        with zipfile.ZipFile(docx, "w") as zf:
            zf.writestr(
                "word/document.xml",
                '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                "<w:body><w:p><w:r><w:t>DOCX content verified</w:t></w:r></w:p></w:body></w:document>",
            )
        docx_orig = docx.read_bytes()
        r_docx = await reg.dispatch(ActionRequest("doc.extract_text", {"path": str(docx)}, auth=auth))
        assert r_docx.ok and "DOCX content verified" in r_docx.output["text"]
        assert docx.read_bytes() == docx_orig

        pdf = approved / "g.pdf"
        pdf_orig = _make_minimal_pdf(pdf, "Sprint 1.1 PDFKit Check")
        if MacOSPDFKitExtractor().is_available():
            r_pdf = await reg.dispatch(ActionRequest("doc.extract_text", {"path": str(pdf)}, auth=auth))
            assert r_pdf.ok and "Sprint 1.1 PDFKit Check" in r_pdf.output["text"]
            assert pdf.read_bytes() == pdf_orig
        else:
            pytest.skip("PDFKit unavailable")

        # Disabled live web & email backends fail honestly (no fake results, no network/osascript)
        ddg = DuckDuckGoHtmlSearchBackend(enabled=False)
        dres = await ddg.search("ai agents", max_results=3, token=CancellationToken())
        assert not dres["ok"] and dres["error_code"] == "search_backend_unavailable" and dres["results"] == []

        httpx_b = HttpxWebFetchBackend(enabled=False)
        fres = await httpx_b.fetch("https://example.com/", max_bytes=4096, timeout_s=5.0, token=CancellationToken())
        assert not fres.ok and fres.error_code == "fetch_backend_unavailable"

        mail = MailAppDraftBackend(enabled=False)
        mres = await mail.create_draft(subject="S", body="B", to=[], cc=[], attachment_paths=[], token=CancellationToken())
        assert not mres["ok"] and mres["error_code"] == "mail_integration_not_enabled" and mres["sent"] is False

        diag = diagnose_email_integrations(env={})
        assert diag["draft_backend_ready"] is False and diag["gmail_oauth_configured"] is False

    asyncio.run(run())


def test_youtube_and_ordinary_questions_remain_untouched(tmp_path: Path) -> None:
    async def run():
        session, store, approved, search, fetch, planner_prov, conv_prov, *_ = _setup_session(
            tmp_path, conv_reply="AI automation uses software tools to perform tasks automatically."
        )
        try:
            q_turn = await session.handle_turn("What is AI automation?")
            assert q_turn["decision"]["category"] == "conversation"
            assert planner_prov.calls == 0 and search.calls == 0 and list(approved.iterdir()) == []

            yt_turn = await session.handle_turn("Search YouTube for AI automation tutorials.")
            assert yt_turn["decision"]["category"] != "conversation"
            assert planner_prov.calls == 0 and search.calls == 0 and list(approved.iterdir()) == []
        finally:
            await session.close()
            store.close()

    asyncio.run(run())
