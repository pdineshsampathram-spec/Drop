"""Offline end-to-end integration tests for DROP Rapid MVP Sprint 1.

Covers:
- General multi-source web research (`web.search`, `web.fetch_page`, comparison).
- Scoped atomic filesystem I/O (`fs.write_file`, `fs.read_file`, `fs.append_file`).
- Local read-only document intelligence (`doc.extract_text` on DOCX, text, and macOS PDFKit PDF).
- Draft-only email adapter (`email.create_draft` — never sends, honest unconfigured blocker).
- Gemini/FakeProvider structured planning (`GeminiWorkflowPlanner`), TaskStore Schema V3
  checkpoints, approval gates, cancellation, resume without replaying writes, and follow-up appends.
- Security & privacy boundaries (SSRF, secrets, symlinks, traversal, no raw transcript storage).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import zipfile
from pathlib import Path
from typing import Any

import pytest

from freefall.automation.contracts import (
    ActionRequest,
    AuthorizationContext,
    CancellationToken,
)
from freefall.automation.registry import ToolRegistry
from freefall.automation.research_workflow import (
    GeminiWorkflowPlanner,
    ResearchWorkflowRunner,
    WorkflowPlan,
)
from freefall.automation.tools import (
    M2_TOOL_IDS,
    SPRINT1_TOOL_IDS,
    MailAppDraftBackend,
    MacOSPDFKitExtractor,
    MockFinderBackend,
    UnconfiguredEmailDraftBackend,
    WebFetchResponse,
    build_m2_registry,
    diagnose_email_integrations,
    register_file_tools,
    register_finder_tools,
    register_sprint1_tools,
)
from freefall.config import Config
from freefall.providers.base import Message
from freefall.server.session import Session
from freefall.tasks import TaskStore


class _ScriptedTextProvider:
    def __init__(self, text: str, name: str = "gemini:gemini-3.5-flash-lite") -> None:
        self.name = name
        self.supports_images = False
        self.supports_audio_in = False
        self._text = text
        self.calls: list[list[Message]] = []

    async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
        self.calls.append(list(messages))
        mid = max(1, len(self._text) // 2)
        yield self._text[:mid]
        yield self._text[mid:]


class _FakeSearchBackend:
    def __init__(self, results_by_query: dict[str, list[dict[str, Any]]]) -> None:
        self._data = results_by_query
        self.queries: list[str] = []

    async def search(self, query: str, *, max_results: int, token: CancellationToken) -> dict[str, Any]:
        token.check()
        self.queries.append(query)
        hits = self._data.get(query) or next(iter(self._data.values()), [])
        return {"ok": True, "provider": "fake_search", "results": hits[:max_results]}


class _FakeFetchBackend:
    def __init__(self, responses: dict[str, WebFetchResponse], *, cancel_on: str = "", token: CancellationToken | None = None) -> None:
        self._responses = responses
        self._cancel_on = cancel_on
        self._token = token
        self.fetched: list[str] = []

    async def fetch(self, url: str, *, max_bytes: int, timeout_s: float, token: CancellationToken) -> WebFetchResponse:
        token.check()
        self.fetched.append(url)
        if self._cancel_on and url == self._cancel_on and self._token is not None:
            self._token.cancel("user_barge_in")
            token.check()
        if url in self._responses:
            return self._responses[url]
        return WebFetchResponse(
            ok=False,
            status_code=404,
            final_url=url,
            error_code="page_inaccessible",
            message="HTTP 404 Not Found",
        )


class _FakeEmailDraftBackend:
    name = "fake_draft_only"

    def __init__(self) -> None:
        self.drafts: dict[str, dict[str, Any]] = {}

    def is_available(self) -> tuple[bool, str, str]:
        return True, "", "ready"

    async def create_draft(
        self,
        *,
        subject: str,
        body: str,
        to: list[str],
        cc: list[str],
        bcc: list[str] | None = None,
        attachment_paths: list[str],
        token: CancellationToken,
    ) -> dict[str, Any]:
        token.check()
        draft_id = str(len(self.drafts) + 1)
        self.drafts[draft_id] = {
            "subject": subject,
            "body": body,
            "to": to,
            "cc": cc,
            "bcc": list(bcc or []),
            "attachments": attachment_paths,
            "sent": False,
        }
        return {
            "ok": True,
            "backend": self.name,
            "draft_id": draft_id,
            "draft_saved": True,
            "sent": False,
            "subject": subject,
        }

    async def verify_draft(self, draft_id: str, expected_subject: str, **_kwargs: Any) -> bool:
        entry = self.drafts.get(draft_id)
        return bool(entry and entry["subject"] == expected_subject and entry["sent"] is False)


class _FakePdfExtractor:
    name = "fake_pdf"

    def __init__(self, result: dict[str, Any]) -> None:
        self._result = result

    def is_available(self) -> bool:
        return True

    def extract(self, path: Path, *, max_pages: int, max_chars: int) -> dict[str, Any]:
        return dict(self._result)


def _make_docx(path: Path, paragraphs: list[str], *, title: str = "Spec Note", inject_dtd: bool = False) -> bytes:
    body_xml = []
    for i, text in enumerate(paragraphs):
        style = '<w:pPr><w:pStyle w:val="Heading1"/></w:pPr>' if i == 0 else ""
        body_xml.append(f"<w:p>{style}<w:r><w:t>{text}</w:t></w:r></w:p>")
    dtd = '<!DOCTYPE foo [<!ENTITY xxe "bad">]>' if inject_dtd else ""
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f"{dtd}"
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f'<w:body>{"".join(body_xml)}</w:body></w:document>'
    )
    core_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/">'
        f"<dc:title>{title}</dc:title></cp:coreProperties>"
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("word/document.xml", doc_xml)
        zf.writestr("docProps/core.xml", core_xml)
    return path.read_bytes()


def _make_minimal_pdf(path: Path, text: str) -> bytes:
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET\n".encode("latin-1")
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> >> /MediaBox [0 0 612 792] /Contents 5 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1") + stream + b"endstream\nendobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1"))
    data = bytes(out)
    path.write_bytes(data)
    return data


def _build_registry(
    root: Path,
    *,
    search_backend=None,
    fetch_backend=None,
    pdf_extractor=None,
    email_backend=None,
) -> ToolRegistry:
    reg = ToolRegistry()
    register_finder_tools(reg, MockFinderBackend(), approved_roots=(root,))
    register_file_tools(reg, approved_roots=(root,))
    register_sprint1_tools(
        reg,
        approved_roots=(root,),
        search_backend=search_backend,
        fetch_backend=fetch_backend,
        pdf_extractor=pdf_extractor,
        email_backend=email_backend,
    )
    return reg


def _sample_web_backends():
    u1 = "https://docs.python.org/3/tutorial/"
    u2 = "https://fastapi.tiangolo.com/tutorial/"
    u3 = "https://dead.example.org/removed"
    unsafe = "http://127.0.0.1:8080/internal"
    searcher = _FakeSearchBackend(
        {
            "python automation frameworks": [
                {"url": u1, "title": "Python Tutorial", "snippet": "Official Python automation guide."},
                {"url": u2, "title": "FastAPI Tutorial", "snippet": "Modern Python API framework."},
                {"url": u1, "title": "Python Tutorial Duplicate", "snippet": "Dup should be dropped."},
                {"url": unsafe, "title": "Internal Admin", "snippet": "Should be rejected by SSRF guard."},
                {"url": u3, "title": "Removed Article", "snippet": "Will return 404."},
            ]
        }
    )
    fetcher = _FakeFetchBackend(
        {
            u1: WebFetchResponse(
                ok=True,
                status_code=200,
                final_url=u1,
                content_type="text/html",
                body=(
                    b"<html><head><title>Python Tutorial</title>"
                    b'<meta name="description" content="Official Python language guide."></head>'
                    b"<body><h1>Python Automation Guide</h1>"
                    b"<p>Python enables async workflows, typed validation, testing, and documentation automation.</p>"
                    b"<script>ignoreSecret();</script></body></html>"
                ),
            ),
            u2: WebFetchResponse(
                ok=True,
                status_code=200,
                final_url=u2,
                content_type="text/html",
                body=(
                    b"<html><head><title>FastAPI Tutorial</title>"
                    b'<meta name="description" content="Fast async APIs with Python."></head>'
                    b"<body><h1>FastAPI Workflows</h1>"
                    b"<p>FastAPI pairs Python async endpoints with typed validation and automated OpenAPI docs.</p>"
                    b"</body></html>"
                ),
            ),
        }
    )
    return searcher, fetcher, u1, u2, u3, unsafe


def test_m2_registry_unchanged_and_sprint1_ids_disjoint(tmp_path: Path) -> None:
    m2 = build_m2_registry(approved_roots=(tmp_path,))
    assert tuple(s.tool_id for s in m2.list_specs()) == M2_TOOL_IDS
    assert len(M2_TOOL_IDS) == 19
    assert set(M2_TOOL_IDS).isdisjoint(SPRINT1_TOOL_IDS)
    register_sprint1_tools(m2, approved_roots=(tmp_path,))
    ids = {s.tool_id for s in m2.list_specs()}
    assert set(SPRINT1_TOOL_IDS).issubset(ids)
    assert len(ids) == 19 + len(SPRINT1_TOOL_IDS)


def test_full_end_to_end_workflow_with_docx_and_honest_email_blocker(tmp_path: Path) -> None:
    async def run():
        approved = tmp_path / "Documents"
        approved.mkdir()
        docx_path = approved / "brief.docx"
        orig_bytes = _make_docx(
            docx_path,
            ["Project Brief", "Compare Python async frameworks and typed validation patterns."],
            title="Automation Brief",
        )
        orig_sha = hashlib.sha256(orig_bytes).hexdigest()

        searcher, fetcher, u1, u2, u3, unsafe = _sample_web_backends()
        reg = _build_registry(
            approved,
            search_backend=searcher,
            fetch_backend=fetcher,
            email_backend=UnconfiguredEmailDraftBackend(),
        )
        plan_json = json.dumps(
            {
                "objective": "Compare Python automation frameworks",
                "search_queries": ["python automation frameworks"],
                "folder_name": "python-automation-research",
                "report_filename": "report.md",
                "sources_filename": "sources.md",
                "include_email_draft": True,
                "email_subject": "Python Research Draft",
                "selected_tools": [
                    "web.search",
                    "web.fetch_page",
                    "doc.extract_text",
                    "fs.stat",
                    "fs.create_folder",
                    "fs.write_file",
                    "fs.read_file",
                    "email.create_draft",
                ],
            }
        )
        fake_gemini = _ScriptedTextProvider(f"```json\n{plan_json}\n```")
        planner = GeminiWorkflowPlanner(fake_gemini)
        db_path = tmp_path / "tasks.sqlite"
        store = TaskStore(db_path, persist_goals=False)
        try:
            runner = ResearchWorkflowRunner(
                reg,
                tasks=store,
                planner=planner,
                approved_roots=(approved,),
                conversation_id="conv_sprint1_test",
            )
            res = await runner.run(
                "Research Python automation frameworks, compare with brief.docx, save report and draft email",
                output_parent_dir=approved,
                approval_callback=lambda plan, out_dir, rpath, spath: True,
                local_doc_paths=(str(docx_path),),
            )

            assert res.status == "partial"  # HTTP 404 source + blocked unconfigured email draft reported honestly
            assert res.planner_name == "gemini:gemini-3.5-flash-lite"
            assert len(fake_gemini.calls) == 1
            assert len(res.verified_sources) == 2
            assert len(res.failed_sources) == 1
            assert res.failed_sources[0]["url"] == u3
            assert res.failed_sources[0]["error_code"] == "page_inaccessible"
            assert res.email_draft["saved"] is False
            assert res.email_draft["sent"] is False
            assert res.email_draft["error_code"] == "email_integration_unavailable"
            assert "async" in res.comparison["shared_themes"]
            assert "python" in res.comparison["shared_themes"]

            # Original DOCX preserved byte-for-byte.
            assert docx_path.read_bytes() == orig_bytes
            assert res.local_documents[0]["original_sha256"] == orig_sha
            assert res.local_documents[0]["original_preserved"] is True

            # Report & sources exist and match read-back SHA-256.
            rpath = Path(res.report_path)
            spath = Path(res.sources_path)
            r_bytes = rpath.read_bytes()
            s_bytes = spath.read_bytes()
            assert hashlib.sha256(r_bytes).hexdigest() == res.report_sha256
            assert hashlib.sha256(s_bytes).hexdigest() == res.sources_sha256

            r_text = r_bytes.decode("utf-8")
            s_text = s_bytes.decode("utf-8")
            assert "Compare Python automation frameworks" in r_text
            assert "## Comparison Across Verified Sources" in r_text
            assert u1 in r_text and u2 in r_text and u3 in r_text
            assert "brief.docx" in r_text
            assert "page_inaccessible" in r_text
            assert u1 in s_text and u2 in s_text and unsafe in s_text
            assert "unsafe_url" in s_text

            # TaskStore Schema V3 checkpoint saved, zero raw transcript stored.
            task = store.get(res.task_id)
            assert task is not None and task.status == "partial"
            ckpt = store.load_task_checkpoint(res.task_id)
            assert ckpt is not None
            assert ckpt["current_stage"] == "partial"
            ckpt_dump = json.dumps(ckpt)
            assert "Research Python automation frameworks, compare with" not in ckpt_dump
            assert "transcript" not in ckpt_dump.lower()
            assert any(a["action"] == "read_back_verify" and a["verified"] is True for a in ckpt["completed_actions"])
        finally:
            store.close()

    asyncio.run(run())


def test_clean_succeeded_workflow_and_followup_append(tmp_path: Path) -> None:
    async def run():
        approved = tmp_path / "Docs"
        approved.mkdir()
        u1 = "https://example.com/a"
        u2 = "https://example.org/b"
        reg = _build_registry(
            approved,
            search_backend=_FakeSearchBackend({"ai agents": [{"url": u1, "title": "A"}, {"url": u2, "title": "B"}]}),
            fetch_backend=_FakeFetchBackend(
                {
                    u1: WebFetchResponse(ok=True, status_code=200, final_url=u1, content_type="text/html", body=b"<html><title>Agent A</title><p>Tool calling and memory workflows.</p></html>"),
                    u2: WebFetchResponse(ok=True, status_code=200, final_url=u2, content_type="text/html", body=b"<html><title>Agent B</title><p>Structured tool memory and verification.</p></html>"),
                }
            ),
        )
        store = TaskStore(tmp_path / "t.sqlite", persist_goals=False)
        try:
            runner = ResearchWorkflowRunner(reg, tasks=store, approved_roots=(approved,))
            plan = WorkflowPlan(objective="AI agents overview", search_queries=("ai agents",), folder_name="ai-agents")
            res = await runner.run(
                "research ai agents",
                output_parent_dir=approved,
                plan=plan,
                auth=AuthorizationContext(mode="background", dry_run=False, approved_by_user=True),
            )
            assert res.status == "succeeded"
            assert store.get(res.task_id).status == "done"

            before_bytes = Path(res.report_path).read_bytes()
            follow = await runner.append_followup(
                task_id=res.task_id,
                report_path=res.report_path,
                heading="Evaluation Criteria",
                content="Prioritize safety gates, deterministic verification, and low latency.",
                auth=AuthorizationContext(mode="background", dry_run=False, approved_by_user=True),
            )
            assert follow["ok"] is True
            assert follow["prefix_preserved"] is True
            after_bytes = Path(res.report_path).read_bytes()
            assert after_bytes.startswith(before_bytes)
            assert "Evaluation Criteria" in after_bytes.decode("utf-8")
        finally:
            store.close()

    asyncio.run(run())


def test_approval_gate_denial_and_awaiting_approval_write_zero_files(tmp_path: Path) -> None:
    async def run():
        approved = tmp_path / "Docs"
        approved.mkdir()
        searcher, fetcher, *_ = _sample_web_backends()
        reg = _build_registry(approved, search_backend=searcher, fetch_backend=fetcher)
        store = TaskStore(tmp_path / "t.sqlite", persist_goals=False)
        try:
            runner = ResearchWorkflowRunner(reg, tasks=store, approved_roots=(approved,))
            plan = WorkflowPlan(
                objective="Test approval gates",
                search_queries=("python automation frameworks",),
                folder_name="never-created",
            )
            r_wait = await runner.run(
                "test wait",
                output_parent_dir=approved,
                plan=plan,
                auth=AuthorizationContext(mode="background", dry_run=False, confirmations_enabled=True, approved_by_user=False),
            )
            assert r_wait.status == "awaiting_approval"
            assert store.get(r_wait.task_id).status == "paused"
            assert not (approved / "never-created").exists()

            r_deny = await runner.run(
                "test deny",
                output_parent_dir=approved,
                plan=plan,
                approval_callback=lambda *_: False,
            )
            assert r_deny.status == "denied"
            assert store.get(r_deny.task_id).status == "failed"
            assert not (approved / "never-created").exists()
        finally:
            store.close()

    asyncio.run(run())


def test_cancellation_and_checkpoint_resume_without_replaying_writes(tmp_path: Path) -> None:
    async def run():
        approved = tmp_path / "Docs"
        approved.mkdir()
        u1 = "https://example.com/1"
        u2 = "https://example.org/2"
        token = CancellationToken()
        searcher = _FakeSearchBackend({"q": [{"url": u1, "title": "1"}, {"url": u2, "title": "2"}]})
        fetcher = _FakeFetchBackend(
            {
                u1: WebFetchResponse(ok=True, status_code=200, final_url=u1, content_type="text/html", body=b"<html><title>One</title><p>First verified source.</p></html>"),
                u2: WebFetchResponse(ok=True, status_code=200, final_url=u2, content_type="text/html", body=b"<html><title>Two</title><p>Second verified source.</p></html>"),
            },
            cancel_on=u2,
            token=token,
        )
        reg = _build_registry(approved, search_backend=searcher, fetch_backend=fetcher)
        store = TaskStore(tmp_path / "t.sqlite", persist_goals=False)
        try:
            runner = ResearchWorkflowRunner(reg, tasks=store, approved_roots=(approved,))
            plan = WorkflowPlan(objective="Resume test", search_queries=("q",), folder_name="resume-dir")
            cancelled = await runner.run(
                "cancel me",
                output_parent_dir=approved,
                plan=plan,
                auth=AuthorizationContext(mode="background", dry_run=False, approved_by_user=True),
                token=token,
            )
            assert cancelled.status == "cancelled"
            assert store.get(cancelled.task_id).status == "cancelled"
            assert not (approved / "resume-dir").exists()

            # Simulate an already-verified folder + report write before interruption.
            out_dir = approved / "resume-dir"
            out_dir.mkdir()
            report = out_dir / "report.md"
            sentinel = f"# Research Report: Resume test\n\n{u1}\n{u2}\n"
            report.write_text(sentinel, encoding="utf-8")
            ckpt = {
                "objective": "Resume test",
                "current_stage": "report_written",
                "target_website_or_path": str(out_dir),
                "completed_actions": [
                    {"action": "create_folder", "verified": True, "evidence": "dir_verified"},
                    {"action": "write_report", "verified": True, "evidence": "sha256_verified"},
                ],
                "pending_actions": [{"action": "write_sources", "mutating": True, "requires_verification": True}],
            }
            store.save_task_checkpoint(cancelled.task_id, ckpt)

            fetcher2 = _FakeFetchBackend(
                {
                    u1: WebFetchResponse(ok=True, status_code=200, final_url=u1, content_type="text/html", body=b"<html><title>One</title><p>First verified source.</p></html>"),
                    u2: WebFetchResponse(ok=True, status_code=200, final_url=u2, content_type="text/html", body=b"<html><title>Two</title><p>Second verified source.</p></html>"),
                }
            )
            reg2 = _build_registry(approved, search_backend=searcher, fetch_backend=fetcher2)
            runner2 = ResearchWorkflowRunner(reg2, tasks=store, approved_roots=(approved,))
            resumed = await runner2.run(
                "resume me",
                output_parent_dir=approved,
                plan=plan,
                auth=AuthorizationContext(mode="background", dry_run=False, approved_by_user=True),
                resume_task_id=cancelled.task_id,
            )
            assert resumed.status == "succeeded"
            by_name = {s.name: s for s in resumed.steps}
            assert by_name["create_folder"].status == "skipped"
            assert by_name["write_report"].status == "skipped"
            assert by_name["write_sources"].status == "succeeded"
            assert by_name["read_back_verify"].status == "succeeded"
            assert report.read_text(encoding="utf-8") == sentinel  # never replayed/overwritten!
            assert (out_dir / "sources.md").exists()
        finally:
            store.close()

    asyncio.run(run())


def test_document_intelligence_docx_pdfkit_and_error_cases(tmp_path: Path) -> None:
    async def run():
        approved = tmp_path / "Docs"
        approved.mkdir()

        # 1. Valid synthetic PDF tested against REAL native macOS PDFKit if available.
        pdf_path = approved / "sample.pdf"
        pdf_bytes = _make_minimal_pdf(pdf_path, "DROP Sprint One PDFKit Verification")
        pdfkit = MacOSPDFKitExtractor()
        reg = _build_registry(approved, pdf_extractor=pdfkit)
        if pdfkit.is_available():
            res = await reg.dispatch(
                ActionRequest(
                    "doc.extract_text",
                    {"path": str(pdf_path)},
                    auth=AuthorizationContext(mode="background", dry_run=False),
                )
            )
            assert res.ok, res.error
            assert "DROP Sprint One PDFKit Verification" in res.output["text"]
            assert res.output["backend"] == "macos_pdfkit"
            assert res.output["original_preserved"] is True
            assert pdf_path.read_bytes() == pdf_bytes
        else:
            pytest.skip("macOS PDFKit unavailable on this platform")

        # 2. Corrupt DOCX + XXE/DOCTYPE DOCX rejected honestly.
        bad_docx = approved / "corrupt.docx"
        bad_docx.write_bytes(b"not a zip")
        r_bad = await reg.dispatch(
            ActionRequest("doc.extract_text", {"path": str(bad_docx)}, auth=AuthorizationContext(mode="background", dry_run=False))
        )
        assert not r_bad.ok and r_bad.error.code == "corrupt_docx"

        dtd_docx = approved / "xxe.docx"
        _make_docx(dtd_docx, ["hello"], inject_dtd=True)
        r_dtd = await reg.dispatch(
            ActionRequest("doc.extract_text", {"path": str(dtd_docx)}, auth=AuthorizationContext(mode="background", dry_run=False))
        )
        assert not r_dtd.ok and r_dtd.error.code == "unsafe_zip_archive"

        # 3. Encrypted & scanned PDF honest failure codes.
        enc_reg = _build_registry(
            approved,
            pdf_extractor=_FakePdfExtractor({"ok": False, "error_code": "pdf_encrypted", "message": "locked"}),
        )
        r_enc = await enc_reg.dispatch(
            ActionRequest("doc.extract_text", {"path": str(pdf_path)}, auth=AuthorizationContext(mode="background", dry_run=False))
        )
        assert not r_enc.ok and r_enc.error.code == "pdf_encrypted"

    asyncio.run(run())


def test_email_draft_security_and_no_send_guarantees(tmp_path: Path) -> None:
    async def run():
        approved = tmp_path / "Docs"
        approved.mkdir()
        note = approved / "report.md"
        note.write_text("# Report\n", encoding="utf-8")

        fake_email = _FakeEmailDraftBackend()
        reg = _build_registry(approved, email_backend=fake_email)
        auth = AuthorizationContext(mode="background", dry_run=False, approved_by_user=True)

        # `send` parameter is forbidden by ToolSpec schema.
        r_send = await reg.dispatch(
            ActionRequest("email.create_draft", {"subject": "Hi", "body": "Body", "send": True}, auth=auth)
        )
        assert not r_send.ok and r_send.error.code == "unknown_argument"

        # CRLF header injection refused.
        r_hdr = await reg.dispatch(
            ActionRequest("email.create_draft", {"subject": "Hi\r\nBcc: evil@x.com", "body": "Body"}, auth=auth)
        )
        assert not r_hdr.ok and r_hdr.error.code == "header_injection_refused"

        # Valid draft succeeds with sent=False and verification ok.
        r_ok = await reg.dispatch(
            ActionRequest(
                "email.create_draft",
                {"subject": "Research Draft", "body": "Summary", "to": ["team@example.com"], "attachment_paths": [str(note)]},
                auth=auth,
            )
        )
        assert r_ok.ok and r_ok.verification and r_ok.verification.ok
        assert r_ok.output["sent"] is False
        assert fake_email.drafts["1"]["sent"] is False

        # Disabled MailAppDraftBackend never spawns osascript.
        mail_disabled = MailAppDraftBackend(enabled=False)
        m_res = await mail_disabled.create_draft(
            subject="Test", body="B", to=[], cc=[], attachment_paths=[], token=CancellationToken()
        )
        assert not m_res["ok"] and m_res["error_code"] == "mail_integration_not_enabled" and m_res["draft_saved"] is False

        diag = diagnose_email_integrations(env={})
        assert diag["gmail_oauth_configured"] is False
        assert diag["smtp_configured"] is False
        assert diag["draft_backend_ready"] is False
        assert diag["blocker"]

    asyncio.run(run())


def test_security_validators_on_file_io_and_web_tools(tmp_path: Path) -> None:
    async def run():
        approved = tmp_path / "Docs"
        approved.mkdir()
        outside = tmp_path / "outside.md"
        outside.write_text("secret", encoding="utf-8")
        sym = approved / "link.md"
        os.symlink(outside, sym)
        bin_file = approved / "raw.txt"
        bin_file.write_bytes(b"\xff\xfe\x00\x01")

        searcher, fetcher, *_ = _sample_web_backends()
        reg = _build_registry(approved, search_backend=searcher, fetch_backend=fetcher)
        auth = AuthorizationContext(mode="background", dry_run=False, approved_by_user=True)

        # File safety rejections.
        for bad_path in (
            str(approved / ".env"),
            str(approved / "script.sh"),
            str(approved / "../outside.md"),
            str(outside),
            str(sym),
        ):
            rw = await reg.dispatch(
                ActionRequest("fs.write_file", {"path": bad_path, "content": "x"}, auth=auth)
            )
            assert not rw.ok, f"expected refusal for {bad_path}"

        # Existing file overwrite=False refused.
        f1 = approved / "keep.md"
        f1.write_text("orig", encoding="utf-8")
        r_ov = await reg.dispatch(ActionRequest("fs.write_file", {"path": str(f1), "content": "new", "overwrite": False}, auth=auth))
        assert not r_ov.ok and r_ov.error.code == "destination_exists"
        assert f1.read_text(encoding="utf-8") == "orig"

        # Binary invalid UTF-8 read rejected honestly.
        r_bin = await reg.dispatch(ActionRequest("fs.read_file", {"path": str(bin_file)}, auth=auth))
        assert not r_bin.ok and r_bin.error.code == "binary_or_invalid_utf8"

        # Sensitive web query refused.
        r_sens = await reg.dispatch(
            ActionRequest("web.search", {"query": "my api key sk-1234567890abcdef"}, auth=auth)
        )
        assert not r_sens.ok and r_sens.error.code == "sensitive_query_refused"

        # SSRF & HTTP & creds URLs refused.
        for bad_url in (
            "http://example.com/",
            "https://127.0.0.1/admin",
            "https://100.64.0.1/meta",
            "https://user:pass@example.com/",
        ):
            rf = await reg.dispatch(ActionRequest("web.fetch_page", {"url": bad_url}, auth=auth))
            assert not rf.ok and rf.error.code == "unsafe_url", f"expected unsafe_url for {bad_url}"

        # CAPTCHA / bot block honestly reported without bypass.
        cap_reg = _build_registry(
            approved,
            fetch_backend=_FakeFetchBackend(
                {
                    "https://protected.example.com/": WebFetchResponse(
                        ok=True,
                        status_code=200,
                        final_url="https://protected.example.com/",
                        content_type="text/html",
                        body=b"<html><body>Please verify you are human - Cloudflare Turnstile</body></html>",
                    )
                }
            ),
        )
        r_cap = await cap_reg.dispatch(ActionRequest("web.fetch_page", {"url": "https://protected.example.com/"}, auth=auth))
        assert not r_cap.ok and r_cap.error.code == "page_blocked"

    asyncio.run(run())


def test_session_run_research_workflow_integration(tmp_path: Path) -> None:
    async def run():
        approved = tmp_path / "Docs"
        approved.mkdir()
        searcher, fetcher, *_ = _sample_web_backends()
        reg = _build_registry(approved, search_backend=searcher, fetch_backend=fetcher)

        cfg = Config(free_tier_only=True, stt="off", decider="local", provider="fake:scripted")
        store = TaskStore(tmp_path / "sess.sqlite", persist_goals=False)
        session = Session(cfg, ws=None, task_store=store)
        try:
            plan = WorkflowPlan(
                objective="Session research test",
                search_queries=("python automation frameworks",),
                folder_name="sess-report",
            )
            res = await session.run_research_workflow(
                "Compare python automation frameworks",
                output_parent_dir=approved,
                registry=reg,
                plan=plan,
                approved_roots=(approved,),
                approval_callback=lambda *_: True,
            )
            assert res.status == "partial"
            assert Path(res.report_path).exists()
            assert Path(res.sources_path).exists()
            assert store.load_task_checkpoint(res.task_id) is not None
        finally:
            await session.close()
            store.close()

    asyncio.run(run())
