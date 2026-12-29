"""Offline tests for DROP Rapid MVP Sprint 1.3: Approval Reliability + Document Intelligence.

Zero live Desktop mutations, zero network calls, zero `.env` reads, zero restarts.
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

from freefall.automation.contracts import CancellationToken
from freefall.automation.document_workflow import DocumentWorkflowRunner
from freefall.automation.registry import ToolRegistry
from freefall.automation.research_workflow import GeminiWorkflowPlanner
from freefall.automation.tools import (
    MacOSPDFKitExtractor,
    MockFinderBackend,
    WebFetchResponse,
    register_file_tools,
    register_finder_tools,
    register_sprint1_tools,
)
from freefall.automation.voice_map import parse_document_workflow_request
from freefall.config import Config
from freefall.conversation import ConversationResponder
from freefall.intent_router import IntentDecision, IntentRouter
from freefall.server.session import Session
from freefall.tasks import TaskStore


class _FakeProvider:
    def __init__(self, reply: str, name: str = "gemini:gemini-3.5-flash-lite") -> None:
        self.name = name
        self.supports_images = False
        self.supports_audio_in = False
        self.reply = reply
        self.prompts: list[str] = []

    async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
        self.prompts.append("\n".join(m.content for m in messages))
        yield self.reply


class _TaskControlResumeRouter(IntentRouter):
    """Simulates Gemini classifying an approval utterance as `task_control` (`resume`)."""

    async def route(self, text: str, **kwargs):
        if "resume" in text.lower():
            return IntentDecision(
                category="task_control",
                original_text=text,
                language="en",
                task_control="resume",
                task_ref="active",
                routing_reason="The user is confirming to resume and save the report for the paused research task.",
                source="classifier",
            )
        return await super().route(text, **kwargs)


class _SimpleSearch:
    def __init__(self, urls: list[str]) -> None:
        self.urls = urls

    async def search(self, query: str, *, max_results: int, token: CancellationToken) -> dict[str, Any]:
        return {"ok": True, "provider": "fake", "results": [{"url": u, "title": f"Src {i}"} for i, u in enumerate(self.urls)]}


class _SimpleFetch:
    async def fetch(self, url: str, *, max_bytes: int, timeout_s: float, token: CancellationToken) -> WebFetchResponse:
        return WebFetchResponse(
            ok=True,
            status_code=200,
            final_url=url,
            content_type="text/html",
            body=b"<html><title>Automation Platform</title><body><p>Workflow automation pricing and features.</p></body></html>",
        )


class _FakePdfExtractor:
    name = "fake_pdf"

    def __init__(self, result: dict[str, Any]) -> None:
        self._result = result

    def is_available(self) -> bool:
        return True

    def extract(self, path: Path, *, max_pages: int, max_chars: int) -> dict[str, Any]:
        return dict(self._result)


def _make_docx(path: Path, paragraphs: list[str]) -> bytes:
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}</w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("word/document.xml", xml)
    return path.read_bytes()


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


def _make_session(tmp_path: Path, *, router=None, doc_reply: str = "Concise verified summary.", pdf_extractor=None):
    docs = tmp_path / "Documents"
    docs.mkdir(exist_ok=True)
    reg = ToolRegistry()
    register_finder_tools(reg, MockFinderBackend(), approved_roots=(docs,))
    register_file_tools(reg, approved_roots=(docs,))
    register_sprint1_tools(
        reg,
        approved_roots=(docs,),
        search_backend=_SimpleSearch(["https://example.com/p1", "https://example.org/p2"]),
        fetch_backend=_SimpleFetch(),
        pdf_extractor=pdf_extractor or MacOSPDFKitExtractor(),
    )
    plan_json = json.dumps(
        {
            "objective": "Compare AI tools",
            "search_queries": ["AI automation tools"],
            "folder_name": "ai-tools",
            "report_filename": "report.md",
            "sources_filename": "sources.md",
            "include_email_draft": False,
        }
    )
    planner_prov = _FakeProvider(plan_json)
    doc_prov = _FakeProvider(doc_reply)
    cfg = Config(free_tier_only=True, stt="off", decider="local", provider="fake:scripted")
    store = TaskStore(tmp_path / "tasks.sqlite", persist_goals=False)
    session = Session(cfg, ws=None, task_store=store)
    session.intent_router = router or IntentRouter(allow_classifier=False)
    session.responder = ConversationResponder(doc_prov)
    session.configure_research_workflow(
        registry=reg,
        planner=GeminiWorkflowPlanner(planner_prov),
        approved_roots=(docs,),
        output_parent_dir=docs,
    )
    session.configure_document_workflow(
        registry=reg,
        provider=doc_prov,
        approved_roots=(docs,),
    )
    return session, store, docs, reg, doc_prov


def test_part_a_task_control_resume_routes_through_approval_session_id_and_persisted_hashes(tmp_path: Path) -> None:
    async def run():
        session, store, docs, *_ = _make_session(tmp_path, router=_TaskControlResumeRouter(allow_classifier=False))
        try:
            t1 = await session.handle_turn("Research AI automation tools and save a comparison report.")
            assert t1["research_workflow"]["status"] == "awaiting_approval"
            tid = t1["pending_research_approval"]["task_id"]
            aid = t1["pending_research_approval"]["approval_id"]

            # Bug #2 fix: task is bound to active session.id (NOT "") and lookup finds it!
            task = store.get(tid)
            assert task is not None
            assert task.session_id == session.id
            assert task.conversation_id == session.conversation_id
            found, _ = store.resolve_reference("active", session_id=session.id, prefer_statuses=frozenset({"paused"}))
            assert found is not None and found.id == tid

            # Bare "resume" (classified as task_control resume!) MUST hit scoped approval and FAIL CLOSED
            t_bare = await session.handle_turn("resume")
            assert t_bare["research_approval"]["approved"] is False
            assert list(docs.iterdir()) == []

            # Bug #1 fix: "Yes, resume and save report to ai-tools" (classified as task_control resume!)
            # reaches `_handle_pending_research_approval()` instead of returning "no matching task"!
            t_ok = await session.handle_turn("Yes, resume and save report to ai-tools")
            assert t_ok["research_approval"]["approved"] is True
            assert t_ok["research_approval"]["approval_id"] == aid
            assert t_ok["research_approval"]["task_id"] == tid

            rw = t_ok["research_workflow"]
            assert rw["status"] == "succeeded"
            r_sha = hashlib.sha256(Path(rw["report_path"]).read_bytes()).hexdigest()
            s_sha = hashlib.sha256(Path(rw["sources_path"]).read_bytes()).hexdigest()
            assert r_sha == rw["report_sha256"] and s_sha == rw["sources_sha256"]

            # Persisted SHA-256 digests in Schema V3 checkpoint (no migration!).
            ckpt = store.load_task_checkpoint(tid)
            assert ckpt is not None
            ckpt_dump = json.dumps(ckpt)
            assert r_sha in ckpt_dump
            assert s_sha in ckpt_dump
            # Zero raw voice transcript persisted in checkpoint.
            assert "Yes, resume and save report" not in ckpt_dump

            # Privacy-safe task events record rejection, approval outcome + scope, and read-back hashes.
            events = store.task_events(tid, limit=50)
            kinds_statuses = [(e.kind, e.status, e.detail) for e in events]
            assert any(k == "research_approval" and st == "rejected" and aid in d for k, st, d in kinds_statuses)
            assert any(
                k == "research_approval" and st == "approved" and aid in d and "fs.create_folder,fs.write_file" in d
                for k, st, d in kinds_statuses
            )
            assert any(
                k == "research_readback_verified" and st == "verified" and r_sha in d and s_sha in d
                for k, st, d in kinds_statuses
            )
            assert all(e.session_id == session.id for e in events if e.kind in ("research_approval", "research_readback_verified"))
            assert all("Yes, resume and save report" not in e.detail for e in events)
        finally:
            await session.close()
            store.close()

    asyncio.run(run())


def test_part_a_expiry_digest_mismatch_and_cancel_preserve_zero_writes(tmp_path: Path) -> None:
    async def run():
        session, store, docs, *_ = _make_session(tmp_path)
        try:
            t1 = await session.handle_turn("Research AI automation tools and save a comparison report.")
            tid = t1["pending_research_approval"]["task_id"]
            # Tamper plan digest -> fail closed and log rejected event.
            session._pending_research_approval["plan_digest"] = "0" * 64
            t_bad = await session.handle_turn("yes, save report to ai-tools")
            assert t_bad["research_approval"]["approved"] is False
            assert t_bad["research_approval"]["reason"] == "plan_digest_mismatch"
            assert list(docs.iterdir()) == []
            assert any(e.kind == "research_approval" and "plan_digest_mismatch" in e.detail for e in store.task_events(tid))

            # New run -> cancel -> zero writes + denied event.
            t2 = await session.handle_turn("Research AI automation tools and save a comparison report.")
            tid2 = t2["pending_research_approval"]["task_id"]
            t_cancel = await session.handle_turn("cancel task")
            assert t_cancel["research_approval"]["approved"] is False
            assert list(docs.iterdir()) == []
            assert any(e.kind == "research_approval" and e.status == "denied" for e in store.task_events(tid2))
        finally:
            await session.close()
            store.close()

    asyncio.run(run())


def test_part_b_parser_en_te_tenglish_and_isolation() -> None:
    assert parse_document_workflow_request("Read this PDF and summarize it.").op == "summarize"
    assert parse_document_workflow_request("Analyze the DOCX in my Research folder.").folder_hint == "Research"
    assert parse_document_workflow_request("Compare these two documents.").op == "compare"
    p_te = parse_document_workflow_request("Explain the important findings in Telugu.")
    assert p_te is not None and p_te.op == "explain" and p_te.target_language == "te"
    p_add = parse_document_workflow_request("Add the document analysis to my research report.")
    assert p_add is not None and p_add.op == "append_to_report"
    # Must NOT steal plan-only or YouTube or web research commands.
    assert parse_document_workflow_request("Make a plan to analyze this PDF.") is None
    assert parse_document_workflow_request("Search YouTube for PDF tutorials.") is None
    assert parse_document_workflow_request("Research AI automation tools and save a comparison report.") is None


def test_part_c_document_discovery_pdf_docx_summarize_telugu_compare_and_append(tmp_path: Path) -> None:
    async def run():
        session, store, docs, reg, doc_prov = _make_session(
            tmp_path,
            doc_reply="Key findings: workflow automation reduces manual effort and requires safety verification.",
        )
        try:
            research_dir = docs / "Research"
            research_dir.mkdir()
            docx_path = research_dir / "architecture.docx"
            docx_orig = _make_docx(
                docx_path,
                ["Architecture Review", "Automation pipelines need safety checks, checkpoints, and typed validation."],
            )
            pdf_path = research_dir / "summary.pdf"
            pdf_orig = _make_minimal_pdf(pdf_path, "Automation benchmarks show faster latency with safety gates.")

            # Security: symlink and out-of-root path refused.
            outside = tmp_path / "outside.pdf"
            outside.write_bytes(pdf_orig)
            sym = research_dir / "bad_link.pdf"
            os.symlink(outside, sym)
            bad_res = await session.run_document_workflow(op="summarize", file_hints=(str(outside),))
            assert bad_res.status == "denied" and bad_res.error_code == "unsafe_path"
            sym_res = await session.run_document_workflow(op="summarize", file_hints=(str(sym),))
            assert sym_res.status == "denied" and sym_res.error_code in ("unsafe_path", "symlink_rejected")

            # 1. Analyze DOCX in Research folder via Session.handle_turn()
            t_docx = await session.handle_turn("Analyze the DOCX in my Research folder.")
            dw1 = t_docx["document_workflow"]
            assert dw1["status"] == "succeeded"
            assert dw1["documents"][0]["name"] == "architecture.docx"
            assert docx_path.read_bytes() == docx_orig
            assert store.get(dw1["task_id"]).session_id == session.id
            # Raw document content never stored in checkpoint.
            ckpt_dump = json.dumps(store.load_task_checkpoint(dw1["task_id"]))
            assert "Architecture Review" not in ckpt_dump
            assert dw1["documents"][0]["original_sha256"] in ckpt_dump

            # 2. Follow-up Telugu explanation on verified active document (re-verifies SHA-256!)
            t_te = await session.handle_turn("Explain the important findings in Telugu.")
            assert t_te["document_workflow"]["status"] == "succeeded"
            assert t_te["document_workflow"]["language"] == "te"
            assert any("natural Telugu script" in p for p in doc_prov.prompts)

            # 3. Summarize real PDF via native macOS PDFKit
            if MacOSPDFKitExtractor().is_available():
                t_pdf = await session.handle_turn("Read summary.pdf and summarize it.")
                assert t_pdf["document_workflow"]["status"] == "succeeded"
                assert t_pdf["document_workflow"]["documents"][0]["backend"] == "macos_pdfkit"
                assert pdf_path.read_bytes() == pdf_orig
            else:
                pytest.skip("PDFKit unavailable")

            # 4. Two-document comparison
            t_cmp = await session.handle_turn("Compare architecture.docx and summary.pdf.")
            dw_cmp = t_cmp["document_workflow"]
            assert dw_cmp["status"] == "succeeded"
            assert dw_cmp["comparison"]["term_overlap_count"] >= 1
            assert "automation" in dw_cmp["comparison"]["shared_terms"]
            assert docx_path.read_bytes() == docx_orig
            assert pdf_path.read_bytes() == pdf_orig

            # 5. Create research report, then append document analysis with scoped approval!
            r_turn = await session.handle_turn("Research AI automation tools and save a comparison report.")
            assert r_turn["research_workflow"]["status"] == "awaiting_approval"
            r_ok = await session.handle_turn("yes, save report to ai-tools")
            report_path = Path(r_ok["research_workflow"]["report_path"])
            report_before = report_path.read_bytes()

            t_app_wait = await session.handle_turn("Add the document analysis to my research report.")
            assert t_app_wait["document_workflow"]["status"] == "awaiting_approval"
            assert report_path.read_bytes() == report_before  # untouched before approval!

            # Bare yes refused!
            t_app_bare = await session.handle_turn("yes")
            assert t_app_bare["research_approval"]["approved"] is False
            assert report_path.read_bytes() == report_before

            # Scoped approval appends safely preserving prior bytes!
            t_app_ok = await session.handle_turn("yes, save report to ai-tools")
            assert t_app_ok["research_approval"]["approved"] is True
            dw_app = t_app_ok["document_workflow"]
            assert dw_app["status"] == "succeeded"
            assert dw_app["prefix_preserved"] is True
            report_after = report_path.read_bytes()
            assert report_after.startswith(report_before)
            assert "Document Analysis Supplement" in report_after.decode("utf-8")
            assert hashlib.sha256(report_after).hexdigest() == dw_app["report_sha256"]

            # 6. Stale identity mismatch refusal when document changes after verification.
            docx_path.write_bytes(_make_docx(docx_path, ["Modified content"]))
            t_stale = await session.run_document_workflow(
                op="explain",
                recent_paths=(str(docx_path),),
                expected_sha256={str(docx_path): hashlib.sha256(docx_orig).hexdigest()},
            )
            assert t_stale.status == "failed" and t_stale.error_code == "document_identity_mismatch"
        finally:
            await session.close()
            store.close()

    asyncio.run(run())


def test_part_c_encrypted_scanned_cancellation_and_resume(tmp_path: Path) -> None:
    async def run():
        docs = tmp_path / "Documents"
        docs.mkdir()
        pdf_path = docs / "scan.pdf"
        _make_minimal_pdf(pdf_path, "dummy")
        store = TaskStore(tmp_path / "t.sqlite", persist_goals=False)
        try:
            for code in ("pdf_encrypted", "pdf_no_extractable_text"):
                reg = ToolRegistry()
                register_finder_tools(reg, MockFinderBackend(), approved_roots=(docs,))
                register_sprint1_tools(reg, approved_roots=(docs,), pdf_extractor=_FakePdfExtractor({"ok": False, "error_code": code, "message": code}))
                runner = DocumentWorkflowRunner(reg, tasks=store, provider=_FakeProvider("x"), approved_roots=(docs,), session_id="s_doc1")
                res = await runner.run(op="summarize", file_hints=("scan.pdf",))
                assert res.status == "failed" and res.error_code == code
                assert store.get(res.task_id).session_id == "s_doc1"

            # Cancellation + safe task resumption.
            tok = CancellationToken()
            tok.cancel("user_barge_in")
            reg_ok = ToolRegistry()
            register_finder_tools(reg_ok, MockFinderBackend(), approved_roots=(docs,))
            register_sprint1_tools(reg_ok, approved_roots=(docs,), pdf_extractor=_FakePdfExtractor({"ok": True, "backend": "fake", "text": "Hello verified document text."}))
            runner_ok = DocumentWorkflowRunner(reg_ok, tasks=store, provider=_FakeProvider("Summary done."), approved_roots=(docs,), session_id="s_doc2")
            res_cancel = await runner_ok.run(op="summarize", file_hints=("scan.pdf",), token=tok)
            assert res_cancel.status == "cancelled"
            assert store.get(res_cancel.task_id).status == "cancelled"

            # Resume into a fresh runnable task from checkpointed state.
            res_resume = await runner_ok.run(op="summarize", file_hints=("scan.pdf",), resume_task_id=res_cancel.task_id)
            assert res_resume.status == "succeeded"
            assert res_resume.task_id == res_cancel.task_id
            assert store.get(res_resume.task_id).status == "done"
        finally:
            store.close()

    asyncio.run(run())
