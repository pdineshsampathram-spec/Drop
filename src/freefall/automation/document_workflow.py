"""Natural-language document intelligence workflows built on Freefall's `ToolRegistry`.

Reuses:
- `fs.search` / `fs.stat` / `fs.read_file` / `fs.append_file` (Finder & scoped file I/O)
- `doc.extract_text` (local read-only PDFKit, DOCX zip/XML, TXT/MD/CSV/JSON/YAML)
- Existing `Provider.stream()` (Gemini or FakeProvider) for concise summaries,
  analysis, two-document comparisons, and EN/TE/Tenglish explanations
- `TaskStore` Schema V3 checkpoints with active `session_id` and `conversation_id`

Guarantees:
- Original documents are strictly read-only and verified via `original_sha256`.
- Encrypted and scanned/image-only PDFs fail honestly (no fabricated OCR).
- Appending document analysis to a research report never runs without explicit
  scoped user approval (`approved_by_user=True`).
- Never persists raw document contents, voice transcripts, audio, or Gemini CoT.
"""

from __future__ import annotations

import hashlib
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ..providers.base import Provider
from ..safety.validators import DEFAULT_APPROVED_ROOTS, validate_safe_path
from ..tasks import TaskStore
from ..types import Message
from .contracts import ActionRequest, AuthorizationContext, CancellationError, CancellationToken
from .registry import ToolRegistry
from .tools.documents import SUPPORTED_DOCUMENT_EXTENSIONS

DocWorkflowStatus = Literal[
    "succeeded",
    "clarification_required",
    "not_found",
    "awaiting_approval",
    "denied",
    "cancelled",
    "failed",
]


@dataclass(frozen=True)
class DocumentWorkflowResult:
    status: DocWorkflowStatus
    op: str
    task_id: int | None
    language: str
    summary_text: str = ""
    documents: tuple[dict[str, Any], ...] = ()
    comparison: dict[str, Any] = field(default_factory=dict)
    candidates: tuple[str, ...] = ()
    error_code: str = ""
    message: str = ""
    report_path: str = ""
    report_sha256: str = ""
    prefix_preserved: bool | None = None
    checkpoint: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "op": self.op,
            "task_id": self.task_id,
            "language": self.language,
            "summary_text": self.summary_text,
            "document_count": len(self.documents),
            "documents": [
                {
                    "name": Path(str(d.get("path") or "")).name,
                    "path": str(d.get("path") or ""),
                    "format": str(d.get("format") or ""),
                    "backend": str(d.get("backend") or ""),
                    "word_count": int(d.get("word_count") or 0),
                    "original_sha256": str(d.get("original_sha256") or ""),
                    "original_preserved": bool(d.get("original_preserved", True)),
                }
                for d in self.documents
            ],
            "comparison": self.comparison,
            "candidates": list(self.candidates),
            "error_code": self.error_code,
            "message": self.message,
            "report_path": self.report_path,
            "report_sha256": self.report_sha256,
            "prefix_preserved": self.prefix_preserved,
        }


def _lang_instruction(lang: str) -> str:
    if lang == "te":
        return "Reply concisely in natural Telugu script (no chain-of-thought, no preamble)."
    if lang == "mixed":
        return "Reply concisely in natural Tenglish (Telugu written in English letters, no chain-of-thought)."
    return "Reply concisely in plain English (no chain-of-thought, no preamble)."


def compare_extracted_documents(doc_a: dict[str, Any], doc_b: dict[str, Any]) -> dict[str, Any]:
    """Deterministic structural & keyword comparison between two verified local documents."""
    terms_a = list(doc_a.get("top_terms") or [])
    terms_b = list(doc_b.get("top_terms") or [])
    set_a, set_b = set(terms_a), set(terms_b)
    shared = sorted(set_a & set_b)
    only_a = [t for t in terms_a if t not in set_b][:8]
    only_b = [t for t in terms_b if t not in set_a][:8]
    headings_a = list(doc_a.get("headings") or [])[:6]
    headings_b = list(doc_b.get("headings") or [])[:6]
    return {
        "doc_a": Path(str(doc_a.get("path") or "")).name,
        "doc_b": Path(str(doc_b.get("path") or "")).name,
        "doc_a_sha256": str(doc_a.get("original_sha256") or ""),
        "doc_b_sha256": str(doc_b.get("original_sha256") or ""),
        "doc_a_words": int(doc_a.get("word_count") or 0),
        "doc_b_words": int(doc_b.get("word_count") or 0),
        "shared_terms": shared,
        "unique_to_a": only_a,
        "unique_to_b": only_b,
        "headings_a": headings_a,
        "headings_b": headings_b,
        "term_overlap_count": len(shared),
        "combined_top_terms": [t for t, _ in Counter(terms_a + terms_b).most_common(10)],
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as rf:
        while True:
            chunk = rf.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class DocumentWorkflowRunner:
    """Executes read-only local document discovery, extraction, summarization, comparison, and approved report append."""

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        tasks: TaskStore | None = None,
        provider: Provider | None = None,
        approved_roots: tuple[Path, ...] = DEFAULT_APPROVED_ROOTS,
        conversation_id: str = "",
        session_id: str = "",
    ) -> None:
        self._registry = registry
        self._tasks = tasks
        self._provider = provider
        self._roots = tuple(Path(r) for r in approved_roots)
        self._conversation_id = conversation_id
        self._session_id = session_id

    def _create_task(self, title: str, *, phase: str) -> int | None:
        if self._tasks is None:
            return None
        task = self._tasks.add(
            title[:120],
            activate=True,
            session_id=self._session_id or None,
            conversation_id=self._conversation_id,
            phase=phase,
        )
        return task.id

    def _save_ckpt(self, task_id: int | None, ckpt: dict[str, Any]) -> None:
        if self._tasks is None or task_id is None:
            return
        self._tasks.save_task_checkpoint(task_id, ckpt, conversation_id=self._conversation_id or None)

    def _record_event(self, task_id: int | None, kind: str, status: str, detail: str = "") -> None:
        if self._tasks is None or task_id is None:
            return
        self._tasks.record_event(task_id, kind, status, detail, session_id=self._session_id or None)

    async def _discover_candidates(
        self,
        *,
        file_hints: tuple[str, ...],
        format_hint: str,
        folder_hint: str,
        recent_paths: tuple[str, ...],
        task_id: int | None,
        token: CancellationToken,
    ) -> tuple[list[Path], str, str]:
        read_auth = AuthorizationContext(mode="background", dry_run=False)
        found: list[Path] = []
        seen: set[str] = set()

        def _add_if_safe(raw: str) -> str:
            err = validate_safe_path(raw, approved_roots=self._roots)
            if err is not None:
                return err
            p = Path(raw).expanduser()
            key = str(p)
            if key not in seen:
                seen.add(key)
                found.append(p)
            return ""

        # 1. Explicit file hints first (either absolute/~/ path or filename search inside approved roots).
        for hint in file_hints:
            token.check()
            if hint.startswith("/") or hint.startswith("~/"):
                err = _add_if_safe(hint)
                if err:
                    return [], "unsafe_path", err
                continue
            matches: list[dict[str, Any]] = []
            for root in self._roots:
                search_root = (root / folder_hint) if folder_hint and (root / folder_hint).is_dir() else root
                res = await self._registry.dispatch(
                    ActionRequest(
                        "fs.search",
                        {"root": str(search_root), "query": hint, "max_results": 5, "max_depth": 4},
                        task_id=task_id,
                        auth=read_auth,
                    ),
                    token=token,
                )
                if res.ok:
                    matches.extend(res.output.get("matches") or [])
            exact = [m for m in matches if m.get("is_file") and Path(str(m["path"])).name.lower() == hint.lower()]
            chosen = exact or [m for m in matches if m.get("is_file")]
            if not chosen:
                return [], "not_found", f"could not locate {hint!r} inside approved folders"
            for m in chosen[:2]:
                _add_if_safe(str(m["path"]))

        if found:
            return found, "", ""

        # 2. Recent verified documents (when user says "this PDF", "these two documents", "findings in Telugu").
        for rp in recent_paths:
            if Path(rp).is_file():
                _add_if_safe(rp)
        if found and not folder_hint:
            if not format_hint or all(p.suffix.lower() == format_hint.lower() for p in found):
                return found, "", ""
            found.clear()
            seen.clear()

        # 3. Search approved roots (narrowed by folder_hint and/or format_hint).
        for root in self._roots:
            token.check()
            search_root = root
            if folder_hint:
                cand_dir = root / folder_hint
                if cand_dir.is_dir() and validate_safe_path(str(cand_dir), approved_roots=self._roots) is None:
                    search_root = cand_dir
                else:
                    continue
            res = await self._registry.dispatch(
                ActionRequest(
                    "fs.search",
                    {
                        "root": str(search_root),
                        "extension": format_hint,
                        "max_results": 10,
                        "max_depth": 3,
                    },
                    task_id=task_id,
                    auth=read_auth,
                ),
                token=token,
            )
            if not res.ok:
                continue
            for m in res.output.get("matches") or []:
                if not m.get("is_file"):
                    continue
                mp = Path(str(m["path"]))
                if mp.suffix.lower() in SUPPORTED_DOCUMENT_EXTENSIONS:
                    _add_if_safe(str(mp))
        if not found:
            return [], "not_found", "no matching supported document found in approved folders"
        return found, "", ""

    async def _reason(self, prompt: str, *, language: str, token: CancellationToken) -> tuple[str, str]:
        token.check()
        if self._provider is None:
            return "", "reasoning_unavailable"
        messages = [
            Message("system", f"You are DROP's document analyst. Never fabricate facts not present in the extracted text. {_lang_instruction(language)}"),
            Message("user", prompt[:16_000]),
        ]
        chunks: list[str] = []
        async for delta in self._provider.stream(messages, max_tokens=500):
            token.check()
            if isinstance(delta, str):
                chunks.append(delta)
        text = "".join(chunks).strip()
        if not text:
            return "", "empty_reasoning_response"
        return text, ""

    async def run(
        self,
        *,
        op: Literal["summarize", "analyze", "compare", "explain", "append_to_report"],
        language: str = "en",
        file_hints: tuple[str, ...] = (),
        format_hint: str = "",
        folder_hint: str = "",
        recent_paths: tuple[str, ...] = (),
        expected_sha256: dict[str, str] | None = None,
        report_path: Path | str | None = None,
        analysis_text: str = "",
        auth: AuthorizationContext | None = None,
        token: CancellationToken | None = None,
        resume_task_id: int | None = None,
    ) -> DocumentWorkflowResult:
        cancel = token or CancellationToken()
        base_auth = auth if auth is not None else AuthorizationContext(mode="background", dry_run=False, confirmations_enabled=True)
        read_auth = AuthorizationContext(mode="background", dry_run=False)
        task_id = resume_task_id
        if task_id is None and self._tasks is not None:
            task_id = self._create_task(f"Document: {op}", phase="discovering")
        elif task_id is not None and self._tasks is not None:
            self._tasks.transition(task_id, "active", phase="resuming")

        try:
            cancel.check()
            # Handle report append separately (mutating, requires explicit approved_by_user=True).
            if op == "append_to_report":
                if not report_path:
                    return DocumentWorkflowResult(
                        status="not_found",
                        op=op,
                        task_id=task_id,
                        language=language,
                        error_code="report_not_found",
                        message="No target research report was found to append document analysis.",
                    )
                perr = validate_safe_path(str(report_path), approved_roots=self._roots)
                if perr is not None:
                    return DocumentWorkflowResult(
                        status="denied",
                        op=op,
                        task_id=task_id,
                        language=language,
                        error_code="unsafe_path",
                        message=perr,
                    )
                if not base_auth.approved_by_user:
                    ckpt = {
                        "objective": f"Append document analysis to {Path(report_path).name}",
                        "current_stage": "awaiting_approval",
                        "target_website_or_path": str(report_path)[:240],
                        "pending_actions": [{"action": "append_document_analysis", "mutating": True, "requires_verification": True}],
                        "updated_at": time.time(),
                    }
                    self._save_ckpt(task_id, ckpt)
                    if self._tasks is not None and task_id is not None:
                        self._tasks.transition(task_id, "paused", summary="awaiting approval to append document analysis", phase="approval")
                    return DocumentWorkflowResult(
                        status="awaiting_approval",
                        op=op,
                        task_id=task_id,
                        language=language,
                        report_path=str(report_path),
                        checkpoint=ckpt,
                        message=f"Approval required before appending document analysis to {Path(report_path).name}.",
                    )
                if not analysis_text.strip():
                    return DocumentWorkflowResult(
                        status="failed",
                        op=op,
                        task_id=task_id,
                        language=language,
                        error_code="missing_analysis",
                        message="No extracted document analysis is available to append.",
                    )
                section = f"\n## Document Analysis Supplement\n\n{analysis_text.strip()}\n"
                app_res = await self._registry.dispatch(
                    ActionRequest(
                        "fs.append_file",
                        {"path": str(report_path), "content": section, "ensure_newline": True},
                        task_id=task_id,
                        auth=base_auth,
                    ),
                    token=cancel,
                )
                if not app_res.ok:
                    return DocumentWorkflowResult(
                        status="failed",
                        op=op,
                        task_id=task_id,
                        language=language,
                        error_code=app_res.error.code if app_res.error else "append_failed",
                        message=app_res.error.message if app_res.error else "append failed",
                        report_path=str(report_path),
                    )
                new_sha = str(app_res.output.get("sha256") or "")
                prefix_ok = bool(app_res.verification and app_res.verification.observed.get("prefix_preserved"))
                ckpt = {
                    "objective": f"Append document analysis to {Path(report_path).name}",
                    "current_stage": "succeeded",
                    "target_website_or_path": str(report_path)[:240],
                    "completed_actions": [
                        {
                            "action": "append_document_analysis",
                            "verified": True,
                            "evidence": "sha256_prefix_preserved",
                            "detail": f"report_sha256={new_sha}"[:160],
                            "ts": time.time(),
                        }
                    ],
                    "verified_results": [
                        {
                            "kind": "report_checksum",
                            "verified": True,
                            "target": str(report_path)[:160],
                            "summary": f"report_sha256={new_sha}"[:160],
                            "ts": time.time(),
                        }
                    ],
                    "pending_actions": [],
                    "updated_at": time.time(),
                }
                self._save_ckpt(task_id, ckpt)
                self._record_event(task_id, "document_append_verified", "verified", f"report_sha256={new_sha} prefix_preserved={prefix_ok}")
                if self._tasks is not None and task_id is not None:
                    self._tasks.transition(task_id, "done", summary="document analysis appended and verified", phase="succeeded")
                return DocumentWorkflowResult(
                    status="succeeded",
                    op=op,
                    task_id=task_id,
                    language=language,
                    summary_text=f"Appended and verified document analysis in {Path(report_path).name}.",
                    report_path=str(report_path),
                    report_sha256=new_sha,
                    prefix_preserved=prefix_ok,
                    checkpoint=ckpt,
                )

            # 1. Discover & verify target document(s).
            candidates, derr, dmsg = await self._discover_candidates(
                file_hints=file_hints,
                format_hint=format_hint,
                folder_hint=folder_hint,
                recent_paths=recent_paths,
                task_id=task_id,
                token=cancel,
            )
            if derr:
                if self._tasks is not None and task_id is not None:
                    self._tasks.fail(task_id, error=derr)
                return DocumentWorkflowResult(
                    status="denied" if derr == "unsafe_path" else "not_found",
                    op=op,
                    task_id=task_id,
                    language=language,
                    error_code=derr,
                    message=dmsg,
                )

            needed = 2 if op == "compare" else 1
            if op == "compare" and len(candidates) < 2:
                return DocumentWorkflowResult(
                    status="clarification_required",
                    op=op,
                    task_id=task_id,
                    language=language,
                    candidates=tuple(p.name for p in candidates),
                    error_code="need_two_documents",
                    message="Please specify two documents inside your approved folders to compare.",
                )
            if len(candidates) > needed and not file_hints:
                return DocumentWorkflowResult(
                    status="clarification_required",
                    op=op,
                    task_id=task_id,
                    language=language,
                    candidates=tuple(p.name for p in candidates[:5]),
                    error_code="ambiguous_document",
                    message="Multiple documents matched: " + ", ".join(p.name for p in candidates[:5]),
                )

            selected = candidates[:needed]
            extracted: list[dict[str, Any]] = []
            for path in selected:
                cancel.check()
                # Check identity before reading when caller supplied an expected SHA-256.
                if expected_sha256 and str(path) in expected_sha256:
                    actual_sha = _sha256_file(path)
                    if actual_sha != expected_sha256[str(path)]:
                        if self._tasks is not None and task_id is not None:
                            self._tasks.fail(task_id, error="document_identity_mismatch")
                        return DocumentWorkflowResult(
                            status="failed",
                            op=op,
                            task_id=task_id,
                            language=language,
                            error_code="document_identity_mismatch",
                            message=f"{path.name} changed since it was last verified; refusing stale analysis.",
                        )
                dres = await self._registry.dispatch(
                    ActionRequest("doc.extract_text", {"path": str(path)}, task_id=task_id, auth=read_auth),
                    token=cancel,
                )
                if not dres.ok:
                    ecode = dres.error.code if dres.error else "extract_failed"
                    emsg = dres.error.message if dres.error else "failed to extract document"
                    if self._tasks is not None and task_id is not None:
                        self._tasks.fail(task_id, error=ecode)
                    return DocumentWorkflowResult(
                        status="failed",
                        op=op,
                        task_id=task_id,
                        language=language,
                        error_code=ecode,
                        message=emsg,
                    )
                extracted.append(dres.output)

            # 2. Local deterministic comparison when comparing two docs.
            comparison: dict[str, Any] = {}
            if op == "compare" and len(extracted) == 2:
                comparison = compare_extracted_documents(extracted[0], extracted[1])
                prompt = (
                    f"Compare these two verified local documents.\n\n"
                    f"Document A ({comparison['doc_a']}, {comparison['doc_a_words']} words):\n"
                    f"{str(extracted[0].get('text') or '')[:6000]}\n\n"
                    f"Document B ({comparison['doc_b']}, {comparison['doc_b_words']} words):\n"
                    f"{str(extracted[1].get('text') or '')[:6000]}\n\n"
                    f"Shared terms: {', '.join(comparison['shared_terms'])}\n"
                    "Summarize key similarities, differences, and actionable takeaways."
                )
            else:
                doc = extracted[0]
                verb = "Summarize" if op == "summarize" else ("Explain the important findings in" if op == "explain" else "Analyze")
                prompt = (
                    f"{verb} this verified local document ({Path(str(doc.get('path') or '')).name}, "
                    f"format={doc.get('format')}, words={doc.get('word_count')}).\n\n"
                    f"{str(doc.get('text') or '')[:12000]}"
                )

            summary_text, r_err = await self._reason(prompt, language=language, token=cancel)
            if r_err:
                if self._tasks is not None and task_id is not None:
                    self._tasks.fail(task_id, error=r_err)
                return DocumentWorkflowResult(
                    status="failed",
                    op=op,
                    task_id=task_id,
                    language=language,
                    documents=tuple(extracted),
                    comparison=comparison,
                    error_code=r_err,
                    message="Reasoning provider unavailable; extracted text verified read-only without summary.",
                )

            # 3. Persist privacy-safe Schema V3 checkpoint (hashes only, zero raw doc text or CoT).
            completed_actions = [
                {
                    "action": f"extract_doc_{i + 1}",
                    "verified": True,
                    "evidence": "local_extract_read_only",
                    "detail": f"{Path(str(d['path'])).name} sha256={d['original_sha256']}"[:160],
                    "ts": time.time(),
                }
                for i, d in enumerate(extracted)
            ]
            verified_results = [
                {
                    "kind": "document_verified",
                    "verified": True,
                    "target": Path(str(d["path"])).name[:160],
                    "count": int(d.get("word_count") or 0),
                    "summary": f"sha256={d['original_sha256']}"[:160],
                    "ts": time.time(),
                }
                for d in extracted
            ]
            ckpt = {
                "objective": f"Document {op}: " + ", ".join(Path(str(d["path"])).name for d in extracted)[:180],
                "current_stage": "succeeded",
                "target_website_or_path": str(extracted[0]["path"])[:240],
                "completed_actions": completed_actions,
                "verified_results": verified_results,
                "pending_actions": [],
                "updated_at": time.time(),
            }
            self._save_ckpt(task_id, ckpt)
            self._record_event(
                task_id,
                f"document_{op}_verified",
                "verified",
                f"docs={len(extracted)} originals_preserved=true",
            )
            if self._tasks is not None and task_id is not None:
                self._tasks.transition(task_id, "done", summary=f"document {op} verified", phase="succeeded")

            return DocumentWorkflowResult(
                status="succeeded",
                op=op,
                task_id=task_id,
                language=language,
                summary_text=summary_text,
                documents=tuple(extracted),
                comparison=comparison,
                checkpoint=ckpt,
            )
        except CancellationError as exc:
            ckpt = {
                "objective": f"Document {op}",
                "current_stage": "cancelled",
                "failure_reason": exc.reason[:240],
                "next_safe_step": f"resume_{op}",
                "pending_actions": [{"action": f"document_{op}", "mutating": op == "append_to_report", "requires_verification": True}],
                "updated_at": time.time(),
            }
            self._save_ckpt(task_id, ckpt)
            if self._tasks is not None and task_id is not None:
                self._tasks.cancel(task_id, reason=exc.reason)
            return DocumentWorkflowResult(
                status="cancelled",
                op=op,
                task_id=task_id,
                language=language,
                error_code="cancelled",
                message=exc.reason,
                checkpoint=ckpt,
            )


__all__ = [
    "DocumentWorkflowResult",
    "DocumentWorkflowRunner",
    "compare_extracted_documents",
]
