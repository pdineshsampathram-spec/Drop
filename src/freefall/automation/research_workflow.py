"""End-to-end orchestrated research workflow built on Freefall's `ToolRegistry` and `TaskStore`.

Flow:
1. Structured plan (via injectable `WorkflowPlanner` or `GeminiWorkflowPlanner` wrapping `Provider.stream`).
2. Multi-source public web search (`web.search`) — HTTPS-validated, never restricted to YouTube.
3. Source retrieval & verification (`web.fetch_page`) — separates verified vs failed/inaccessible/blocked URLs.
4. Optional read-only local document intelligence (`doc.extract_text`) — preserves original PDF/DOCX/text.
5. Deterministic comparison across verified sources (`compare_research_sources`).
6. Explicit authorization/approval check BEFORE any mutating filesystem or email-draft call.
7. Folder creation (`fs.stat` + `fs.create_folder`) without overwriting existing entries.
8. Save Markdown research report + separate source URLs file (`fs.write_file` with SHA-256 verifier).
9. Explicit read-back verification (`fs.read_file`) checking SHA-256, objective, and preserved source URLs.
10. Optional draft-only email (`email.create_draft`) — NEVER sends, honestly reports `blocked` if unconfigured.

Checkpoints & continuity:
- Persists validated Schema V3 task checkpoints after every step (zero raw transcripts or audio).
- Supports cooperative `CancellationToken` checks between and inside steps.
- Supports `resume_task_id` without replaying already-verified mutating writes.
- Supports `append_followup()` via `fs.append_file` + read-back verification preserving prior bytes.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal, Protocol

from ..providers.base import Provider
from ..safety.risk_policy import contains_sensitive_data
from ..safety.validators import DEFAULT_APPROVED_ROOTS, validate_safe_path, validate_safe_rename_name
from ..tasks import TaskStore
from ..types import Message
from .contracts import (
    ActionRequest,
    ActionResult,
    AuthorizationContext,
    CancellationError,
    CancellationToken,
)
from .registry import ToolRegistry
from .tools.files import SAFE_TEXT_EXTENSIONS
from .tools.research import SourceComparison, compare_research_sources

WorkflowStatus = Literal["succeeded", "partial", "awaiting_approval", "denied", "cancelled", "failed"]

ALLOWED_WORKFLOW_TOOLS: frozenset[str] = frozenset(
    {
        "web.search",
        "web.fetch_page",
        "doc.extract_text",
        "fs.stat",
        "fs.create_folder",
        "fs.write_file",
        "fs.read_file",
        "fs.append_file",
        "email.create_draft",
    }
)
_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.S | re.I)

ApprovalCallback = Callable[["WorkflowPlan", Path, Path, Path], bool | Awaitable[bool]]


@dataclass(frozen=True)
class WorkflowPlan:
    objective: str
    search_queries: tuple[str, ...]
    folder_name: str
    report_filename: str = "report.md"
    sources_filename: str = "sources.md"
    local_doc_paths: tuple[str, ...] = ()
    include_email_draft: bool = False
    email_subject: str = ""
    email_to: tuple[str, ...] = ()
    planner_name: str = "structured"
    selected_tools: tuple[str, ...] = (
        "web.search",
        "web.fetch_page",
        "fs.stat",
        "fs.create_folder",
        "fs.write_file",
        "fs.read_file",
    )

    def validate(self) -> None:
        if not self.objective or not self.objective.strip():
            raise ValueError("plan objective cannot be empty")
        if len(self.objective) > 240:
            raise ValueError("plan objective exceeds 240 characters")
        if not self.search_queries or len(self.search_queries) > 3:
            raise ValueError("plan must include 1 to 3 search_queries")
        for q in self.search_queries:
            if not isinstance(q, str) or not q.strip() or len(q) > 200:
                raise ValueError("each search query must be 1-200 characters")
            if contains_sensitive_data(q):
                raise ValueError("sensitive search query refused in workflow plan")
        ferr = validate_safe_rename_name(self.folder_name)
        if ferr is not None:
            raise ValueError(f"invalid folder_name: {ferr}")
        for fname in (self.report_filename, self.sources_filename):
            nerr = validate_safe_rename_name(fname)
            if nerr is not None:
                raise ValueError(f"invalid filename {fname!r}: {nerr}")
            if Path(fname).suffix.lower() not in SAFE_TEXT_EXTENSIONS:
                raise ValueError(f"filename extension not allowed: {fname!r}")
        if self.report_filename.lower() == self.sources_filename.lower():
            raise ValueError("report_filename and sources_filename must differ")
        disallowed = [t for t in self.selected_tools if t not in ALLOWED_WORKFLOW_TOOLS]
        if disallowed:
            raise ValueError(f"planner requested disallowed tool(s): {', '.join(disallowed)}")


@dataclass(frozen=True)
class WorkflowStepRecord:
    name: str
    tool_id: str
    status: Literal["succeeded", "failed", "blocked", "skipped", "cancelled", "awaiting_approval", "denied"]
    evidence: str = ""
    error_code: str = ""
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "tool_id": self.tool_id,
            "status": self.status,
            "evidence": self.evidence,
            "error_code": self.error_code,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ResearchWorkflowResult:
    status: WorkflowStatus
    task_id: int | None
    objective: str
    planner_name: str
    steps: tuple[WorkflowStepRecord, ...] = ()
    verified_sources: tuple[dict[str, Any], ...] = ()
    failed_sources: tuple[dict[str, Any], ...] = ()
    local_documents: tuple[dict[str, Any], ...] = ()
    comparison: dict[str, Any] = field(default_factory=dict)
    output_dir: str = ""
    report_path: str = ""
    sources_path: str = ""
    report_sha256: str = ""
    sources_sha256: str = ""
    email_draft: dict[str, Any] = field(default_factory=dict)
    checkpoint: dict[str, Any] = field(default_factory=dict)
    summary: str = ""
    plan: "WorkflowPlan | None" = None
    rejected_search_results: tuple[dict[str, Any], ...] = ()

    @property
    def completed_steps(self) -> tuple[WorkflowStepRecord, ...]:
        return tuple(s for s in self.steps if s.status == "succeeded")

    @property
    def failed_steps(self) -> tuple[WorkflowStepRecord, ...]:
        return tuple(s for s in self.steps if s.status in ("failed", "denied"))

    @property
    def blocked_steps(self) -> tuple[WorkflowStepRecord, ...]:
        return tuple(s for s in self.steps if s.status in ("blocked", "awaiting_approval"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "task_id": self.task_id,
            "objective": self.objective,
            "planner_name": self.planner_name,
            "steps": [s.to_dict() for s in self.steps],
            "completed_count": len(self.completed_steps),
            "failed_count": len(self.failed_steps),
            "blocked_count": len(self.blocked_steps),
            "verified_source_count": len(self.verified_sources),
            "failed_source_count": len(self.failed_sources),
            "local_document_count": len(self.local_documents),
            "output_dir": self.output_dir,
            "report_path": self.report_path,
            "sources_path": self.sources_path,
            "report_sha256": self.report_sha256,
            "sources_sha256": self.sources_sha256,
            "comparison": self.comparison,
            "email_draft": self.email_draft,
            "summary": self.summary,
        }


class WorkflowPlanner(Protocol):
    name: str

    async def plan(
        self,
        request_text: str,
        *,
        available_tools: tuple[str, ...],
        token: CancellationToken,
    ) -> WorkflowPlan: ...


def _safe_folder_slug(text: str, fallback: str = "research-report") -> str:
    cleaned = _SLUG_RE.sub("-", text.strip().lower()).strip("-._")
    cleaned = cleaned[:48] or fallback
    return cleaned if validate_safe_rename_name(cleaned) is None else fallback


class GeminiWorkflowPlanner:
    """Uses Freefall's existing `Provider.stream()` (Gemini or Fake) to build a validated `WorkflowPlan`."""

    def __init__(self, provider: Provider, *, max_tokens: int = 600) -> None:
        self._provider = provider
        self._max_tokens = max_tokens
        self.name = str(getattr(provider, "name", "provider"))

    async def plan(
        self,
        request_text: str,
        *,
        available_tools: tuple[str, ...],
        token: CancellationToken,
    ) -> WorkflowPlan:
        token.check()
        allowed = sorted(set(available_tools) & ALLOWED_WORKFLOW_TOOLS)
        system_prompt = (
            "You are DROP's research workflow planner. Output ONLY one JSON object with keys:\n"
            '  "objective": concise string (<=200 chars),\n'
            '  "search_queries": array of 1-3 public web search query strings,\n'
            '  "folder_name": safe folder name string (no slashes or dots prefix),\n'
            '  "report_filename": safe .md filename (default "report.md"),\n'
            '  "sources_filename": safe .md or .txt filename (default "sources.md"),\n'
            '  "include_email_draft": boolean (draft only, never send),\n'
            '  "email_subject": string (optional),\n'
            f'  "selected_tools": subset of {json.dumps(allowed)}.\n'
            "No markdown prose outside the JSON object."
        )
        messages = [
            Message(role="system", content=system_prompt),
            Message(role="user", content=request_text.strip()[:500]),
        ]
        chunks: list[str] = []
        async for delta in self._provider.stream(messages, max_tokens=self._max_tokens):
            token.check()
            if isinstance(delta, str):
                chunks.append(delta)
        raw = "".join(chunks).strip()
        m = _CODE_FENCE_RE.match(raw)
        if m:
            raw = m.group(1).strip()
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"planner returned invalid JSON: {exc.msg}") from exc
        if not isinstance(obj, dict):
            raise ValueError("planner output must be a JSON object")

        raw_queries = obj.get("search_queries") or []
        if not isinstance(raw_queries, list):
            raise ValueError("search_queries must be a list")
        queries = tuple(str(q).strip() for q in raw_queries if str(q).strip())[:3]
        raw_tools = obj.get("selected_tools") or allowed
        if not isinstance(raw_tools, list):
            raise ValueError("selected_tools must be a list")
        selected = tuple(str(t).strip() for t in raw_tools if str(t).strip())
        folder = str(obj.get("folder_name") or _safe_folder_slug(str(obj.get("objective") or request_text))).strip()
        plan = WorkflowPlan(
            objective=str(obj.get("objective") or "").strip()[:240],
            search_queries=queries,
            folder_name=folder,
            report_filename=str(obj.get("report_filename") or "report.md").strip(),
            sources_filename=str(obj.get("sources_filename") or "sources.md").strip(),
            include_email_draft=bool(obj.get("include_email_draft", False)),
            email_subject=str(obj.get("email_subject") or "").strip()[:200],
            planner_name=self.name,
            selected_tools=selected,
        )
        plan.validate()
        return plan


def _render_report_markdown(
    *,
    plan: WorkflowPlan,
    verified_sources: list[dict[str, Any]],
    failed_sources: list[dict[str, Any]],
    local_docs: list[dict[str, Any]],
    comparison: SourceComparison,
    status_note: str,
) -> str:
    lines: list[str] = [
        f"# Research Report: {plan.objective}",
        "",
        f"- **Status:** {status_note}",
        f"- **Queries executed:** {', '.join(f'`{q}`' for q in plan.search_queries)}",
        f"- **Verified web sources:** {len(verified_sources)}",
        f"- **Failed / inaccessible sources:** {len(failed_sources)}",
        f"- **Local reference documents:** {len(local_docs)}",
        "",
        comparison.to_markdown(),
        "",
        "## Verified Source Findings",
        "",
    ]
    if not verified_sources:
        lines.append("No web sources could be fetched and verified.")
    else:
        for idx, src in enumerate(verified_sources, 1):
            title = str(src.get("title") or src.get("domain") or f"Source {idx}")
            url = str(src.get("final_url") or src.get("url") or "")
            lines.append(f"### {idx}. {title}")
            lines.append(f"- **URL:** {url}")
            lines.append(f"- **Domain:** {src.get('domain', '')}")
            lines.append(f"- **HTTP status:** {src.get('status_code', '')} (content verified)")
            if src.get("description"):
                lines.append(f"- **Description:** {src['description']}")
            if src.get("headings"):
                lines.append(f"- **Headings:** {'; '.join(src['headings'][:6])}")
            lines.append(f"- **Excerpt:** {src.get('excerpt', '')}")
            lines.append("")

    if local_docs:
        lines.extend(["## Local Document Extracts (Read-Only, Originals Preserved)", ""])
        for doc in local_docs:
            lines.append(f"### {Path(str(doc.get('path') or '')).name}")
            lines.append(f"- **Format:** `{doc.get('format', '')}` | **Backend:** `{doc.get('backend', '')}`")
            lines.append(f"- **Original SHA-256:** `{doc.get('original_sha256', '')}`")
            lines.append(f"- **Top terms:** {', '.join(doc.get('top_terms') or []) or '-'}")
            lines.append(f"- **Excerpt:** {doc.get('excerpt', '')}")
            lines.append("")

    lines.extend(["## Failed or Inaccessible Sources", ""])
    if not failed_sources:
        lines.append("None.")
    else:
        for fsrc in failed_sources:
            lines.append(
                f"- {fsrc.get('url', '(unknown)')} — `{fsrc.get('error_code', 'failed')}`: "
                f"{fsrc.get('message', 'unavailable')}"
            )
    lines.append("")
    return "\n".join(lines)


def _render_sources_markdown(
    *,
    plan: WorkflowPlan,
    verified_sources: list[dict[str, Any]],
    failed_sources: list[dict[str, Any]],
    rejected_search_results: list[dict[str, Any]],
) -> str:
    lines: list[str] = [
        f"# Sources: {plan.objective}",
        "",
        "## Verified Sources",
        "",
    ]
    if not verified_sources:
        lines.append("None verified.")
    else:
        for idx, src in enumerate(verified_sources, 1):
            url = str(src.get("final_url") or src.get("url") or "")
            title = str(src.get("title") or src.get("domain") or "")
            lines.append(f"{idx}. {url} — {title} (verified, HTTP {src.get('status_code', 200)})")
    lines.extend(["", "## Failed / Inaccessible Sources", ""])
    if not failed_sources and not rejected_search_results:
        lines.append("None.")
    else:
        for fsrc in failed_sources:
            lines.append(f"- {fsrc.get('url', '')} — `{fsrc.get('error_code', 'failed')}`: {fsrc.get('message', '')}")
        for rsrc in rejected_search_results:
            lines.append(f"- {rsrc.get('url', '')} — `unsafe_url`: {rsrc.get('reason', '')}")
    lines.append("")
    return "\n".join(lines)


def _build_checkpoint(
    *,
    objective: str,
    stage: str,
    output_dir: str,
    query_ref: str,
    completed_actions: list[dict[str, Any]],
    verified_results: list[dict[str, Any]],
    pending_actions: list[dict[str, Any]],
    failure_reason: str = "",
    next_safe_step: str = "",
) -> dict[str, Any]:
    ckpt: dict[str, Any] = {
        "objective": objective[:240],
        "current_stage": stage[:80],
        "target_website_or_path": output_dir[:240],
        "query_or_reference": query_ref[:200],
        "completed_actions": completed_actions[-20:],
        "verified_results": verified_results[-12:],
        "pending_actions": pending_actions[:20],
        "updated_at": time.time(),
    }
    if failure_reason:
        ckpt["failure_reason"] = failure_reason[:240]
    if next_safe_step:
        ckpt["next_safe_step"] = next_safe_step[:200]
    return ckpt


def _done_action_names(checkpoint: dict[str, Any] | None) -> set[str]:
    if not isinstance(checkpoint, dict):
        return set()
    return {
        str(entry.get("action") or "")
        for entry in (checkpoint.get("completed_actions") or [])
        if isinstance(entry, dict) and entry.get("verified") is True
    }


class ResearchWorkflowRunner:
    """Executes the Sprint 1 Research -> Compare -> Save Report -> Verify workflow."""

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        tasks: TaskStore | None = None,
        planner: WorkflowPlanner | None = None,
        approved_roots: tuple[Path, ...] = DEFAULT_APPROVED_ROOTS,
        conversation_id: str = "",
        session_id: str = "",
    ) -> None:
        self._registry = registry
        self._tasks = tasks
        self._planner = planner
        self._roots = tuple(Path(r) for r in approved_roots)
        self._conversation_id = conversation_id
        self._session_id = session_id

    def _record_event(self, task_id: int | None, kind: str, status: str, detail: str = "") -> None:
        if self._tasks is None or task_id is None:
            return
        self._tasks.record_event(task_id, kind, status, detail, session_id=self._session_id or None)

    def _save_ckpt(self, task_id: int | None, ckpt: dict[str, Any]) -> None:
        if self._tasks is None or task_id is None:
            return
        self._tasks.save_task_checkpoint(task_id, ckpt, conversation_id=self._conversation_id or None)

    def _set_task_status(
        self,
        task_id: int | None,
        status: str,
        *,
        summary: str = "",
        error: str = "",
        phase: str = "",
    ) -> None:
        if self._tasks is None or task_id is None:
            return
        if status == "failed":
            self._tasks.fail(task_id, error=error or summary)
        elif status == "cancelled":
            self._tasks.cancel(task_id, reason=error or summary)
        else:
            self._tasks.transition(task_id, status, summary=summary or None, error=error or None, phase=phase or None)

    async def _dispatch(
        self,
        tool_id: str,
        arguments: dict[str, Any],
        *,
        task_id: int | None,
        auth: AuthorizationContext,
        token: CancellationToken,
    ) -> ActionResult:
        return await self._registry.dispatch(
            ActionRequest(tool_id=tool_id, arguments=arguments, task_id=task_id, auth=auth),
            token=token,
        )

    async def run(
        self,
        request_text: str,
        *,
        output_parent_dir: Path | str,
        plan: WorkflowPlan | None = None,
        auth: AuthorizationContext | None = None,
        approval_callback: ApprovalCallback | None = None,
        local_doc_paths: tuple[str, ...] = (),
        include_email_draft: bool | None = None,
        email_subject: str = "",
        email_to: tuple[str, ...] = (),
        token: CancellationToken | None = None,
        resume_task_id: int | None = None,
        max_results_per_query: int = 5,
        max_pages_to_fetch: int = 6,
        precollected: dict[str, Any] | None = None,
    ) -> ResearchWorkflowResult:
        cancel = token or CancellationToken()
        base_auth = auth if auth is not None else AuthorizationContext(mode="background", dry_run=False, confirmations_enabled=True)
        steps: list[WorkflowStepRecord] = []
        completed_actions: list[dict[str, Any]] = []
        verified_results: list[dict[str, Any]] = []
        verified_sources: list[dict[str, Any]] = []
        failed_sources: list[dict[str, Any]] = []
        rejected_search_results: list[dict[str, Any]] = []
        local_docs: list[dict[str, Any]] = []
        prior_ckpt: dict[str, Any] | None = None
        prior_done: set[str] = set()
        task_id = resume_task_id

        if resume_task_id is not None and self._tasks is not None:
            prior_ckpt = self._tasks.load_task_checkpoint(resume_task_id)
            prior_done = _done_action_names(prior_ckpt)
            if prior_ckpt:
                completed_actions = list(prior_ckpt.get("completed_actions") or [])
                verified_results = list(prior_ckpt.get("verified_results") or [])

        # Validate target parent dir upfront before creating a task or touching anything.
        parent_err = validate_safe_path(str(output_parent_dir), approved_roots=self._roots)
        if parent_err is not None:
            steps.append(WorkflowStepRecord("validate_output_parent", "fs.stat", "denied", error_code="unsafe_path", detail=parent_err))
            return ResearchWorkflowResult(
                status="denied",
                task_id=task_id,
                objective=request_text[:240],
                planner_name="none",
                steps=tuple(steps),
                summary=f"Refused output folder outside approved roots: {parent_err}",
            )

        # 1. Plan step.
        try:
            cancel.check()
            if plan is None:
                if self._planner is None:
                    raise ValueError("no WorkflowPlanner configured")
                available = tuple(s.tool_id for s in self._registry.list_specs())
                plan = await self._planner.plan(request_text, available_tools=available, token=cancel)
            if local_doc_paths and not plan.local_doc_paths:
                plan = replace(plan, local_doc_paths=tuple(local_doc_paths))
            if include_email_draft is not None:
                plan = replace(plan, include_email_draft=bool(include_email_draft))
            if email_subject:
                plan = replace(plan, email_subject=email_subject)
            if email_to:
                plan = replace(plan, email_to=tuple(email_to))
            plan.validate()
        except CancellationError as exc:
            steps.append(WorkflowStepRecord("plan", "planner", "cancelled", error_code="cancelled", detail=exc.reason))
            self._set_task_status(task_id, "cancelled", error=exc.reason)
            return ResearchWorkflowResult(
                status="cancelled",
                task_id=task_id,
                objective=request_text[:240],
                planner_name=self._planner.name if self._planner else "none",
                steps=tuple(steps),
                summary="Research workflow cancelled during planning.",
            )
        except Exception as exc:
            steps.append(WorkflowStepRecord("plan", "planner", "failed", error_code="plan_invalid", detail=str(exc)[:180]))
            return ResearchWorkflowResult(
                status="failed",
                task_id=task_id,
                objective=request_text[:240],
                planner_name=self._planner.name if self._planner else "none",
                steps=tuple(steps),
                summary=f"Planning failed: {str(exc)[:160]}",
            )

        output_dir = Path(output_parent_dir) / plan.folder_name
        report_path = output_dir / plan.report_filename
        sources_path = output_dir / plan.sources_filename
        steps.append(
            WorkflowStepRecord(
                "plan",
                "planner",
                "succeeded",
                evidence="plan_validated",
                detail=f"{len(plan.search_queries)} query/queries planned via {plan.planner_name}",
            )
        )

        # Create TaskStore entry if not resuming.
        if task_id is None and self._tasks is not None:
            task = self._tasks.add(
                f"Research: {plan.objective}"[:120],
                activate=True,
                session_id=self._session_id or None,
                conversation_id=self._conversation_id,
                phase="planned",
            )
            task_id = task.id
        elif task_id is not None and self._tasks is not None:
            self._tasks.transition(task_id, "active", phase="resuming")

        def current_pending(done_names: set[str]) -> list[dict[str, Any]]:
            all_steps = [
                ("web_search", False, True),
                ("verify_sources", False, True),
                ("create_folder", True, True),
                ("write_report", True, True),
                ("write_sources", True, True),
                ("read_back_verify", False, True),
            ]
            if plan.include_email_draft:
                all_steps.append(("email_draft", True, True))
            return [
                {"action": name, "mutating": mut, "requires_verification": req_v, "status": "pending"}
                for name, mut, req_v in all_steps
                if name not in done_names
            ]

        done_names = set(prior_done)
        ckpt = _build_checkpoint(
            objective=plan.objective,
            stage="planned",
            output_dir=str(output_dir),
            query_ref="; ".join(plan.search_queries),
            completed_actions=completed_actions,
            verified_results=verified_results,
            pending_actions=current_pending(done_names),
            next_safe_step="web_search",
        )
        self._save_ckpt(task_id, ckpt)

        def finish_cancelled(stage: str, reason: str) -> ResearchWorkflowResult:
            nonlocal ckpt
            ckpt = _build_checkpoint(
                objective=plan.objective,
                stage="cancelled",
                output_dir=str(output_dir),
                query_ref="; ".join(plan.search_queries),
                completed_actions=completed_actions,
                verified_results=verified_results,
                pending_actions=current_pending(done_names),
                failure_reason=reason,
                next_safe_step=f"resume_from_{stage}",
            )
            self._save_ckpt(task_id, ckpt)
            self._set_task_status(task_id, "cancelled", error=reason, phase=stage)
            return ResearchWorkflowResult(
                status="cancelled",
                task_id=task_id,
                objective=plan.objective,
                planner_name=plan.planner_name,
                steps=tuple(steps),
                verified_sources=tuple(verified_sources),
                failed_sources=tuple(failed_sources),
                local_documents=tuple(local_docs),
                output_dir=str(output_dir),
                report_path=str(report_path) if "write_report" in done_names else "",
                sources_path=str(sources_path) if "write_sources" in done_names else "",
                checkpoint=ckpt,
                summary=f"Research workflow cancelled during {stage}; verified completed steps preserved.",
            )

        # 2. General multi-source web search (read-only).
        candidate_urls: list[dict[str, Any]] = []
        seen_urls: set[str] = set()
        read_auth = replace(base_auth, dry_run=False)
        if precollected is not None:
            verified_sources = list(precollected.get("verified_sources") or [])
            failed_sources = list(precollected.get("failed_sources") or [])
            rejected_search_results = list(precollected.get("rejected_search_results") or [])
            local_docs = list(precollected.get("local_documents") or [])
            if verified_sources:
                done_names.add("web_search")
                done_names.add("verify_sources")
            steps.append(
                WorkflowStepRecord(
                    "web_search_reused",
                    "web.search",
                    "skipped",
                    evidence="reused_pre_approval_research",
                    detail=f"reused verified={len(verified_sources)}, failed={len(failed_sources)}",
                )
            )
        else:
            for q_idx, query in enumerate(plan.search_queries, 1):
                if cancel.is_cancelled:
                    steps.append(WorkflowStepRecord(f"web_search_{q_idx}", "web.search", "cancelled", error_code="cancelled"))
                    return finish_cancelled("web_search", cancel.reason or "cancelled")
                res = await self._dispatch(
                    "web.search",
                    {"query": query, "max_results": max_results_per_query},
                    task_id=task_id,
                    auth=read_auth,
                    token=cancel,
                )
                if res.status == "cancelled":
                    steps.append(WorkflowStepRecord(f"web_search_{q_idx}", "web.search", "cancelled", error_code="cancelled"))
                    return finish_cancelled("web_search", res.error.message if res.error else "cancelled")
                if not res.ok:
                    steps.append(
                        WorkflowStepRecord(
                            f"web_search_{q_idx}",
                            "web.search",
                            "failed",
                            error_code=res.error.code if res.error else "search_failed",
                            detail=res.error.message if res.error else "",
                        )
                    )
                    continue
                rejected_search_results.extend(res.output.get("rejected_results") or [])
                found = res.output.get("results") or []
                for item in found:
                    url = str(item.get("url") or "").strip()
                    if url and url not in seen_urls:
                        seen_urls.add(url)
                        candidate_urls.append(item)
                steps.append(
                    WorkflowStepRecord(
                        f"web_search_{q_idx}",
                        "web.search",
                        "succeeded",
                        evidence="search_results_validated",
                        detail=f"{len(found)} safe HTTPS result(s) for {query!r}",
                    )
                )
            if candidate_urls:
                done_names.add("web_search")
                completed_actions.append(
                    {
                        "action": "web_search",
                        "verified": True,
                        "evidence": "search_results_validated",
                        "detail": f"{len(candidate_urls)} unique candidate URLs",
                        "ts": time.time(),
                    }
                )
            ckpt = _build_checkpoint(
                objective=plan.objective,
                stage="searched",
                output_dir=str(output_dir),
                query_ref="; ".join(plan.search_queries),
                completed_actions=completed_actions,
                verified_results=verified_results,
                pending_actions=current_pending(done_names),
                next_safe_step="verify_sources",
            )
            self._save_ckpt(task_id, ckpt)

            # 3. Fetch & verify candidate webpages honestly.
            for item in candidate_urls[:max_pages_to_fetch]:
                if cancel.is_cancelled:
                    steps.append(WorkflowStepRecord("verify_sources", "web.fetch_page", "cancelled", error_code="cancelled"))
                    return finish_cancelled("verify_sources", cancel.reason or "cancelled")
                url = str(item["url"])
                fres = await self._dispatch(
                    "web.fetch_page",
                    {"url": url},
                    task_id=task_id,
                    auth=read_auth,
                    token=cancel,
                )
                if fres.status == "cancelled":
                    steps.append(WorkflowStepRecord("verify_sources", "web.fetch_page", "cancelled", error_code="cancelled"))
                    return finish_cancelled("verify_sources", fres.error.message if fres.error else "cancelled")
                if fres.ok and fres.output.get("verified_content") is True:
                    verified_sources.append(fres.output)
                else:
                    failed_sources.append(
                        {
                            "url": url,
                            "error_code": fres.error.code if fres.error else "page_inaccessible",
                            "message": fres.error.message if fres.error else "fetch failed",
                        }
                    )
            steps.append(
                WorkflowStepRecord(
                    "verify_sources",
                    "web.fetch_page",
                    "succeeded" if verified_sources else "failed",
                    evidence="http_200_content_verified" if verified_sources else "",
                    error_code="" if verified_sources else "no_verified_sources",
                    detail=f"verified={len(verified_sources)}, failed={len(failed_sources)}",
                )
            )
            if verified_sources:
                done_names.add("verify_sources")
                completed_actions.append(
                    {
                        "action": "verify_sources",
                        "verified": True,
                        "evidence": "http_200_content_verified",
                        "detail": f"verified={len(verified_sources)}, failed={len(failed_sources)}",
                        "ts": time.time(),
                    }
                )
                verified_results.append(
                    {
                        "kind": "web_research",
                        "verified": True,
                        "count": len(verified_sources),
                        "summary": f"{len(verified_sources)} verified, {len(failed_sources)} failed",
                        "ts": time.time(),
                    }
                )

            # 4. Optional local PDF / DOCX / text reference documents (read-only).
            for doc_path in plan.local_doc_paths:
                if cancel.is_cancelled:
                    return finish_cancelled("extract_documents", cancel.reason or "cancelled")
                dres = await self._dispatch(
                    "doc.extract_text",
                    {"path": doc_path},
                    task_id=task_id,
                    auth=read_auth,
                    token=cancel,
                )
                if dres.ok:
                    local_docs.append(dres.output)
                    steps.append(
                        WorkflowStepRecord(
                            "extract_document",
                            "doc.extract_text",
                            "succeeded",
                            evidence="local_extract_read_only",
                            detail=f"{Path(doc_path).name} ({dres.output.get('word_count', 0)} words)",
                        )
                    )
                else:
                    steps.append(
                        WorkflowStepRecord(
                            "extract_document",
                            "doc.extract_text",
                            "failed",
                            error_code=dres.error.code if dres.error else "extract_failed",
                            detail=f"{Path(doc_path).name}: {dres.error.message if dres.error else ''}",
                        )
                    )

        # 5. Deterministic comparison across verified sources.
        comparison = compare_research_sources(
            verified_sources,
            failed_sources + rejected_search_results,
            query="; ".join(plan.search_queries),
        )
        steps.append(
            WorkflowStepRecord(
                "compare_sources",
                "local.compare",
                "succeeded",
                evidence="comparison_built",
                detail=f"domains={len(comparison.domains)}, shared_themes={len(comparison.shared_themes)}",
            )
        )

        # 6. Explicit approval gate before ANY mutating output step.
        if cancel.is_cancelled:
            return finish_cancelled("approval", cancel.reason or "cancelled")
        needs_write = any(k not in done_names for k in ("create_folder", "write_report", "write_sources"))
        write_auth = base_auth
        if needs_write and not base_auth.dry_run and base_auth.mode != "dry-run":
            if approval_callback is not None:
                approved = approval_callback(plan, output_dir, report_path, sources_path)
                if hasattr(approved, "__await__"):
                    approved = await approved
                if not approved:
                    steps.append(
                        WorkflowStepRecord(
                            "approve_outputs",
                            "safety.gate",
                            "denied",
                            error_code="user_denied_writes",
                            detail="user declined folder creation and report saving",
                        )
                    )
                    ckpt = _build_checkpoint(
                        objective=plan.objective,
                        stage="denied",
                        output_dir=str(output_dir),
                        query_ref="; ".join(plan.search_queries),
                        completed_actions=completed_actions,
                        verified_results=verified_results,
                        pending_actions=current_pending(done_names),
                        failure_reason="user_denied_writes",
                        next_safe_step="request_user_approval",
                    )
                    self._save_ckpt(task_id, ckpt)
                    self._set_task_status(task_id, "failed", error="user_denied_writes", phase="approval")
                    return ResearchWorkflowResult(
                        status="denied",
                        task_id=task_id,
                        objective=plan.objective,
                        planner_name=plan.planner_name,
                        steps=tuple(steps),
                        verified_sources=tuple(verified_sources),
                        failed_sources=tuple(failed_sources),
                        local_documents=tuple(local_docs),
                        comparison=comparison.to_dict(),
                        output_dir=str(output_dir),
                        checkpoint=ckpt,
                        summary="User declined saving the research folder and report; zero files were created.",
                    )
                write_auth = replace(base_auth, approved_by_user=True)
            elif base_auth.confirmations_enabled and not base_auth.approved_by_user:
                steps.append(
                    WorkflowStepRecord(
                        "approve_outputs",
                        "safety.gate",
                        "awaiting_approval",
                        error_code="confirmation_required",
                        detail="approval required before creating folder or writing report files",
                    )
                )
                ckpt = _build_checkpoint(
                    objective=plan.objective,
                    stage="awaiting_approval",
                    output_dir=str(output_dir),
                    query_ref="; ".join(plan.search_queries),
                    completed_actions=completed_actions,
                    verified_results=verified_results,
                    pending_actions=current_pending(done_names),
                    next_safe_step="approve_outputs",
                )
                self._save_ckpt(task_id, ckpt)
                self._set_task_status(task_id, "paused", summary="awaiting user approval to save report", phase="approval")
                return ResearchWorkflowResult(
                    status="awaiting_approval",
                    task_id=task_id,
                    objective=plan.objective,
                    planner_name=plan.planner_name,
                    steps=tuple(steps),
                    verified_sources=tuple(verified_sources),
                    failed_sources=tuple(failed_sources),
                    local_documents=tuple(local_docs),
                    comparison=comparison.to_dict(),
                    output_dir=str(output_dir),
                    report_path=str(report_path),
                    sources_path=str(sources_path),
                    checkpoint=ckpt,
                    summary=(
                        f"Research ready ({len(verified_sources)} verified, {len(failed_sources)} failed); "
                        "awaiting approval before creating folder and writing report."
                    ),
                    plan=plan,
                    rejected_search_results=tuple(rejected_search_results),
                )

        # 7. Create folder (idempotent check via fs.stat first; skip replay on resume).
        if "create_folder" in done_names:
            steps.append(WorkflowStepRecord("create_folder", "fs.create_folder", "skipped", evidence="already_verified_in_checkpoint"))
        else:
            if cancel.is_cancelled:
                return finish_cancelled("create_folder", cancel.reason or "cancelled")
            st_res = await self._dispatch("fs.stat", {"path": str(output_dir)}, task_id=task_id, auth=read_auth, token=cancel)
            if st_res.ok and st_res.output.get("stat", {}).get("is_dir"):
                done_names.add("create_folder")
                steps.append(WorkflowStepRecord("create_folder", "fs.stat", "succeeded", evidence="dir_already_exists", detail=str(output_dir)))
            else:
                mk_res = await self._dispatch(
                    "fs.create_folder",
                    {"parent": str(output_parent_dir), "name": plan.folder_name},
                    task_id=task_id,
                    auth=write_auth,
                    token=cancel,
                )
                if mk_res.status == "cancelled":
                    steps.append(WorkflowStepRecord("create_folder", "fs.create_folder", "cancelled", error_code="cancelled"))
                    return finish_cancelled("create_folder", mk_res.error.message if mk_res.error else "cancelled")
                if not mk_res.ok:
                    status_out: WorkflowStatus = "awaiting_approval" if mk_res.status == "awaiting_approval" else "failed"
                    steps.append(
                        WorkflowStepRecord(
                            "create_folder",
                            "fs.create_folder",
                            "awaiting_approval" if status_out == "awaiting_approval" else "failed",
                            error_code=mk_res.error.code if mk_res.error else "mkdir_failed",
                            detail=mk_res.error.message if mk_res.error else "",
                        )
                    )
                    self._set_task_status(task_id, "paused" if status_out == "awaiting_approval" else "failed", error=mk_res.error.code if mk_res.error else "mkdir_failed")
                    return ResearchWorkflowResult(
                        status=status_out,
                        task_id=task_id,
                        objective=plan.objective,
                        planner_name=plan.planner_name,
                        steps=tuple(steps),
                        verified_sources=tuple(verified_sources),
                        failed_sources=tuple(failed_sources),
                        local_documents=tuple(local_docs),
                        comparison=comparison.to_dict(),
                        output_dir=str(output_dir),
                        checkpoint=ckpt,
                        summary=f"Could not create output folder ({mk_res.error.code if mk_res.error else 'error'}).",
                    )
                done_names.add("create_folder")
                completed_actions.append(
                    {
                        "action": "create_folder",
                        "verified": True,
                        "evidence": "dir_verified",
                        "detail": plan.folder_name,
                        "ts": time.time(),
                    }
                )
                steps.append(WorkflowStepRecord("create_folder", "fs.create_folder", "succeeded", evidence="dir_verified", detail=str(output_dir)))
            ckpt = _build_checkpoint(
                objective=plan.objective,
                stage="folder_ready",
                output_dir=str(output_dir),
                query_ref="; ".join(plan.search_queries),
                completed_actions=completed_actions,
                verified_results=verified_results,
                pending_actions=current_pending(done_names),
                next_safe_step="write_report",
            )
            self._save_ckpt(task_id, ckpt)

        # 8. Write Markdown report + separate sources file.
        status_note = "Complete" if (verified_sources and not failed_sources) else ("Partial (some sources failed)" if verified_sources else "No verified sources")
        report_md = _render_report_markdown(
            plan=plan,
            verified_sources=verified_sources,
            failed_sources=failed_sources,
            local_docs=local_docs,
            comparison=comparison,
            status_note=status_note,
        )
        sources_md = _render_sources_markdown(
            plan=plan,
            verified_sources=verified_sources,
            failed_sources=failed_sources,
            rejected_search_results=rejected_search_results,
        )
        report_sha = ""
        sources_sha = ""

        if "write_report" in done_names:
            steps.append(WorkflowStepRecord("write_report", "fs.write_file", "skipped", evidence="already_verified_in_checkpoint"))
        else:
            if cancel.is_cancelled:
                return finish_cancelled("write_report", cancel.reason or "cancelled")
            wr_res = await self._dispatch(
                "fs.write_file",
                {"path": str(report_path), "content": report_md, "overwrite": False},
                task_id=task_id,
                auth=write_auth,
                token=cancel,
            )
            if wr_res.status == "cancelled":
                return finish_cancelled("write_report", wr_res.error.message if wr_res.error else "cancelled")
            if not wr_res.ok:
                steps.append(
                    WorkflowStepRecord(
                        "write_report",
                        "fs.write_file",
                        "failed",
                        error_code=wr_res.error.code if wr_res.error else "write_failed",
                        detail=wr_res.error.message if wr_res.error else "",
                    )
                )
                self._set_task_status(task_id, "failed", error="write_report_failed")
                return ResearchWorkflowResult(
                    status="failed",
                    task_id=task_id,
                    objective=plan.objective,
                    planner_name=plan.planner_name,
                    steps=tuple(steps),
                    verified_sources=tuple(verified_sources),
                    failed_sources=tuple(failed_sources),
                    local_documents=tuple(local_docs),
                    comparison=comparison.to_dict(),
                    output_dir=str(output_dir),
                    checkpoint=ckpt,
                    summary=f"Failed to write report ({wr_res.error.code if wr_res.error else 'error'}).",
                )
            report_sha = str(wr_res.output.get("sha256") or "")
            done_names.add("write_report")
            completed_actions.append(
                {
                    "action": "write_report",
                    "verified": True,
                    "evidence": "sha256_verified",
                    "detail": f"{plan.report_filename} sha256={report_sha}"[:160],
                    "ts": time.time(),
                }
            )
            steps.append(WorkflowStepRecord("write_report", "fs.write_file", "succeeded", evidence="sha256_verified", detail=str(report_path)))
            ckpt = _build_checkpoint(
                objective=plan.objective,
                stage="report_written",
                output_dir=str(output_dir),
                query_ref="; ".join(plan.search_queries),
                completed_actions=completed_actions,
                verified_results=verified_results,
                pending_actions=current_pending(done_names),
                next_safe_step="write_sources",
            )
            self._save_ckpt(task_id, ckpt)

        if "write_sources" in done_names:
            steps.append(WorkflowStepRecord("write_sources", "fs.write_file", "skipped", evidence="already_verified_in_checkpoint"))
        else:
            if cancel.is_cancelled:
                return finish_cancelled("write_sources", cancel.reason or "cancelled")
            ws_res = await self._dispatch(
                "fs.write_file",
                {"path": str(sources_path), "content": sources_md, "overwrite": False},
                task_id=task_id,
                auth=write_auth,
                token=cancel,
            )
            if ws_res.status == "cancelled":
                return finish_cancelled("write_sources", ws_res.error.message if ws_res.error else "cancelled")
            if not ws_res.ok:
                steps.append(
                    WorkflowStepRecord(
                        "write_sources",
                        "fs.write_file",
                        "failed",
                        error_code=ws_res.error.code if ws_res.error else "write_failed",
                        detail=ws_res.error.message if ws_res.error else "",
                    )
                )
            else:
                sources_sha = str(ws_res.output.get("sha256") or "")
                done_names.add("write_sources")
                completed_actions.append(
                    {
                        "action": "write_sources",
                        "verified": True,
                        "evidence": "sha256_verified",
                        "detail": f"{plan.sources_filename} sha256={sources_sha}"[:160],
                        "ts": time.time(),
                    }
                )
                steps.append(WorkflowStepRecord("write_sources", "fs.write_file", "succeeded", evidence="sha256_verified", detail=str(sources_path)))

        # 9. Explicit read-back verification via fs.read_file.
        rb_ok = False
        if "read_back_verify" in done_names:
            rb_ok = True
            steps.append(WorkflowStepRecord("read_back_verify", "fs.read_file", "skipped", evidence="already_verified_in_checkpoint"))
        else:
            if cancel.is_cancelled:
                return finish_cancelled("read_back_verify", cancel.reason or "cancelled")
            rr = await self._dispatch("fs.read_file", {"path": str(report_path)}, task_id=task_id, auth=read_auth, token=cancel)
            rs = await self._dispatch("fs.read_file", {"path": str(sources_path)}, task_id=task_id, auth=read_auth, token=cancel)
            r_text = str(rr.output.get("content") or "")
            s_text = str(rs.output.get("content") or "")
            r_sha = str(rr.output.get("sha256") or "")
            s_sha = str(rs.output.get("sha256") or "")
            urls_in_report = all(str(src.get("final_url") or src.get("url") or "") in r_text for src in verified_sources)
            urls_in_sources = all(str(src.get("final_url") or src.get("url") or "") in s_text for src in verified_sources)
            r_match = rr.ok and (not report_sha or r_sha == report_sha) and (plan.objective in r_text) and urls_in_report
            s_match = rs.ok and (not sources_sha or s_sha == sources_sha) and urls_in_sources
            rb_ok = r_match and s_match
            if not report_sha:
                report_sha = r_sha
            if not sources_sha:
                sources_sha = s_sha
            steps.append(
                WorkflowStepRecord(
                    "read_back_verify",
                    "fs.read_file",
                    "succeeded" if rb_ok else "failed",
                    evidence="read_back_verified" if rb_ok else "",
                    error_code="" if rb_ok else "read_back_mismatch",
                    detail=f"report_ok={r_match}, sources_ok={s_match}",
                )
            )
            if rb_ok:
                done_names.add("read_back_verify")
                completed_actions.append(
                    {
                        "action": "read_back_verify",
                        "verified": True,
                        "evidence": "read_back_verified",
                        "detail": f"{plan.report_filename} & {plan.sources_filename}",
                        "ts": time.time(),
                    }
                )
                verified_results.append(
                    {
                        "kind": "research_report",
                        "verified": True,
                        "target": str(output_dir)[:160],
                        "count": len(verified_sources),
                        "summary": f"{plan.report_filename} verified",
                        "ts": time.time(),
                    }
                )
                if report_sha:
                    verified_results.append(
                        {
                            "kind": "report_checksum",
                            "verified": True,
                            "target": str(report_path)[:160],
                            "summary": f"report_sha256={report_sha}"[:160],
                            "ts": time.time(),
                        }
                    )
                if sources_sha:
                    verified_results.append(
                        {
                            "kind": "sources_checksum",
                            "verified": True,
                            "target": str(sources_path)[:160],
                            "summary": f"sources_sha256={sources_sha}"[:160],
                            "ts": time.time(),
                        }
                    )
                self._record_event(
                    task_id,
                    "research_readback_verified",
                    "verified",
                    f"report_sha256={report_sha} sources_sha256={sources_sha}",
                )

        # 10. Optional draft-only email (NEVER sends; honestly reports blocked if unconfigured).
        email_draft_info: dict[str, Any] = {}
        email_blocked = False
        if plan.include_email_draft:
            if cancel.is_cancelled:
                return finish_cancelled("email_draft", cancel.reason or "cancelled")
            subject = plan.email_subject or f"Research Summary: {plan.objective}"[:200]
            body = (
                f"Research summary for: {plan.objective}\n\n"
                f"Verified sources: {len(verified_sources)}\n"
                f"Failed/inaccessible sources: {len(failed_sources)}\n"
                f"Report file: {report_path}\n"
                f"Sources file: {sources_path}\n\n"
                "Draft only — review before sending."
            )
            eres = await self._dispatch(
                "email.create_draft",
                {
                    "subject": subject,
                    "body": body,
                    "to": list(plan.email_to),
                    "attachment_paths": [str(report_path)] if rb_ok else [],
                },
                task_id=task_id,
                auth=write_auth,
                token=cancel,
            )
            if eres.ok and eres.verification and eres.verification.ok:
                email_draft_info = {
                    "saved": True,
                    "sent": False,
                    "draft_id": str(eres.output.get("draft_id") or ""),
                    "backend": str(eres.output.get("backend") or ""),
                }
                done_names.add("email_draft")
                completed_actions.append(
                    {
                        "action": "email_draft",
                        "verified": True,
                        "evidence": "draft_verified",
                        "detail": "draft saved (not sent)",
                        "ts": time.time(),
                    }
                )
                steps.append(WorkflowStepRecord("email_draft", "email.create_draft", "succeeded", evidence="draft_verified", detail="saved, not sent"))
            else:
                email_blocked = True
                code = eres.error.code if eres.error else "email_integration_unavailable"
                msg = eres.error.message if eres.error else "email draft backend unavailable"
                email_draft_info = {"saved": False, "sent": False, "error_code": code, "message": msg}
                steps.append(WorkflowStepRecord("email_draft", "email.create_draft", "blocked", error_code=code, detail=msg))

        # Final status & checkpoint.
        if not rb_ok:
            final_status: WorkflowStatus = "failed"
            task_status = "failed"
        elif not verified_sources or failed_sources or email_blocked:
            final_status = "partial"
            task_status = "partial"
        else:
            final_status = "succeeded"
            task_status = "done"

        ckpt = _build_checkpoint(
            objective=plan.objective,
            stage=final_status,
            output_dir=str(output_dir),
            query_ref="; ".join(plan.search_queries),
            completed_actions=completed_actions,
            verified_results=verified_results,
            pending_actions=current_pending(done_names),
            failure_reason="email_draft_blocked" if email_blocked else "",
            next_safe_step="configure_email_backend" if email_blocked else "",
        )
        self._save_ckpt(task_id, ckpt)

        summary_parts = [
            f"status={final_status}",
            f"verified_sources={len(verified_sources)}",
            f"failed_sources={len(failed_sources)}",
            f"report_verified={rb_ok}",
        ]
        if plan.include_email_draft:
            summary_parts.append(f"email_draft_saved={bool(email_draft_info.get('saved'))}")
        summary = " | ".join(summary_parts)
        self._set_task_status(task_id, task_status, summary=summary, phase=final_status)

        return ResearchWorkflowResult(
            status=final_status,
            task_id=task_id,
            objective=plan.objective,
            planner_name=plan.planner_name,
            steps=tuple(steps),
            verified_sources=tuple(verified_sources),
            failed_sources=tuple(failed_sources),
            local_documents=tuple(local_docs),
            comparison=comparison.to_dict(),
            output_dir=str(output_dir),
            report_path=str(report_path),
            sources_path=str(sources_path),
            report_sha256=report_sha,
            sources_sha256=sources_sha,
            email_draft=email_draft_info,
            checkpoint=ckpt,
            summary=summary,
        )

    async def append_followup(
        self,
        *,
        task_id: int | None,
        report_path: Path | str,
        heading: str,
        content: str,
        auth: AuthorizationContext,
        token: CancellationToken | None = None,
    ) -> dict[str, Any]:
        """Append follow-up notes to an existing report while verifying prior bytes remain intact."""
        cancel = token or CancellationToken()
        section = f"\n## Follow-Up: {heading.strip()}\n\n{content.strip()}\n"
        app_res = await self._dispatch(
            "fs.append_file",
            {"path": str(report_path), "content": section, "ensure_newline": True},
            task_id=task_id,
            auth=auth,
            token=cancel,
        )
        if not app_res.ok:
            return {
                "ok": False,
                "status": app_res.status,
                "error_code": app_res.error.code if app_res.error else "append_failed",
                "message": app_res.error.message if app_res.error else "",
            }
        read_res = await self._dispatch(
            "fs.read_file",
            {"path": str(report_path), "max_bytes": 262_144},
            task_id=task_id,
            auth=replace(auth, dry_run=False),
            token=cancel,
        )
        ok = (
            read_res.ok
            and read_res.output.get("sha256") == app_res.output.get("sha256")
            and heading.strip() in str(read_res.output.get("content") or "")
        )
        if ok and task_id is not None and self._tasks is not None:
            ckpt = self._tasks.load_task_checkpoint(task_id) or {}
            ca = list(ckpt.get("completed_actions") or [])
            ca.append(
                {
                    "action": "append_followup",
                    "verified": True,
                    "evidence": "sha256_prefix_preserved",
                    "detail": heading.strip()[:80],
                    "ts": time.time(),
                }
            )
            ckpt["completed_actions"] = ca[-20:]
            ckpt["current_stage"] = "followup_appended"
            ckpt["updated_at"] = time.time()
            self._save_ckpt(task_id, ckpt)
        return {
            "ok": ok,
            "path": str(report_path),
            "previous_size_bytes": app_res.output.get("previous_size_bytes"),
            "size_bytes": app_res.output.get("size_bytes"),
            "sha256": app_res.output.get("sha256"),
            "prefix_preserved": bool(app_res.verification and app_res.verification.observed.get("prefix_preserved")),
        }


__all__ = [
    "ALLOWED_WORKFLOW_TOOLS",
    "ApprovalCallback",
    "GeminiWorkflowPlanner",
    "ResearchWorkflowResult",
    "ResearchWorkflowRunner",
    "WorkflowPlan",
    "WorkflowPlanner",
    "WorkflowStepRecord",
]
