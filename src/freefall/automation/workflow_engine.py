"""Unified autonomous workflow orchestration contracts built atop Freefall & TaskStore.

Reuses existing `TaskStore` (Schema V3, zero migration), `ToolRegistry`,
`TaskScope`, and `CancellationToken` — zero competing automation frameworks.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

from ..safety.risk_policy import RiskTier
from ..tasks import TaskStore


class WorkflowState(StrEnum):
    UNDERSTANDING = "understanding"
    CLARIFYING = "clarifying"
    RESEARCHING = "researching"
    PLANNING = "planning"
    AWAITING_APPROVAL = "awaiting_approval"
    EXECUTING = "executing"
    AWAITING_USER_INPUT = "awaiting_user_input"
    GUIDE_MODE = "guide_mode"
    VALIDATING = "validating"
    READY_FOR_FINAL_APPROVAL = "ready_for_final_approval"
    COMPLETED = "completed"
    PARTIALLY_COMPLETED = "partially_completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


ALLOWED_WORKFLOW_TRANSITIONS: dict[WorkflowState, frozenset[WorkflowState]] = {
    WorkflowState.UNDERSTANDING: frozenset(
        {
            WorkflowState.CLARIFYING,
            WorkflowState.RESEARCHING,
            WorkflowState.PLANNING,
            WorkflowState.FAILED,
            WorkflowState.CANCELLED,
        }
    ),
    WorkflowState.CLARIFYING: frozenset(
        {
            WorkflowState.CLARIFYING,
            WorkflowState.RESEARCHING,
            WorkflowState.PLANNING,
            WorkflowState.AWAITING_USER_INPUT,
            WorkflowState.FAILED,
            WorkflowState.CANCELLED,
        }
    ),
    WorkflowState.RESEARCHING: frozenset(
        {
            WorkflowState.CLARIFYING,
            WorkflowState.PLANNING,
            WorkflowState.AWAITING_USER_INPUT,
            WorkflowState.GUIDE_MODE,
            WorkflowState.PARTIALLY_COMPLETED,
            WorkflowState.FAILED,
            WorkflowState.CANCELLED,
        }
    ),
    WorkflowState.PLANNING: frozenset(
        {
            WorkflowState.AWAITING_APPROVAL,
            WorkflowState.AWAITING_USER_INPUT,
            WorkflowState.CLARIFYING,
            WorkflowState.EXECUTING,
            WorkflowState.GUIDE_MODE,
            WorkflowState.FAILED,
            WorkflowState.CANCELLED,
        }
    ),
    WorkflowState.AWAITING_APPROVAL: frozenset(
        {
            WorkflowState.AWAITING_APPROVAL,
            WorkflowState.EXECUTING,
            WorkflowState.READY_FOR_FINAL_APPROVAL,
            WorkflowState.GUIDE_MODE,
            WorkflowState.PARTIALLY_COMPLETED,
            WorkflowState.FAILED,
            WorkflowState.CANCELLED,
        }
    ),
    WorkflowState.EXECUTING: frozenset(
        {
            WorkflowState.EXECUTING,
            WorkflowState.AWAITING_APPROVAL,
            WorkflowState.AWAITING_USER_INPUT,
            WorkflowState.GUIDE_MODE,
            WorkflowState.VALIDATING,
            WorkflowState.PARTIALLY_COMPLETED,
            WorkflowState.FAILED,
            WorkflowState.CANCELLED,
        }
    ),
    WorkflowState.AWAITING_USER_INPUT: frozenset(
        {
            WorkflowState.CLARIFYING,
            WorkflowState.PLANNING,
            WorkflowState.AWAITING_APPROVAL,
            WorkflowState.EXECUTING,
            WorkflowState.AWAITING_USER_INPUT,
            WorkflowState.GUIDE_MODE,
            WorkflowState.VALIDATING,
            WorkflowState.READY_FOR_FINAL_APPROVAL,
            WorkflowState.FAILED,
            WorkflowState.CANCELLED,
        }
    ),
    WorkflowState.GUIDE_MODE: frozenset(
        {
            WorkflowState.EXECUTING,
            WorkflowState.VALIDATING,
            WorkflowState.AWAITING_USER_INPUT,
            WorkflowState.AWAITING_APPROVAL,
            WorkflowState.READY_FOR_FINAL_APPROVAL,
            WorkflowState.PARTIALLY_COMPLETED,
            WorkflowState.FAILED,
            WorkflowState.CANCELLED,
        }
    ),
    WorkflowState.VALIDATING: frozenset(
        {
            WorkflowState.AWAITING_USER_INPUT,
            WorkflowState.GUIDE_MODE,
            WorkflowState.AWAITING_APPROVAL,
            WorkflowState.READY_FOR_FINAL_APPROVAL,
            WorkflowState.COMPLETED,
            WorkflowState.PARTIALLY_COMPLETED,
            WorkflowState.FAILED,
            WorkflowState.CANCELLED,
        }
    ),
    WorkflowState.READY_FOR_FINAL_APPROVAL: frozenset(
        {
            WorkflowState.AWAITING_APPROVAL,
            WorkflowState.EXECUTING,
            WorkflowState.VALIDATING,
            WorkflowState.READY_FOR_FINAL_APPROVAL,
            WorkflowState.COMPLETED,
            WorkflowState.PARTIALLY_COMPLETED,
            WorkflowState.FAILED,
            WorkflowState.CANCELLED,
        }
    ),
    WorkflowState.COMPLETED: frozenset(),
    WorkflowState.PARTIALLY_COMPLETED: frozenset({WorkflowState.EXECUTING, WorkflowState.FAILED, WorkflowState.CANCELLED}),
    WorkflowState.FAILED: frozenset(),
    WorkflowState.CANCELLED: frozenset(),
}

_STATE_TO_TASKSTORE: dict[WorkflowState, str] = {
    WorkflowState.UNDERSTANDING: "active",
    WorkflowState.CLARIFYING: "paused",
    WorkflowState.RESEARCHING: "active",
    WorkflowState.PLANNING: "active",
    WorkflowState.AWAITING_APPROVAL: "paused",
    WorkflowState.EXECUTING: "active",
    WorkflowState.AWAITING_USER_INPUT: "paused",
    WorkflowState.GUIDE_MODE: "paused",
    WorkflowState.VALIDATING: "active",
    WorkflowState.READY_FOR_FINAL_APPROVAL: "paused",
    WorkflowState.COMPLETED: "done",
    WorkflowState.PARTIALLY_COMPLETED: "partial",
    WorkflowState.FAILED: "failed",
    WorkflowState.CANCELLED: "cancelled",
}

_SENSITIVE_PERSIST_KEY_RE = re.compile(
    r"(?:aadhaar|aadhar|pan_number|passport|bank_account|ifsc|password|passcode|otp|"
    r"api[_-]?key|secret|token|transcript|raw_audio|pcm|chain_of_thought|cot|reasoning_trace|"
    r"caste|religion|disability|medical_declaration|criminal_history|email_body)",
    re.I,
)
_AADHAAR_PATTERN_RE = re.compile(r"(?<!\d)\d{4}[ -]?\d{4}[ -]?\d{4}(?!\d)")
_PAN_PATTERN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")


def validate_transition(current: WorkflowState, target: WorkflowState) -> None:
    if target not in ALLOWED_WORKFLOW_TRANSITIONS.get(current, frozenset()):
        raise ValueError(f"invalid workflow state transition: {current.value} -> {target.value}")


def scrub_sensitive_checkpoint_data(value: Any) -> Any:
    """Defense-in-depth scrub ensuring no identity/secret/transcript strings enter checkpoints."""
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if _SENSITIVE_PERSIST_KEY_RE.search(str(k)):
                continue
            out[k] = scrub_sensitive_checkpoint_data(v)
        return out
    if isinstance(value, list):
        return [scrub_sensitive_checkpoint_data(item) for item in value]
    if isinstance(value, str):
        s = _AADHAAR_PATTERN_RE.sub("[REDACTED_ID]", value)
        s = _PAN_PATTERN_RE.sub("[REDACTED_ID]", s)
        return s
    return value


@dataclass(frozen=True)
class WorkflowGoal:
    objective: str
    workflow_kind: str
    language: str = "en"
    target_domain: str = ""
    source_intent: str = ""


@dataclass(frozen=True)
class WorkflowStep:
    step_id: str
    name: str
    tool_id: str = ""
    depends_on: tuple[str, ...] = ()
    risk_tier: RiskTier = RiskTier.TIER_0_READ_ONLY
    status: Literal["pending", "succeeded", "skipped", "blocked", "failed", "cancelled"] = "pending"
    evidence: str = ""
    error_code: str = ""
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "name": self.name,
            "tool_id": self.tool_id,
            "depends_on": list(self.depends_on),
            "risk_tier": int(self.risk_tier),
            "status": self.status,
            "evidence": self.evidence,
            "error_code": self.error_code,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class WorkflowPlan:
    goal: WorkflowGoal
    steps: tuple[WorkflowStep, ...]
    planner_name: str = "deterministic"

    def ordered_steps(self) -> tuple[WorkflowStep, ...]:
        """Topologically validate dependencies and return executable order."""
        by_id = {s.step_id: s for s in self.steps}
        visited: set[str] = set()
        visiting: set[str] = set()
        order: list[WorkflowStep] = []

        def dfs(sid: str) -> None:
            if sid in visited:
                return
            if sid in visiting:
                raise ValueError(f"cyclic workflow dependency at {sid!r}")
            if sid not in by_id:
                raise ValueError(f"unknown dependency {sid!r}")
            visiting.add(sid)
            for dep in by_id[sid].depends_on:
                dfs(dep)
            visiting.remove(sid)
            visited.add(sid)
            order.append(by_id[sid])

        for s in self.steps:
            dfs(s.step_id)
        return tuple(order)


@dataclass(frozen=True)
class ClarificationRequest:
    field_name: str
    question: str
    reason: str
    sensitive: bool = False
    language: str = "en"
    options: tuple[str, ...] = ()


@dataclass(frozen=True)
class GuideModeTransition:
    task_id: int | None
    blocker: str  # "captcha" | "otp" | "unsupported_widget" | "unknown_field" | "human_declaration" | "portal_maintenance" | "permission_unavailable" | "manual_verification"
    page_or_field: str
    instructions: str
    resume_step: str
    verification_check: str
    language: str = "en"

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "blocker": self.blocker,
            "page_or_field": self.page_or_field,
            "instructions": self.instructions,
            "resume_step": self.resume_step,
            "verification_check": self.verification_check,
            "language": self.language,
        }


@dataclass
class ScopedApproval:
    """Task-, session-, domain-, action-, file-, digest-, and TTL-bound approval record."""

    purpose: str
    task_id: int | None
    session_id: str
    conversation_id: str
    target_domain: str
    allowed_actions: frozenset[str]
    selected_files: frozenset[str] = frozenset()
    max_uses: int = 1
    ttl_s: float = 300.0
    plan_digest: str = ""
    approval_id: str = field(default_factory=lambda: f"apr_{uuid.uuid4().hex[:12]}")
    created_at: float = field(default_factory=time.monotonic)
    uses: int = 0
    revoked: bool = False

    def compute_digest(self) -> str:
        raw = json.dumps(
            {
                "purpose": self.purpose,
                "task_id": self.task_id,
                "target_domain": self.target_domain.lower(),
                "allowed_actions": sorted(self.allowed_actions),
                "selected_files": sorted(self.selected_files),
                "max_uses": self.max_uses,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def __post_init__(self) -> None:
        if not self.plan_digest:
            self.plan_digest = self.compute_digest()

    @property
    def expires_at(self) -> float:
        return self.created_at + max(1.0, float(self.ttl_s))

    def validate_use(
        self,
        *,
        action: str,
        domain: str,
        session_id: str,
        task_id: int | None = None,
        files: tuple[str, ...] | frozenset[str] = (),
        now: float | None = None,
        consume: bool = False,
    ) -> tuple[bool, str]:
        ts = time.monotonic() if now is None else now
        if self.revoked:
            return False, "approval_revoked"
        if ts > self.expires_at:
            return False, "approval_expired"
        if self.uses >= self.max_uses:
            return False, "approval_exhausted"
        if self.compute_digest() != self.plan_digest:
            return False, "plan_digest_mismatch"
        if self.session_id and session_id != self.session_id:
            return False, "session_mismatch"
        if self.task_id is not None and task_id is not None and task_id != self.task_id:
            return False, "task_mismatch"
        norm_domain = (domain or "").strip().lower().removeprefix("www.")
        norm_target = self.target_domain.strip().lower().removeprefix("www.")
        if norm_target and norm_domain != norm_target:
            return False, "domain_mismatch"
        if action not in self.allowed_actions:
            return False, "action_not_in_scope"
        if files and not set(files).issubset(self.selected_files):
            return False, "file_not_in_scope"
        if consume:
            self.uses += 1
        return True, "allowed"

    def to_metadata(self) -> dict[str, Any]:
        return {
            "approval_id": self.approval_id,
            "purpose": self.purpose,
            "task_id": self.task_id,
            "target_domain": self.target_domain,
            "allowed_actions": sorted(self.allowed_actions),
            "file_count": len(self.selected_files),
            "uses": self.uses,
            "max_uses": self.max_uses,
            "plan_digest": self.plan_digest,
        }


@dataclass(frozen=True)
class ExecutionResult:
    state: WorkflowState
    task_id: int | None
    summary: str
    verified_results: tuple[dict[str, Any], ...] = ()
    clarification: ClarificationRequest | None = None
    guide_mode: GuideModeTransition | None = None
    approval_required: dict[str, Any] | None = None
    error_code: str = ""
    payload: dict[str, Any] = field(default_factory=dict)


class AutonomousWorkflowTracker:
    """Persists validated workflow transitions & privacy-safe Schema V3 checkpoints."""

    def __init__(
        self,
        *,
        tasks: TaskStore | None,
        session_id: str,
        conversation_id: str,
        objective: str,
        task_id: int | None = None,
    ) -> None:
        self.tasks = tasks
        self.session_id = session_id
        self.conversation_id = conversation_id
        self.objective = objective[:240]
        self.state = WorkflowState.UNDERSTANDING
        self.task_id = task_id
        self.completed_actions: list[dict[str, Any]] = []
        self.verified_results: list[dict[str, Any]] = []
        self.pending_actions: list[dict[str, Any]] = []
        self.current_step: str = "understand_request"
        if self.tasks is not None and self.task_id is None:
            t = self.tasks.add(
                self.objective[:120],
                activate=True,
                session_id=self.session_id or None,
                conversation_id=self.conversation_id,
                phase=self.state.value,
            )
            self.task_id = t.id

    def transition(
        self,
        target: WorkflowState,
        *,
        step: str = "",
        target_path: str = "",
        failure_reason: str = "",
        next_safe_step: str = "",
        summary: str = "",
    ) -> WorkflowState:
        validate_transition(self.state, target)
        if target == WorkflowState.COMPLETED and not any(v.get("verified") is True for v in self.verified_results):
            raise ValueError("cannot mark workflow completed without verified evidence")
        self.state = target
        if step:
            self.current_step = step[:80]
        self.persist_checkpoint(
            target_path=target_path,
            failure_reason=failure_reason,
            next_safe_step=next_safe_step,
        )
        if self.tasks is not None and self.task_id is not None:
            ts_status = _STATE_TO_TASKSTORE[target]
            cur = self.tasks.get(self.task_id)
            if cur is not None:
                if ts_status == "failed" and cur.status != "failed":
                    self.tasks.fail(self.task_id, error=failure_reason or target.value)
                elif ts_status == "cancelled" and cur.status != "cancelled":
                    self.tasks.cancel(self.task_id, reason=failure_reason or target.value)
                elif cur.status not in ("done", "failed", "cancelled"):
                    self.tasks.transition(
                        self.task_id,
                        ts_status,  # type: ignore[arg-type]
                        summary=summary or target.value,
                        phase=self.current_step,
                    )
        return self.state

    def record_verified_step(self, action: str, *, evidence: str, detail: str = "") -> None:
        clean_detail = str(scrub_sensitive_checkpoint_data(detail))[:160]
        self.completed_actions.append(
            {
                "action": action[:120],
                "verified": True,
                "evidence": evidence[:80],
                "detail": clean_detail,
                "ts": time.time(),
            }
        )

    def record_verified_result(self, *, kind: str, summary: str, target: str = "", count: int = 1) -> None:
        self.verified_results.append(
            {
                "kind": kind[:64],
                "verified": True,
                "summary": str(scrub_sensitive_checkpoint_data(summary))[:160],
                "target": str(scrub_sensitive_checkpoint_data(target))[:160],
                "count": max(0, int(count)),
                "ts": time.time(),
            }
        )

    def record_event(self, kind: str, status: str, detail: str = "") -> None:
        if self.tasks is None or self.task_id is None:
            return
        safe_detail = str(scrub_sensitive_checkpoint_data(detail))[:400]
        self.tasks.record_event(self.task_id, kind, status, safe_detail, session_id=self.session_id or None)

    def persist_checkpoint(
        self,
        *,
        target_path: str = "",
        failure_reason: str = "",
        next_safe_step: str = "",
    ) -> dict[str, Any]:
        ckpt: dict[str, Any] = {
            "objective": str(scrub_sensitive_checkpoint_data(self.objective))[:240],
            "current_stage": self.current_step[:80],
            "target_website_or_path": str(scrub_sensitive_checkpoint_data(target_path))[:240],
            "completed_actions": self.completed_actions[-20:],
            "verified_results": self.verified_results[-12:],
            "pending_actions": self.pending_actions[:20],
            "updated_at": time.time(),
        }
        if failure_reason:
            ckpt["failure_reason"] = str(scrub_sensitive_checkpoint_data(failure_reason))[:240]
        if next_safe_step:
            ckpt["next_safe_step"] = str(scrub_sensitive_checkpoint_data(next_safe_step))[:200]
        ckpt = scrub_sensitive_checkpoint_data(ckpt)
        if self.tasks is not None and self.task_id is not None:
            self.tasks.save_task_checkpoint(
                self.task_id,
                ckpt,
                conversation_id=self.conversation_id or None,
            )
        return ckpt


__all__ = [
    "ALLOWED_WORKFLOW_TRANSITIONS",
    "AutonomousWorkflowTracker",
    "ClarificationRequest",
    "ExecutionResult",
    "GuideModeTransition",
    "ScopedApproval",
    "WorkflowGoal",
    "WorkflowPlan",
    "WorkflowState",
    "WorkflowStep",
    "scrub_sensitive_checkpoint_data",
    "validate_transition",
]
