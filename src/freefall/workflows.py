"""Structured multi-step workflow planning, read-only repo evidence collection,
and approval-gated email drafting for DROP's compound desktop scenarios.

Pure local planning & grounding module:
- Never executes desktop actions, clicks, Space changes, or email sends.
- Never invents recipients, file changes, or test pass results.
- Never reads `.env`, secrets, private messages, or raw transcripts.
- Reuses Freefall's existing executor/SafetyGate when a user approves execution.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

StepStatus = Literal["pending", "awaiting_user", "blocked", "completed", "partial", "failed", "cancelled"]
StepKind = Literal[
    "minimize_app",
    "open_browser_media",
    "create_space",
    "open_email",
    "inspect_repo_activity",
    "draft_email",
    "send_email",
    "generic_desktop",
]

_PLACEHOLDER_RE = re.compile(r"\[(?P<name>[^\]]{1,40})\]")
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:(?<=[.?!])\s+|\s*,\s*(?=(?:open|play|create|check|prepare|draft|send|switch)\b)|"
    r"\s+\band\s+(?:then\s+)?(?=(?:open|play|create|check|prepare|draft|send|switch|minimize)\b)|"
    r"\s*\bafter\s+that,?\s+)",
    re.I,
)
_RECIPIENT_TO_RE = re.compile(
    r"\b(?:email|mail)\s+to\s+(?P<target>\[[^\]]+\]|[^\s,.;]+@[^\s,.;]+|[A-Za-z][A-Za-z .'-]{1,40}?)"
    r"(?=\s+(?:describing|about|with|saying|that)\b|[,.]|$)",
    re.I,
)
_SECRET_PATH_RE = re.compile(r"(?:^|/)\.env(?:\.|$)|id_rsa|credentials|secret|token|\.key$|\.pem$", re.I)


@dataclass
class WorkflowStep:
    id: int
    title: str
    kind: StepKind
    target: str = ""
    status: StepStatus = "pending"
    requires_approval: bool = False
    verification: str = ""
    rollback_hint: str = ""
    detail: str = ""


@dataclass
class WorkflowPlan:
    goal: str
    steps: list[WorkflowStep] = field(default_factory=list)
    missing_inputs: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    status: StepStatus = "pending"


@dataclass(frozen=True)
class RepoEvidence:
    repo_path: str
    branch: str
    modified_files: tuple[str, ...]
    untracked_files: tuple[str, ...]
    diff_stat: str
    error: str = ""


@dataclass(frozen=True)
class EmailDraft:
    recipient: str
    subject: str
    body: str
    needs_recipient: bool
    approval_required: bool = True
    ready_to_send: bool = False


def _is_placeholder_recipient(raw: str) -> bool:
    s = (raw or "").strip()
    if not s:
        return True
    if _PLACEHOLDER_RE.fullmatch(s):
        return True
    return s.lower() in {"recipient", "someone", "them", "email", "address"}


def _classify_clause(clause: str) -> tuple[StepKind, str, str, bool, str, str]:
    low = clause.lower()
    if re.search(r"\bminimize\b", low):
        return (
            "minimize_app",
            "Minimize active application (Cmd+M, do not quit)",
            "active_window",
            False,
            "Confirm frontmost app process stays running and window is minimized (not closed).",
            "Reopen window from Dock or Cmd+Tab.",
        )
    if re.search(r"\byoutube\b", low) or re.search(r"\bplay\b.*\b(?:song|music|melody|video)\b", low):
        return (
            "open_browser_media",
            "Open YouTube and search/play requested media",
            clause.strip()[:120],
            False,
            "Confirm browser tab loaded YouTube search results and playback started.",
            "Pause playback or close the YouTube tab.",
        )
    if re.search(r"\b(?:new\s+desktop|new\s+space|create\s+(?:a\s+)?(?:new\s+)?(?:desktop|space))\b", low):
        return (
            "create_space",
            "Create and switch to a new macOS Space",
            "mission_control",
            False,
            "Confirm active Space count increased by 1 via Mission Control (requires visual verification).",
            "Switch back to previous Space (Ctrl+Left) and remove the empty Space.",
        )
    if re.search(r"\bopen\b.*\b(?:my\s+)?e-?mail\b|\bopen\s+mail\b", low):
        return (
            "open_email",
            "Open email client",
            "Mail",
            False,
            "Confirm Mail app or approved webmail tab is visible.",
            "Switch back or close the mail window without sending.",
        )
    if re.search(r"\b(?:check|inspect|review)\b.*\b(?:project\s+activity|antigravity|repo|git|updates)\b", low):
        return (
            "inspect_repo_activity",
            "Inspect local repository and Antigravity project evidence (read-only)",
            "local_repo",
            False,
            "Confirm branch, changed files, and test status come strictly from local evidence (no .env reads).",
            "Read-only step; no rollback needed.",
        )
    if re.search(r"\b(?:prepare|draft|write|compose)\b.*\be-?mail\b", low):
        m = _RECIPIENT_TO_RE.search(clause)
        target = m.group("target").strip() if m else ""
        return (
            "draft_email",
            "Prepare email draft grounded in verified evidence (do NOT send)",
            target,
            True,
            "Confirm draft contains exact verified files/results and waits for user approval before sending.",
            "Discard the unsent draft.",
        )
    if re.search(r"\bsend\b.*\be-?mail\b", low):
        return (
            "send_email",
            "Send email (requires explicit user approval of recipient and body)",
            clause.strip()[:120],
            True,
            "Only execute after explicit SafetyGate confirmation tied to recipient + complete body.",
            "Cannot be undone once sent; always hold for explicit confirmation.",
        )
    return (
        "generic_desktop",
        clause.strip()[:120],
        "",
        False,
        "Observe screen/AX state after action and report actual status.",
        "Stop with Esc Esc.",
    )


def plan_compound_workflow(text: str) -> WorkflowPlan:
    """Decompose a multi-step desktop instruction into ordered, approval-aware steps."""
    goal = (text or "").strip()
    if not goal:
        return WorkflowPlan(goal="", status="awaiting_user", missing_inputs=["goal"])
    raw_clauses = [c.strip(" ,.") for c in _CLAUSE_SPLIT_RE.split(goal) if c and c.strip(" ,.")]
    steps: list[WorkflowStep] = []
    missing: list[str] = []
    warnings: list[str] = []
    seen_draft = False

    for clause in raw_clauses:
        kind, title, target, needs_approval, verify, rollback = _classify_clause(clause)
        # Merge adjacent "open YouTube" + "play a nice Telugu melody song" only if desired?
        # Keep distinct ordered steps so progress/partial failure is transparent per step.
        step = WorkflowStep(
            id=len(steps) + 1,
            title=title,
            kind=kind,
            target=target,
            status="awaiting_user" if needs_approval else "pending",
            requires_approval=needs_approval,
            verification=verify,
            rollback_hint=rollback,
            detail=clause,
        )
        if kind == "create_space":
            warnings.append(
                "macOS has no public non-GUI API for creating a Space; Mission Control automation requires "
                "live visual/AX verification."
            )
        if kind == "draft_email":
            seen_draft = True
            if _is_placeholder_recipient(target):
                if "recipient" not in missing:
                    missing.append("recipient")
                step.status = "awaiting_user"
                warnings.append("Email recipient is missing or a placeholder; never invent an email address.")
        steps.append(step)

    if seen_draft and not any(s.kind == "send_email" for s in steps):
        warnings.append("Draft only: sending is never implied and requires separate explicit confirmation.")

    status: StepStatus = "awaiting_user" if (missing or any(s.requires_approval for s in steps)) else "pending"
    return WorkflowPlan(goal=goal, steps=steps, missing_inputs=missing, warnings=warnings, status=status)


def collect_local_repo_evidence(repo_path: str | Path, *, timeout_s: float = 5.0) -> RepoEvidence:
    """Collect read-only Git evidence without ever reading `.env`, secrets, or raw diffs."""
    root = Path(repo_path)
    if not root.exists():
        return RepoEvidence(str(root), "", (), (), "", error="repository path does not exist")

    def _git(*args: str) -> str:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip()[:160] or f"git {args[0]} failed")
        return proc.stdout

    try:
        branch = _git("branch", "--show-current").strip()
        status_out = _git("status", "--short")
        diff_stat = _git("diff", "--stat").strip()
    except Exception as exc:
        return RepoEvidence(str(root), "", (), (), "", error=type(exc).__name__)

    modified: list[str] = []
    untracked: list[str] = []
    for line in status_out.splitlines():
        if len(line) < 4:
            continue
        code = line[:2]
        path = line[3:].strip()
        if _SECRET_PATH_RE.search(path):
            continue
        if code == "??":
            untracked.append(path)
        else:
            modified.append(path)

    return RepoEvidence(
        repo_path=str(root),
        branch=branch,
        modified_files=tuple(modified),
        untracked_files=tuple(untracked),
        diff_stat=diff_stat,
    )


def draft_evidence_email(
    recipient: str | None,
    evidence: RepoEvidence,
    *,
    test_summary: str = "",
) -> EmailDraft:
    """Build an unsent, strictly evidence-grounded email draft. Never invents data or sends."""
    clean_recipient = (recipient or "").strip()
    needs_recipient = _is_placeholder_recipient(clean_recipient)
    subject = f"Project update ({evidence.branch})" if evidence.branch else "Project update"

    lines = ["Hi,", ""]
    if evidence.error:
        lines.append(f"Could not inspect repository evidence ({evidence.error}).")
    else:
        lines.append(f"Latest local repository status on branch `{evidence.branch or 'unknown'}`:")
        lines.append(
            f"- Modified files ({len(evidence.modified_files)}): "
            + (", ".join(evidence.modified_files[:20]) if evidence.modified_files else "none")
        )
        lines.append(
            f"- Untracked files ({len(evidence.untracked_files)}): "
            + (", ".join(evidence.untracked_files[:20]) if evidence.untracked_files else "none")
        )
    lines.append("")
    if test_summary.strip():
        lines.append(f"Verified test results: {test_summary.strip()}")
    else:
        lines.append("Verified test results: not verified in this run.")
    lines.extend(["", "Best,", "Dinesh (draft prepared by DROP — not sent)"])

    return EmailDraft(
        recipient="" if needs_recipient else clean_recipient,
        subject=subject,
        body="\n".join(lines),
        needs_recipient=needs_recipient,
        approval_required=True,
        ready_to_send=False,
    )
