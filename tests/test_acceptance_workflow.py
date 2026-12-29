"""Offline tests for the compound acceptance workflow planner, read-only local
repository evidence collector (with secret-file exclusion), and approval-gated
email drafting. Zero live desktop actions, zero email sends, zero real .env reads.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from freefall.workflows import (
    RepoEvidence,
    collect_local_repo_evidence,
    draft_evidence_email,
    plan_compound_workflow,
)

ACCEPTANCE_PROMPT = (
    "Minimize this application, open YouTube and play a nice Telugu melody song. "
    "After that, create a new desktop and open my email. "
    "Check my latest project activity in Antigravity and prepare an email to [recipient] "
    "describing the updates I have made."
)


def test_acceptance_prompt_decomposes_into_ordered_safe_steps() -> None:
    plan = plan_compound_workflow(ACCEPTANCE_PROMPT)
    kinds = [s.kind for s in plan.steps]
    assert kinds[0] == "minimize_app"
    assert "open_browser_media" in kinds
    assert "create_space" in kinds
    assert "open_email" in kinds
    assert "inspect_repo_activity" in kinds
    assert "draft_email" in kinds
    assert "send_email" not in kinds
    assert "recipient" in plan.missing_inputs
    assert plan.status == "awaiting_user"
    draft_step = next(s for s in plan.steps if s.kind == "draft_email")
    assert draft_step.requires_approval is True
    assert draft_step.status == "awaiting_user"
    assert any("Mission Control" in w for w in plan.warnings)
    assert any("never implied" in w.lower() for w in plan.warnings)
    # Minimize must never say quit/close.
    assert "do not quit" in plan.steps[0].title.lower()


def test_collect_local_repo_evidence_excludes_secret_files(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-b", "feature/drop"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    (tmp_path / "app.py").write_text("print('ok')\n")
    subprocess.run(["git", "add", "app.py"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "app.py").write_text("print('updated')\n")
    (tmp_path / "notes.md").write_text("summary\n")
    (tmp_path / ".env").write_text("SECRET_SHOULD_NEVER_APPEAR=123\n")
    (tmp_path / ".env.local").write_text("SECRET2=456\n")

    ev = collect_local_repo_evidence(tmp_path)
    assert ev.error == ""
    assert ev.branch == "feature/drop"
    assert "app.py" in ev.modified_files
    assert "notes.md" in ev.untracked_files
    assert ".env" not in ev.untracked_files
    assert ".env.local" not in ev.untracked_files
    assert "SECRET" not in repr(ev)


def test_draft_evidence_email_never_invents_recipient_or_tests() -> None:
    ev = RepoEvidence(
        repo_path="/tmp/demo",
        branch="drop-integration",
        modified_files=("src/freefall/providers/gemini.py",),
        untracked_files=("tests/test_gemini_drop_integration.py",),
        diff_stat="1 file changed",
    )
    # Placeholder recipient -> flagged, never invented, ready_to_send stays False.
    draft1 = draft_evidence_email("[recipient]", ev)
    assert draft1.needs_recipient is True
    assert draft1.recipient == ""
    assert draft1.approval_required is True
    assert draft1.ready_to_send is False
    assert "not verified in this run" in draft1.body
    assert "src/freefall/providers/gemini.py" in draft1.body

    # Explicit recipient + verified test summary -> grounded draft, still never auto-sent.
    draft2 = draft_evidence_email("teammate@example.com", ev, test_summary="7734 passed, 0 failed")
    assert draft2.needs_recipient is False
    assert draft2.recipient == "teammate@example.com"
    assert draft2.approval_required is True
    assert draft2.ready_to_send is False
    assert "7734 passed, 0 failed" in draft2.body
